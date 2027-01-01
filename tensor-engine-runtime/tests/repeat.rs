//! Queue semantics without requiring a GPU.
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorDescriptor, TensorError,
};
use tensor_engine_runtime::{
    Device, DeviceOp, EvictionPolicy, RepeatedRegion, ResidentPipeline, ResidentStorage,
    StorageIdentity,
};

struct Scalar(f32, StorageIdentity);
impl Scalar {
    fn new(x: f32) -> Self {
        Self(x, StorageIdentity::default())
    }
}
impl ResidentStorage for Scalar {
    fn storage(&self) -> (&StorageIdentity, usize) {
        (&self.1, 4)
    }
    fn is_view(&self) -> bool {
        false
    }
}

struct AddQueue(Arc<AtomicUsize>);
impl Device for AddQueue {
    type Buffer = Scalar;
    fn supports_resident_queue(&self) -> bool {
        true
    }
    fn workspace(&self, _: &DeviceOp<'_>) -> Option<usize> {
        Some(0)
    }
    fn upload(&mut self, _: BufferView<'_>) -> Result<Scalar, TensorError> {
        panic!("unexpected upload")
    }
    fn compute(&mut self, _: &DeviceOp<'_>, args: &[&Scalar]) -> Result<Scalar, TensorError> {
        Ok(Scalar::new(args[0].0 + args[1].0))
    }
    fn download(&mut self, b: &Scalar, out: &mut [u8]) -> Result<(), TensorError> {
        out.copy_from_slice(&b.0.to_ne_bytes());
        Ok(())
    }
    fn finish(&mut self) -> Result<(), TensorError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

fn input() -> TensorBatch<'static> {
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [1]),
        rows: 1,
        is_constant: false,
        data: BufferView::from_slice(&[] as &[u8]),
    }
}
fn region<'a>(inputs: &'a [TensorBatch<'static>]) -> RepeatedRegion<'a> {
    RepeatedRegion {
        id: 9,
        graph: Arc::new(
            "(graph (per_row a Float32) (per_row b Float32) (per_row x Float32)
    (let* ((u (add b x)) (v (add a b))) (output u v (add u v) (add v v))))"
                .parse()
                .unwrap(),
        ),
        inputs,
        rows: 1,
        working_set: 64,
        sample_every: 2,
    }
}
#[test]
fn simultaneous_feedback_and_device_predicate() {
    let waits = Arc::new(AtomicUsize::new(0));
    let mut pipe =
        ResidentPipeline::with_shared_budget(AddQueue(waits.clone()), 4096, EvictionPolicy::Lru, 2);
    let inputs = [input(), input(), input()];
    let r = region(&inputs);
    let one = Arc::new(Scalar::new(1.));
    let initial = [one.clone(), one.clone()];
    let step = std::slice::from_ref(&one);
    let empty = pipe
        .repeat(&r, &initial, [], |_, _, _| unreachable!())
        .unwrap();
    assert!(Arc::ptr_eq(&one, &empty.state[0]));
    assert_eq!(empty.completed, 0);
    let out = pipe
        .repeat(
            &r,
            &initial,
            std::iter::repeat_n(step, 8),
            |mut boundary, t, out| {
                if t % 2 != 0 {
                    return Ok(false);
                }
                let mut x = [0f32];
                boundary
                    .download_output(&out.buffers[2], &mut MutableBufferView::from_slice(&mut x))?;
                Ok(x[0] >= 20.)
            },
        )
        .unwrap();
    // (1,1) -> (2,2) -> (3,4) -> (5,7) -> (8,12)
    assert_eq!(out.completed, 4);
    assert_eq!(waits.load(Ordering::Relaxed), 2);
    assert_eq!((out.state[0].0, out.state[1].0), (8., 12.));
    assert_eq!(
        out.samples
            .iter()
            .map(|(t, b)| (*t, b[0].0, b[1].0))
            .collect::<Vec<_>>(),
        [(2, 7., 8.), (4, 20., 24.)]
    );
    assert_eq!(one.0, 1.);
    drop(out);
    drop(empty);
    drop(initial);
    drop(one);
    assert_eq!(pipe.memory().unwrap().live_bytes, 0);
}

#[test]
fn invalid_input_and_cancellation_drain_then_retry() {
    let waits = Arc::new(AtomicUsize::new(0));
    let mut pipe = ResidentPipeline::new(AddQueue(waits.clone()), 4096, EvictionPolicy::Lru, 2);
    let inputs = [input(), input(), input()];
    let mut r = region(&inputs);
    let one = Arc::new(Scalar::new(1.));
    let initial = [one.clone(), one.clone()];
    let step = std::slice::from_ref(&one);
    let err = pipe
        .repeat(&r, &initial, [step, &[]], |_, _, _| Ok(false))
        .err()
        .unwrap();
    assert_eq!(err.code(), ErrorCode::InvalidBuffer);
    let err = pipe
        .repeat(&r, &initial, [step, step], |_, _, _| {
            Err(TensorError::new(ErrorCode::Cancelled, "stop"))
        })
        .err()
        .unwrap();
    assert_eq!(err.code(), ErrorCode::Cancelled);
    assert_eq!(waits.load(Ordering::Relaxed), 2);
    let out = pipe
        .repeat(&r, &initial, [step, step], |_, _, _| Ok(false))
        .unwrap();
    pipe.finish().unwrap();
    assert_eq!(out.samples[0].1[0].0, 7.);
    r.sample_every = 0;
    assert!(
        pipe.repeat(&r, &initial, [step], |_, _, _| Ok(false))
            .is_err()
    );
}
