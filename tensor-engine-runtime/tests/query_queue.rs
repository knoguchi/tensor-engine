use std::{
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};
use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{Device, DeviceOp, Query, QueryQueue};

#[derive(Default)]
struct Mock {
    block_compute: Option<mpsc::Receiver<()>>,
    block_finish: Option<mpsc::Receiver<()>>,
    draining: Option<mpsc::Sender<()>>,
    fail: bool,
}

impl Device for Mock {
    type Buffer = Vec<u8>;
    fn workspace(&self, _: &DeviceOp<'_>) -> Option<usize> {
        Some(0)
    }
    fn upload(&mut self, v: BufferView<'_>) -> Result<Self::Buffer, TensorError> {
        Ok(v.as_slice::<u8>()?.to_vec())
    }
    fn compute(
        &mut self,
        _: &DeviceOp<'_>,
        inputs: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError> {
        if let Some(wait) = self.block_compute.take() {
            let _ = wait.recv_timeout(Duration::from_secs(5));
        }
        Ok(inputs[0].clone())
    }
    fn download(&mut self, b: &Self::Buffer, out: &mut [u8]) -> Result<(), TensorError> {
        out.copy_from_slice(b);
        Ok(())
    }
    fn finish(&mut self) -> Result<(), TensorError> {
        if let Some(tx) = self.draining.take() {
            let _ = tx.send(());
        }
        if let Some(wait) = self.block_finish.take() {
            let _ = wait.recv_timeout(Duration::from_secs(5));
        }
        if std::mem::take(&mut self.fail) {
            return Err(TensorError::new(ErrorCode::Internal, "deferred failure"));
        }
        Ok(())
    }
}

fn execute(q: &Query<'_, Mock>, budget: usize) -> Result<(), ErrorCode> {
    let graph: Graph = "(graph (per_row x Float32) (output (sqrt (sqrt x))))"
        .parse()
        .unwrap();
    let ty = TensorDescriptor::new(DType::Float32, [1]);
    let g = graph.resolve(std::slice::from_ref(&ty)).unwrap();
    let inputs = [TensorBatch {
        descriptor: ty.clone(),
        rows: 1,
        is_constant: false,
        data: BufferView::from_slice(&[1f32]),
    }];
    let mut out = [0f32];
    let mut outputs = [TensorBatchOutput {
        descriptor: ty,
        rows: 1,
        data: MutableBufferView::from_slice(&mut out),
    }];
    q.execute(&g, &inputs, &mut outputs, budget)
        .map_err(|e| e.code())?;
    assert_eq!(out, [1.]);
    Ok(())
}
fn wait(condition: impl Fn() -> bool) {
    let start = Instant::now();
    while !condition() {
        assert!(start.elapsed() < Duration::from_secs(3));
        thread::yield_now();
    }
}

#[test]
fn cancelling_blocked_fifo_head_allows_smaller_job_to_start() {
    let (go, blocked) = mpsc::channel();
    let queue = QueryQueue::new(
        vec![
            Mock::default(),
            Mock {
                block_compute: Some(blocked),
                ..Default::default()
            },
        ],
        24,
        2,
    )
    .unwrap();
    let first = queue.query();
    let head = queue.query();
    let small = queue.query();
    thread::scope(|scope| {
        let a = scope.spawn(|| execute(&first, 12));
        wait(|| queue.stats().live_bytes > 0);
        let b = scope.spawn(|| execute(&head, 16));
        wait(|| queue.stats().waiting == 1);
        let c = scope.spawn(|| execute(&small, 12));
        wait(|| queue.stats().waiting == 2);
        assert_eq!(
            execute(&queue.query(), 8),
            Err(ErrorCode::ResourceExhausted)
        );
        assert!(head.cancel());
        assert!(!head.cancel());
        assert_eq!(b.join().unwrap(), Err(ErrorCode::Cancelled));
        assert_eq!(head.submitted_ops(), 0);
        c.join().unwrap().unwrap();
        assert_eq!(queue.stats().reserved_bytes, 12);
        go.send(()).unwrap();
        a.join().unwrap().unwrap();
    });
    let s = queue.stats();
    assert_eq!(
        (s.peak_running, s.peak_reserved_bytes, s.peak_waiting),
        (2, 24, 2)
    );
    assert_eq!(
        (s.running, s.waiting, s.live_bytes, s.reserved_bytes),
        (0, 0, 0, 0)
    );
    assert_eq!((s.rejected, s.cancelled), (1, 1));
}

#[test]
fn cancellation_retains_lease_until_drain() {
    let (compute, blocked) = mpsc::channel();
    let (finish, drain) = mpsc::channel();
    let (signal, started) = mpsc::channel();
    let queue = QueryQueue::new(
        vec![Mock {
            block_compute: Some(blocked),
            block_finish: Some(drain),
            draining: Some(signal),
            fail: false,
        }],
        12,
        0,
    )
    .unwrap();
    let active = queue.query();
    thread::scope(|scope| {
        let t = scope.spawn(|| execute(&active, 12));
        wait(|| queue.stats().live_bytes > 0);
        assert!(active.cancel());
        compute.send(()).unwrap();
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_eq!(active.submitted_ops(), 1);
        assert_eq!(queue.stats().reserved_bytes, 12);
        assert_eq!(
            execute(&queue.query(), 12),
            Err(ErrorCode::ResourceExhausted)
        );
        finish.send(()).unwrap();
        assert_eq!(t.join().unwrap(), Err(ErrorCode::Cancelled));
    });
    assert_eq!(queue.stats().live_bytes, 0);
    assert_eq!(queue.stats().reserved_bytes, 0);
    execute(&queue.query(), 12).unwrap();
}

#[test]
fn pre_cancel_rejection_and_backend_error_do_not_leak() {
    let queue = QueryQueue::new(
        vec![Mock {
            fail: true,
            ..Default::default()
        }],
        12,
        1,
    )
    .unwrap();
    let pre = queue.query();
    assert!(pre.cancel());
    assert_eq!(execute(&pre, 12), Err(ErrorCode::Cancelled));
    for budget in [0, 13] {
        assert_eq!(
            execute(&queue.query(), budget),
            Err(ErrorCode::ResourceExhausted)
        );
    }
    assert_eq!(execute(&queue.query(), 12), Err(ErrorCode::Internal));
    let done = queue.query();
    execute(&done, 12).unwrap();
    assert!(!done.cancel());
    assert!(execute(&done, 12).is_err());
    let s = queue.stats();
    assert_eq!(
        (s.running, s.waiting, s.live_bytes, s.reserved_bytes),
        (0, 0, 0, 0)
    );
}

#[test]
fn external_cancel_flag_releases_waiting_and_running_slots() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    let (go, blocked) = mpsc::channel();
    let queue = QueryQueue::new(
        vec![Mock {
            block_compute: Some(blocked),
            ..Default::default()
        }],
        12,
        2,
    )
    .unwrap();
    let running_flag = Arc::new(AtomicBool::new(false));
    let waiting_flag = Arc::new(AtomicBool::new(false));
    let running = queue.query_with_cancellation(Some(running_flag.clone()));
    let waiting = queue.query_with_cancellation(Some(waiting_flag.clone()));
    thread::scope(|scope| {
        let a = scope.spawn(|| execute(&running, 12));
        wait(|| queue.stats().running == 1);
        let b = scope.spawn(|| execute(&waiting, 12));
        wait(|| queue.stats().waiting == 1);
        waiting_flag.store(true, Ordering::Release);
        assert_eq!(b.join().unwrap(), Err(ErrorCode::Cancelled));
        assert_eq!(waiting.submitted_ops(), 0);
        running_flag.store(true, Ordering::Release);
        assert_eq!(queue.stats().reserved_bytes, 12);
        go.send(()).unwrap();
        assert_eq!(a.join().unwrap(), Err(ErrorCode::Cancelled));
    });
    assert_eq!(queue.stats().reserved_bytes, 0);
    execute(&queue.query(), 12).unwrap();
}

#[test]
fn retained_weights_and_cancelled_work_share_one_budget() {
    use std::sync::Arc;

    let (go, blocked) = mpsc::channel();
    let queue = Arc::new(
        QueryQueue::new(
            vec![
                Mock::default(),
                Mock {
                    block_compute: Some(blocked),
                    ..Default::default()
                },
            ],
            24,
            0,
        )
        .unwrap(),
    );
    let weights = queue.try_retain(8).unwrap();
    let running = queue.query();
    thread::scope(|scope| {
        let work = scope.spawn(|| execute(&running, 12));
        wait(|| queue.stats().live_bytes != 0);
        assert!(queue.try_retain(5).is_none());
        assert_eq!(
            execute(&queue.query(), 8),
            Err(ErrorCode::ResourceExhausted)
        );
        assert!(running.cancel());
        assert_eq!(queue.stats().reserved_bytes, 12);
        go.send(()).unwrap();
        assert_eq!(work.join().unwrap(), Err(ErrorCode::Cancelled));
    });
    let stats = queue.stats();
    assert_eq!(
        (
            stats.reserved_bytes,
            stats.retained_bytes,
            stats.peak_committed_bytes
        ),
        (0, 8, 20)
    );
    execute(&queue.query(), 16).unwrap();
    drop(weights);
    assert_eq!(queue.stats().retained_bytes, 0);
    execute(&queue.query(), 24).unwrap();
}
