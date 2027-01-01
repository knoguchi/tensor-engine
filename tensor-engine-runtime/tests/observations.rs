//! Deterministic checks of queue order and publication, without a GPU.
use std::sync::{Arc, Mutex};
use tensor_engine_core::{BufferView, ErrorCode, TensorError};
use tensor_engine_runtime::{
    Device, DeviceOp, EvictionPolicy, ModelRequest, ObservationDevice, ResidentPipeline,
    ResidentStorage, StorageIdentity,
};

#[derive(Default)]
struct Value(StorageIdentity, u8);
impl ResidentStorage for Value {
    fn storage(&self) -> (&StorageIdentity, usize) {
        (&self.0, 1)
    }
    fn is_view(&self) -> bool {
        false
    }
}
#[derive(Default)]
struct Queue {
    log: Arc<Mutex<Vec<&'static str>>>,
    truncated: bool,
}
impl Device for Queue {
    type Buffer = Value;
    fn workspace(&self, _: &DeviceOp<'_>) -> Option<usize> {
        None
    }
    fn upload(&mut self, _: BufferView<'_>) -> Result<Value, TensorError> {
        unreachable!()
    }
    fn compute(&mut self, _: &DeviceOp<'_>, _: &[&Value]) -> Result<Value, TensorError> {
        unreachable!()
    }
    fn download(&mut self, buffer: &Value, data: &mut [u8]) -> Result<(), TensorError> {
        data[0] = buffer.1;
        Ok(())
    }
}
impl ObservationDevice for Queue {
    type Observation = Arc<Value>;
    fn stage_observation(&mut self, buffer: &Arc<Value>) -> Result<Arc<Value>, TensorError> {
        self.log.lock().unwrap().push("stage");
        Ok(buffer.clone())
    }
    fn read_observation(&mut self, ticket: Arc<Value>) -> Result<Vec<u8>, TensorError> {
        self.log.lock().unwrap().push("read");
        Ok(if self.truncated {
            vec![]
        } else {
            vec![ticket.1]
        })
    }
}
fn pipe(queue: Queue) -> ResidentPipeline<Queue> {
    ResidentPipeline::with_shared_budget(queue, 64, EvictionPolicy::Lru, 2)
}

#[test]
fn rejected_speculation_cannot_publish_even_if_error_is_caught() {
    let q = Queue::default();
    let log = q.log.clone();
    let mut p = pipe(q);
    let snapshot = Arc::new(Value(StorageIdentity::default(), 7));
    let mut unpublished = None;
    let request = ModelRequest::default();
    let result = p.run_cancellable(&request, |chain| {
        let err = chain
            .observe(
                &snapshot,
                |_| {
                    log.lock().unwrap().push("submit");
                    let value = Arc::new(Value::default());
                    unpublished = Some(Arc::downgrade(&value));
                    Ok(value)
                },
                |bytes| {
                    assert_eq!(bytes, [7]);
                    log.lock().unwrap().push("reject");
                    Err(TensorError::new(ErrorCode::InvalidBuffer, "rejected"))
                },
            )
            .err()
            .unwrap();
        assert_eq!(
            chain.observe_sync(&snapshot, |_| panic!()).unwrap_err(),
            err
        );
        Ok(42)
    });
    assert_eq!(result.unwrap_err().code(), ErrorCode::InvalidBuffer);
    assert_eq!(*log.lock().unwrap(), ["stage", "submit", "read", "reject"]);
    assert!(unpublished.unwrap().upgrade().is_none());
    assert_eq!(Arc::strong_count(&snapshot), 1);
    assert!(p.run_cancellable(&request, |_| Ok(())).is_err());
    let value = p
        .run_cancellable(&ModelRequest::default(), |chain| {
            let (v, _) = chain.observe(
                &snapshot,
                |_| Ok(9),
                |bytes| {
                    assert_eq!(bytes, [7]);
                    Ok(())
                },
            )?;
            Ok(v)
        })
        .unwrap();
    assert_eq!(value, 9);
}

#[test]
fn cancellation_drops_ticket_and_skips_validation() {
    let mut p = pipe(Queue::default());
    let input = Arc::new(Value::default());
    let req = ModelRequest::default();
    let result = p.run_cancellable(&req, |chain| {
        chain.observe(
            &input,
            |_| {
                assert!(req.cancel());
                Ok(())
            },
            |_| panic!(),
        )
    });
    assert_eq!(result.unwrap_err().code(), ErrorCode::Cancelled);
    assert_eq!(Arc::strong_count(&input), 1);
}

#[test]
fn short_read_and_nested_observation_fail_closed() {
    let input = Arc::new(Value::default());
    for truncated in [true, false] {
        let mut p = pipe(Queue {
            truncated,
            ..Default::default()
        });
        let result = p.run_cancellable(&ModelRequest::default(), |chain| {
            chain.observe(
                &input,
                |c| {
                    if !truncated {
                        let _ = c.observe_sync(&input, |_| panic!());
                    }
                    Ok(())
                },
                |_| panic!(),
            )
        });
        assert_eq!(
            result.unwrap_err().code(),
            if truncated {
                ErrorCode::InvalidBuffer
            } else {
                ErrorCode::InvalidGraph
            }
        );
        assert_eq!(Arc::strong_count(&input), 1);
    }
}

#[test]
fn caught_validation_panic_cannot_publish() {
    let mut p = pipe(Queue::default());
    let input = Arc::new(Value::default());
    let result = p.run_cancellable(&ModelRequest::default(), |chain| {
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            chain.observe(&input, |_| Ok(7), |_| panic!("validation interrupted"))
        }));
        assert!(panic.is_err());
        Ok(42)
    });
    assert_eq!(result.unwrap_err().code(), ErrorCode::InvalidGraph);
}
