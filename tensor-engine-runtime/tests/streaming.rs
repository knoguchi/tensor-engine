use tensor_engine_core::{ErrorCode, TensorError};
use tensor_engine_runtime::{resources::WorkerId, streaming::*};

struct Input;
impl Source<u8> for Input {
    fn read(&mut self, task: Task, data: &mut [u8]) -> Result<Readiness, TensorError> {
        assert_eq!(task.start, u64::MAX - 7);
        data.fill(17);
        Ok(Readiness::Ready)
    }
}

#[derive(Default)]
struct Output {
    queries: u32,
    writes: u32,
}
impl Sink<u16> for Output {
    fn cursor(&mut self, _: Stage, _: Attempt) -> Result<u64, TensorError> {
        self.queries += 1;
        if self.queries == 2 {
            return Err(TensorError::new(ErrorCode::Internal, "cursor unavailable"));
        }
        Ok(u64::MAX - 7)
    }
    fn commit(&mut self, t: Task, _: Attempt, y: &[u16]) -> Result<Readiness, TensorError> {
        assert_eq!(t.end, u64::MAX);
        assert_eq!(y, &[34; 7]);
        self.writes += 1;
        if self.writes == 1 {
            return Err(TensorError::new(
                ErrorCode::Internal,
                "failed before publication",
            ));
        }
        Ok(Readiness::Ready)
    }
}

#[test]
fn retry_before_commit_waits_for_ledger_and_preserves_output() {
    let stage = Stage {
        execution: 1,
        stage: 2,
        snapshot: 3,
    };
    let attempt = Attempt {
        generation: 1,
        number: 1,
        worker: WorkerId {
            node: 0,
            incarnation: 1,
        },
    };
    let window = Window {
        rows: u64::MAX,
        tile_rows: 8,
        input_width: 1,
        output_width: 1,
        max_tasks: 1,
        bytes: 24,
    };
    let mut run = Stream::new(stage, attempt, window).unwrap();
    let mut sink = Output::default();
    let mut calls = 0;
    let mut compute = |_: Task, x: &[u8], y: &mut [u16]| {
        calls += 1;
        for (a, b) in x.iter().zip(y) {
            *b = u16::from(*a) * 2;
        }
        Ok(())
    };
    let mut step = |sink: &mut Output| run.step(&mut Input, sink, &mut compute);
    assert!(matches!(step(&mut sink), Ok(Step::Produced(_))));
    assert!(step(&mut sink).is_err());
    assert!(step(&mut sink).is_err());
    assert_eq!(sink.writes, 1);
    assert!(matches!(step(&mut sink), Ok(Step::Delivered(_))));
    assert_eq!(step(&mut sink), Ok(Step::Finished));
    assert_eq!((calls, sink.queries, sink.writes), (1, 3, 2));
}
