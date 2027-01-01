//! Ordered, bounded delivery of independent logical rows. The host owns
//! the authoritative commit cursor and fences obsolete attempts.
use crate::resources::WorkerId;
use tensor_engine_core::{Element, ErrorCode, TensorError};

/// Keep this identity stable across retries. Change execution for a new
/// graph, layout, numerical policy or task partitioning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Stage {
    pub execution: u64,
    pub stage: u64,
    pub snapshot: u64,
}

/// One logical result, independent of physical placement. End is exclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Task {
    pub stage: Stage,
    pub start: u64,
    pub end: u64,
}

/// The host assigns a fresh attempt when restarting a stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attempt {
    pub generation: u64,
    pub number: u64,
    pub worker: WorkerId,
}

/// Ready means the caller filled the complete range or committed it.
/// Pending transfers no ownership. The host should wait for readiness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Readiness {
    Ready,
    Pending,
}

pub trait Source<T> {
    /// Reproduce the same snapshot on restart. Fill the entire slice on success.
    fn read(&mut self, task: Task, input: &mut [T]) -> Result<Readiness, TensorError>;
}

pub trait Sink<T> {
    /// First uncommitted row for this stage, initially zero. Reject stale attempts.
    fn cursor(&mut self, stage: Stage, attempt: Attempt) -> Result<u64, TensorError>;
    /// Atomically verify the active attempt and cursor == task.start, publish
    /// the data and advance the cursor to task.end. Pending means no commit.
    /// On error the runner checks the cursor before trying to publish again.
    fn commit(
        &mut self,
        task: Task,
        attempt: Attempt,
        output: &[T],
    ) -> Result<Readiness, TensorError>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Produced(Task),
    Delivered(Task),
    WaitingForSource,
    WaitingForSink,
    Finished,
}

#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub rows: u64,
    pub tile_rows: usize,
    /// Element counts per logical row.
    pub input_width: usize,
    pub output_width: usize,
    pub max_tasks: usize,
    /// Host tensor payload only. Account for device and executor scratch separately.
    pub bytes: usize,
}

/// One input slot and a ring of complete output slots. No per-stage task list.
pub struct Stream<I, O> {
    stage: Stage,
    attempt: Attempt,
    config: Window,
    input: Vec<I>,
    output: Vec<O>,
    slots: usize,
    head: usize,
    queued: usize,
    first: u64,
    next: u64,
    initialized: bool,
    check_commit: bool,
    loaded: bool,
    draining: bool,
}

fn invalid(reason: &'static str) -> TensorError {
    TensorError::new(ErrorCode::InvalidGraph, reason)
}
fn capacity() -> TensorError {
    TensorError::new(
        ErrorCode::ResourceExhausted,
        "stream window exceeds host capacity",
    )
}
fn allocate<T: Element + Default>(len: usize) -> Result<Vec<T>, TensorError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| capacity())?;
    v.resize(len, T::default());
    Ok(v)
}

impl<I: Element + Default, O: Element + Default> Stream<I, O> {
    pub fn new(stage: Stage, attempt: Attempt, config: Window) -> Result<Self, TensorError> {
        let Window {
            rows,
            tile_rows,
            input_width,
            output_width,
            max_tasks,
            bytes,
        } = config;
        if [tile_rows, input_width, output_width, max_tasks].contains(&0) {
            return Err(invalid("zero stream extent"));
        }
        let n = rows.min(tile_rows as u64) as usize;
        let input = n.checked_mul(input_width).ok_or_else(capacity)?;
        let output = n.checked_mul(output_width).ok_or_else(capacity)?;
        let remaining = bytes
            .checked_sub(input.checked_mul(size_of::<I>()).ok_or_else(capacity)?)
            .ok_or_else(capacity)?;
        let per_output = output.checked_mul(size_of::<O>()).ok_or_else(capacity)?;
        let slots = max_tasks
            .min(remaining.checked_div(per_output).unwrap_or(0))
            .min(usize::try_from(rows.div_ceil(tile_rows as u64)).unwrap_or(usize::MAX));
        if rows != 0 && slots == 0 {
            return Err(capacity());
        }
        Ok(Self {
            stage,
            attempt,
            config,
            input: allocate(input)?,
            output: allocate(output * slots)?,
            slots,
            head: 0,
            queued: 0,
            first: 0,
            next: 0,
            initialized: false,
            check_commit: false,
            loaded: false,
            draining: false,
        })
    }
    pub fn slots(&self) -> usize {
        self.slots
    }
    pub fn payload_bytes(&self) -> usize {
        size_of_val(self.input.as_slice()) + size_of_val(self.output.as_slice())
    }
    pub fn in_flight(&self) -> usize {
        self.queued + usize::from(self.loaded)
    }
    fn task(&self, start: u64) -> Task {
        Task {
            stage: self.stage,
            start,
            end: start
                .saturating_add(self.config.tile_rows as u64)
                .min(self.config.rows),
        }
    }
    fn slot(&self, index: usize, task: Task) -> std::ops::Range<usize> {
        let start = index * (self.output.len() / self.slots);
        start..start + (task.end - task.start) as usize * self.config.output_width
    }
    fn delivered(&mut self, task: Task) -> Step {
        self.first = task.end;
        self.head = (self.head + 1) % self.slots;
        self.queued -= 1;
        self.draining = false;
        self.check_commit = false;
        Step::Delivered(task)
    }

    /// Advance by at most one computation or delivery. Reuse the same source
    /// and sink. The executor must overwrite the output and be replayable.
    /// After a compute error the input stays live. Drop to cancel and release
    /// the window. A new runner consults the sink before reading anything.
    pub fn step(
        &mut self,
        source: &mut impl Source<I>,
        sink: &mut impl Sink<O>,
        execute: impl FnOnce(Task, &[I], &mut [O]) -> Result<(), TensorError>,
    ) -> Result<Step, TensorError> {
        if !self.initialized {
            let cursor = sink.cursor(self.stage, self.attempt)?;
            if cursor > self.config.rows
                || (cursor != self.config.rows
                    && !cursor.is_multiple_of(self.config.tile_rows as u64))
            {
                return Err(invalid("invalid committed prefix"));
            }
            self.first = cursor;
            self.next = cursor;
            self.initialized = true;
        }
        if self.first == self.config.rows {
            return Ok(Step::Finished);
        }
        if !self.draining && self.queued < self.slots && self.next < self.config.rows {
            let task = self.task(self.next);
            let len = (task.end - task.start) as usize * self.config.input_width;
            if !self.loaded {
                self.loaded = source.read(task, &mut self.input[..len])? == Readiness::Ready;
            }
            if self.loaded {
                let range = self.slot((self.head + self.queued) % self.slots, task);
                execute(task, &self.input[..len], &mut self.output[range])?;
                self.loaded = false;
                self.queued += 1;
                self.next = task.end;
                return Ok(Step::Produced(task));
            }
            if self.queued == 0 {
                return Ok(Step::WaitingForSource);
            }
        }
        self.draining = true;
        let task = self.task(self.first);
        if self.check_commit {
            let cursor = sink.cursor(self.stage, self.attempt)?;
            if cursor == task.end {
                return Ok(self.delivered(task));
            }
            if cursor != task.start {
                return Err(invalid("unexpected sink cursor"));
            }
        }
        self.check_commit = true;
        let result = sink.commit(task, self.attempt, &self.output[self.slot(self.head, task)])?;
        self.check_commit = false;
        match result {
            Readiness::Ready => Ok(self.delivered(task)),
            Readiness::Pending => Ok(Step::WaitingForSink),
        }
    }
}
