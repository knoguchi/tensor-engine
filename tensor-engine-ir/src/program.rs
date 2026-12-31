use tensor_engine_core::TensorDescriptor;

use crate::Graph;

/// A graph, and how often it runs.
#[derive(Debug)]
pub struct Program {
    /// One step, if there is a loop. Its last inputs are then the states.
    pub graph: Graph,
    pub repeat: Option<Loop>,
}

/// How the steps of a loop follow each other. Shapes can differ between steps,
/// so each one is resolved.
///
/// Positions of inputs count only the inputs that are not shared.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Loop {
    pub limit: Limit,
    /// What each state starts with.
    pub states: Vec<Start>,
    /// What each state becomes after a step.
    pub next: Vec<Source>,
    /// A `UInt32` output with one element. A step in which it is not 0 is the
    /// last one, and its results are not collected.
    pub until: Option<usize>,
    /// The outputs to join along their first axis.
    pub collect: Vec<usize>,
    /// Collect steps divisible by this stride, counting from one.
    pub collect_every: std::num::NonZeroU32,
    /// Also collect the limit step if it falls between samples.
    pub collect_last: bool,
}

/// The first value of a state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Start {
    Input(usize),
    /// Zeros, or no elements at all if a dimension is 0.
    Zeros(TensorDescriptor),
}

/// The highest number of steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limit {
    Fixed(u32),
    /// A `UInt32` input with one element.
    Input(usize),
}

/// A value of a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Input(usize),
    Output(usize),
}

impl Program {
    /// The number of inputs that the caller binds, without the shared ones.
    pub fn input_count(&self) -> usize {
        let all = self.graph.inputs().iter();
        let per_row = all.filter(|&&id| self.graph.cardinality(id) == crate::Cardinality::PerRow);
        per_row.count() - self.repeat.as_ref().map_or(0, |repeat| repeat.states.len())
    }
}
