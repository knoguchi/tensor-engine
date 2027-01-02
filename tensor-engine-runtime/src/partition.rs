//! Range dependencies for one bounded output task at a time.
//! The host supplies placement and transport. A plan never reserves memory.
mod automatic;
use crate::{
    resources::{Backend, Link, ResourceGraph, ResourceId},
    streaming::Task,
};
pub use automatic::Placement;
use std::ops::Range;
use tensor_engine_core::{ErrorCode, TensorError};

fn invalid(reason: &'static str) -> TensorError {
    TensorError::new(ErrorCode::InvalidGraph, reason)
}
fn overflow() -> TensorError {
    TensorError::new(ErrorCode::SizeOverflow, "partition extent overflow")
}

/// A rectangular slice of a row-major tensor. Rows and columns are absolute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Region {
    pub rows: Range<u64>,
    pub columns: Range<u64>,
}
impl Region {
    pub fn elements(&self) -> Result<u64, TensorError> {
        let len = |r: &Range<u64>| r.end.checked_sub(r.start).ok_or_else(overflow);
        len(&self.rows)?
            .checked_mul(len(&self.columns)?)
            .ok_or_else(overflow)
    }
}

/// One dependency, including local copies (empty route for identity).
#[derive(Debug, Clone)]
pub struct Exchange {
    pub region: Region,
    pub bytes: u64,
    pub route: Vec<Link>,
}

/// A retry keeps this key even if it moves to a different worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartialKey {
    pub output: Task,
    /// Half-open contraction interval. None for independent outputs.
    pub reduction: Option<Range<u64>>,
}

#[derive(Debug, Clone)]
pub struct Part {
    pub key: PartialKey,
    pub worker: ResourceId,
    /// Input order is left, right for matrix products.
    pub inputs: Vec<Exchange>,
    pub result: Exchange,
}

#[derive(Debug, Clone, Copy)]
pub enum Split {
    /// Disjoint outputs. Expand the input at both ends and clip at the domain.
    Rows { width: u64, before: u64, after: u64 },
    /// Partition output rows or split the contraction across workers.
    MatMul {
        inner: u64,
        weights: ResourceId,
        split_k: bool,
    },
}

/// Dense operands and partials use the same element size.
#[derive(Debug, Clone, Copy)]
pub struct Partition {
    pub source: ResourceId,
    pub sink: ResourceId,
    pub rows: u64,
    pub columns: u64,
    pub element_bytes: u64,
    pub split: Split,
}

/// Ordered dependencies for one output tile. The plan is immutable.
#[derive(Debug)]
pub struct Plan {
    generation: u64,
    parts: Vec<Part>,
    output: Region,
}

fn transfer<K: Eq>(
    graph: &ResourceGraph<K>,
    from: ResourceId,
    to: ResourceId,
    region: Region,
    size: u64,
) -> Result<Exchange, TensorError> {
    let bytes = region.elements()?.checked_mul(size).ok_or_else(overflow)?;
    let route = graph
        .route(from, to)
        .ok_or_else(|| invalid("unavailable exchange route"))?;
    Ok(Exchange {
        region,
        bytes,
        route,
    })
}

impl Part {
    /// Combined input and output payload on the executing worker.
    pub fn bytes(&self) -> Result<u64, TensorError> {
        self.inputs.iter().try_fold(self.result.bytes, |n, t| {
            n.checked_add(t.bytes).ok_or_else(overflow)
        })
    }
}
impl Partition {
    fn domain(&self, task: Task) -> Result<(Region, u64, u64), TensorError> {
        if task.start >= task.end
            || task.end > self.rows
            || self.columns == 0
            || self.element_bytes == 0
        {
            return Err(invalid("invalid partition domain"));
        }
        let output = Region {
            rows: task.start..task.end,
            columns: 0..self.columns,
        };
        output
            .elements()?
            .checked_mul(self.element_bytes)
            .ok_or_else(overflow)?;
        let (pos, len) = match self.split {
            Split::Rows { width: 0, .. } | Split::MatMul { inner: 0, .. } => {
                return Err(invalid("empty input width"));
            }
            Split::MatMul {
                inner,
                split_k: true,
                ..
            } => (0, inner),
            _ => (task.start, task.end - task.start),
        };
        Ok((output, pos, len))
    }
    fn fragment<K: Eq>(
        &self,
        graph: &ResourceGraph<K>,
        task: Task,
        output: &Region,
        worker: ResourceId,
        range: Range<u64>,
    ) -> Result<Part, TensorError> {
        let (pos, end) = (range.start, range.end);
        let (rows, reduction) = if matches!(self.split, Split::MatMul { split_k: true, .. }) {
            (output.rows.clone(), Some(pos..end))
        } else {
            (pos..end, None)
        };
        let input = |from, rows, columns| {
            transfer(
                graph,
                from,
                worker,
                Region { rows, columns },
                self.element_bytes,
            )
        };
        let inputs = match self.split {
            Split::Rows {
                width,
                before,
                after,
            } => vec![input(
                self.source,
                rows.start.saturating_sub(before)..rows.end.saturating_add(after).min(self.rows),
                0..width,
            )?],
            Split::MatMul { inner, weights, .. } => {
                let k = reduction.clone().unwrap_or(0..inner);
                vec![
                    input(self.source, rows.clone(), k.clone())?,
                    input(weights, k, 0..self.columns)?,
                ]
            }
        };
        let key = PartialKey {
            output: Task {
                start: rows.start,
                end: rows.end,
                ..task
            },
            reduction,
        };
        let result = transfer(
            graph,
            worker,
            self.sink,
            Region {
                rows,
                columns: 0..self.columns,
            },
            self.element_bytes,
        )?;
        Ok(Part {
            key,
            worker,
            inputs,
            result,
        })
    }

    /// Give the first workers one extra unit when the extent is uneven.
    /// The capability key describes the actual fragment, including tails.
    pub fn plan<K: Eq>(
        &self,
        graph: &ResourceGraph<K>,
        task: Task,
        workers: &[ResourceId],
        mut capability: impl FnMut(&Part) -> K,
    ) -> Result<Plan, TensorError> {
        if workers.is_empty() {
            return Err(invalid("no workers"));
        }
        let (output, mut pos, len) = self.domain(task)?;
        let count = len.min(workers.len() as u64);
        let mut parts = Vec::new();
        let mut allocations = Vec::new();
        for (i, &worker) in workers.iter().take(count as usize).enumerate() {
            let end = pos + len / count + u64::from((i as u64) < len % count);
            let part = self.fragment(graph, task, &output, worker, pos..end)?;
            let bytes = part.bytes()?;
            let key = capability(&part);
            let device = graph
                .resource(worker)
                .ok_or_else(|| invalid("unknown worker"))?;
            if device.backend == Backend::Storage
                || !device.capabilities.iter().any(|c| c.key == key)
            {
                return Err(invalid("unsupported partition kernel"));
            }
            allocations.push((worker, bytes));
            parts.push(part);
            pos = end;
        }
        // All fragments of this task can be active at the same time.
        // Unified or repeated destinations draw from the same physical pool.
        if !graph.fits(&allocations) {
            return Err(TensorError::new(
                ErrorCode::ResourceExhausted,
                "partition exceeds worker pool budget",
            ));
        }
        Ok(Plan {
            generation: graph.generation(),
            parts,
            output,
        })
    }
}

impl Plan {
    pub fn generation(&self) -> u64 {
        self.generation
    }
    pub fn parts(&self) -> &[Part] {
        &self.parts
    }
    pub fn output(&self) -> &Region {
        &self.output
    }

    /// Validate every partial before writing. Accept any arrival order.
    /// Row splits concatenate. K splits fold in increasing K order, starting
    /// from the first partial. Apply bias and activation only after this step.
    pub fn merge<'a, T: Copy + 'a>(
        &self,
        replies: impl IntoIterator<Item = (&'a PartialKey, &'a [T])>,
        out: &mut [T],
        mut reduce: impl FnMut(T, T) -> T,
    ) -> Result<(), TensorError> {
        if out.len() as u64 != self.output.elements()? {
            return Err(invalid("wrong merged extent"));
        }
        let mut slots = vec![None; self.parts.len()];
        let mut count = 0;
        for (key, data) in replies {
            let at = self
                .parts
                .binary_search_by_key(
                    &(key.output.start, key.reduction.as_ref().map(|r| r.start)),
                    |p| {
                        (
                            p.key.output.start,
                            p.key.reduction.as_ref().map(|r| r.start),
                        )
                    },
                )
                .map_err(|_| invalid("unknown partial"))?;
            let part = &self.parts[at];
            if size_of_val(data) as u64 != part.result.bytes
                || key != &part.key
                || data.len() as u64 != part.result.region.elements()?
                || slots[at].replace(data).is_some()
            {
                return Err(invalid("duplicate or mismatched partial"));
            }
            count += 1;
        }
        if count != slots.len() {
            return Err(invalid("missing partial"));
        }
        let mut offset = 0;
        for (i, data) in slots.into_iter().flatten().enumerate() {
            if self.parts[i].key.reduction.is_some() && i != 0 {
                for (v, &x) in out.iter_mut().zip(data) {
                    *v = reduce(*v, x);
                }
            } else {
                out[offset..offset + data.len()].copy_from_slice(data);
                offset += data.len();
            }
        }
        Ok(())
    }
}
