//! Physical buffer assignments for repeated, ordered graph execution.
use crate::StoragePlan;
use tensor_engine_core::{ErrorCode, TensorError};
use tensor_engine_ir::{Cardinality, Node, ResolvedGraph, ValueId};

/// A persistent allocation identified by its first logical owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Allocation {
    /// Shared inputs, scalars and ordered scratch, in bytes.
    Common(usize),
    /// Per-row input or exported output, in bytes per row per I/O slot.
    Io(usize),
}

/// Stable buffer bindings for all positive batch sizes through a maximum.
/// The backend must use compatible raw storage for all scratch values and
/// order each write after every prior read of the same allocation.
pub struct BufferPlan {
    bindings: Vec<ValueId>,
    allocations: Vec<(ValueId, Allocation)>,
    common: usize,
    io: usize,
}

fn overflow() -> TensorError {
    TensorError::new(ErrorCode::SizeOverflow, "graph buffer size overflow")
}

impl BufferPlan {
    /// Plan a recorded graph at its maximum row count. No data is allocated
    /// for tensors. Temporary slots use the smallest sufficient free capacity.
    pub fn new(graph: &ResolvedGraph<'_>, max_rows: usize) -> Result<Self, TensorError> {
        if max_rows == 0 {
            return Err(TensorError::new(
                ErrorCode::InputMismatch,
                "expected a positive row count",
            ));
        }
        let storage = StoragePlan::new(graph, max_rows)?;
        let ir = graph.graph();
        let mut plan = Self {
            bindings: ir.nodes().map(|(id, _)| id).collect(),
            allocations: Vec::new(),
            common: 0,
            io: 0,
        };
        let mut scratch: Vec<(ValueId, usize, usize)> = Vec::new();
        for (id, node) in ir.nodes() {
            let owner = storage.owner(id);
            if owner != id {
                plan.bindings[id.index()] = plan.binding(owner);
                continue;
            }
            let bytes = storage.byte_len(id);
            if bytes == 0 {
                continue;
            }
            let input = matches!(node, Node::Input { .. });
            let exported = storage.last_use(id) == usize::MAX;
            let allocation = if (input || exported) && ir.cardinality(id) == Cardinality::PerRow {
                let width = bytes / max_rows;
                plan.io = plan.io.checked_add(width).ok_or_else(overflow)?;
                Allocation::Io(width)
            } else {
                // Constants survive every replay. An output may still be in
                // transit after the last compute operation has finished.
                if !input && !exported && !matches!(node, Node::Scalar { .. }) {
                    let until = storage.last_use(id);
                    if let Some((slot, _, last)) = scratch
                        .iter_mut()
                        .filter(|(_, capacity, last)| *last < id.index() && *capacity >= bytes)
                        .min_by_key(|(_, capacity, _)| *capacity)
                    {
                        plan.bindings[id.index()] = *slot;
                        *last = until;
                        continue;
                    }
                    scratch.push((id, bytes, until));
                }
                plan.common = plan.common.checked_add(bytes).ok_or_else(overflow)?;
                Allocation::Common(bytes)
            };
            plan.allocations.push((id, allocation));
        }
        plan.bytes(max_rows)?;
        Ok(plan)
    }

    /// Physical slot for a materialized value or its reshape alias.
    pub fn binding(&self, id: ValueId) -> ValueId {
        self.bindings[id.index()]
    }

    /// Allocate each common slot once and each I/O slot once per lane.
    pub fn allocations(&self) -> &[(ValueId, Allocation)] {
        &self.allocations
    }

    /// Total bytes for all common buffers plus the sum of I/O row capacities.
    pub fn bytes(&self, total_io_rows: usize) -> Result<usize, TensorError> {
        self.io
            .checked_mul(total_io_rows)
            .and_then(|bytes| self.common.checked_add(bytes))
            .ok_or_else(overflow)
    }

    /// Incremental bytes for one more row of I/O capacity.
    pub fn io_bytes_per_row(&self) -> usize {
        self.io
    }
}
