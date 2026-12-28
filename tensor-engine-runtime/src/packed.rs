use std::sync::OnceLock;

use tensor_engine_core::TensorBatch;
use tensor_engine_cpu::PackedMatrix;
use tensor_engine_ir::Graph;

/// Copies of the shared matrices of a graph that make products on the CPU
/// faster. Pass them to [`execute_packed`](crate::execute_packed).
///
/// A matrix is copied by the first product on the CPU that is faster with a
/// copy. All copies together take up to as much memory as the shared inputs,
/// until this value is dropped. Several threads can use it at once.
#[derive(Debug)]
pub struct PackedInputs {
    /// By the position of the graph input. `None` in a slot means that the
    /// input cannot be copied.
    slots: Vec<OnceLock<Option<PackedMatrix>>>,
}

impl PackedInputs {
    /// Makes room for the inputs of `graph`, without copying anything yet.
    pub fn new(graph: &Graph) -> Self {
        Self {
            slots: graph.inputs().iter().map(|_| OnceLock::new()).collect(),
        }
    }

    /// The copy of `matrix`, which is the input `index`, for a product with
    /// `lhs`.
    pub(crate) fn get(
        &self,
        index: usize,
        lhs: &TensorBatch<'_>,
        matrix: &TensorBatch<'_>,
    ) -> Option<&PackedMatrix> {
        let stored = if lhs.is_constant { 1 } else { lhs.rows };
        let rows = match lhs.descriptor.shape[..] {
            [k, _] => k.saturating_mul(stored),
            _ => stored,
        };
        if rows < PackedMatrix::MIN_ROWS {
            return None;
        }
        self.slots
            .get(index)?
            .get_or_init(|| PackedMatrix::new(matrix))
            .as_ref()
    }
}
