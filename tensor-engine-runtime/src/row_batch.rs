//! Planning for ordered pipelines whose internal tensors grow with batch size.

/// Largest common batch for a series of stages. Callers supply independent
/// rows up to the next dependency boundary. An ordered recurrence is allowed
/// inside a stage if it preserves row order and carries state across batches.
///
/// Sizes are estimates in bytes. Reserve persistent storage once. At each
/// stage include all inputs, outputs and scratch that can coexist there,
/// including earlier outputs that are still live. Stages reuse scratch.
/// Execution must still enforce its device budget.
#[derive(Clone, Copy, Debug)]
pub struct RowBatch {
    available: usize,
    rows: usize,
}

impl RowBatch {
    pub fn new(rows: usize, budget: usize, persistent: usize) -> Self {
        Self {
            available: budget.saturating_sub(persistent),
            rows: if persistent > budget { 0 } else { rows },
        }
    }

    /// Add a stage whose peak is `fixed + rows * per_row` bytes.
    pub fn stage(&mut self, fixed: usize, per_row: usize) {
        match self.available.checked_sub(fixed) {
            None => self.rows = 0,
            Some(bytes) => {
                if let Some(limit) = bytes.checked_div(per_row) {
                    self.rows = self.rows.min(limit);
                }
            }
        }
    }

    /// Zero means the caller must use a different execution path or stop.
    pub fn rows(self) -> usize {
        self.rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn live_stages_reuse_scratch() {
        let mut b = RowBatch::new(127, 1024, 256);
        b.stage(0, 4);
        assert_eq!(b.rows(), 127);
        b.stage(16, 8);
        b.stage(256, 4);
        assert_eq!(b.rows(), 94);
        b.stage(768, 0);
        assert_eq!(b.rows(), 94);
        b.stage(769, 0);
        assert_eq!(b.rows(), 0);
    }
    #[test]
    fn boundaries_and_pressure() {
        assert_eq!(RowBatch::new(0, 100, 0).rows(), 0);
        assert_eq!(RowBatch::new(1, 0, 1).rows(), 0);
        for n in [1, 31, 32, 33, 127, 128, 513] {
            let mut b = RowBatch::new(1024, 64 + 4 * n, 64);
            b.stage(0, 4);
            assert_eq!(b.rows(), n);
        }
        let mut b = RowBatch::new(2, usize::MAX, 1);
        b.stage(0, usize::MAX);
        assert_eq!(b.rows(), 0);
    }
}
