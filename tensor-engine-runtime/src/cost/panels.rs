//! Compare warm K schedules. Panel costs stay separate from ordinary
//! placement because synchronous K uploads include buffer retirement.
use super::{BTreeMap, CostModel, copy_ns};

#[derive(Default)]
pub(super) struct PanelCosts {
    pageable: BTreeMap<usize, u64>,
    host: BTreeMap<usize, u64>,
    pinned: BTreeMap<usize, u64>,
    joint: BTreeMap<usize, u64>,
    compute: Option<(f64, f64)>,
}

impl CostModel {
    /// Synchronous upload with allocation and release. Use the lower
    /// quartile in ns for a conservative switch to double buffering.
    pub fn k_panel_upload(&mut self, bytes: usize, ns: u64) {
        if bytes > 0 && ns > 0 {
            self.panels.pageable.insert(bytes, ns);
        }
    }

    /// Upper quartile times in ns for staging, pinned DMA, and concurrent
    /// staging of the next buffer while uploading the current buffer.
    pub fn k_panel_staging(&mut self, bytes: usize, host: u64, pinned: u64, joint: u64) {
        if bytes > 0 && host > 0 && pinned > 0 && joint > 0 {
            self.panels.host.insert(bytes, host);
            self.panels.pinned.insert(bytes, pinned);
            self.panels.joint.insert(bytes, joint);
        }
    }

    /// Calibrate the fixed cost of a tiny resident GEMM and total time
    /// for a larger one, in ns. Work is measured in multiply-add pairs.
    pub fn k_panel_compute(&mut self, launch_ns: u64, macs: u64, total_ns: u64) {
        self.panels.compute = if launch_ns > 0 && macs > 0 && total_ns >= launch_ns {
            Some((
                launch_ns as f64,
                (total_ns - launch_ns) as f64 / macs as f64,
            ))
        } else {
            None
        };
    }

    pub(crate) fn k_schedule(
        &self,
        [m, k, n]: [usize; 3],
        [rows, depth, cols]: [usize; 3],
    ) -> bool {
        let costs = &self.panels;
        let Some((launch, rate)) = costs.compute else {
            return false;
        };
        if depth < 2 || depth >= k || costs.pageable.is_empty() || costs.host.is_empty() {
            return false;
        }
        let (mut sync, mut pipe) = (0., 0.);
        for (r, h) in crate::tiles::parts(m, rows) {
            for (c, w) in crate::tiles::parts(n, cols) {
                let repeats = h as f64 * w as f64;
                let compute = |d| rate * r as f64 * c as f64 * d as f64;
                let price = |table: &BTreeMap<usize, u64>, d: usize| {
                    copy_ns(table, 4 * r * d) + copy_ns(table, 4 * c * d)
                };
                for (d, count) in crate::tiles::parts(k, depth) {
                    // X slices need packing except for vectors. Full-width
                    // W is borrowed directly on the synchronous path.
                    let left = if r > 1 {
                        copy_ns(&costs.host, 4 * r * d)
                    } else {
                        0.
                    };
                    let right = if c < n {
                        copy_ns(&costs.host, 4 * c * d)
                    } else {
                        0.
                    };
                    sync += repeats
                        * count as f64
                        * (price(&costs.pageable, d) + left + right + launch + compute(d));
                }

                // The first staging copy and last GEMM cannot overlap.
                // The middle iterations overlap DMA(i), staging(i+1)
                // and GEMM(i-1). Use joint measurements for contention.
                let d = depth / 2;
                let count = k.div_ceil(d);
                let last = k - (count - 1) * d;
                let dma = price(&costs.pinned, d);
                let stage = price(&costs.host, d);
                let joint = price(&costs.joint, d).max(dma).max(stage);
                let tail = dma
                    .max(price(&costs.host, last))
                    .max(price(&costs.joint, last));
                // depth < k guarantees at least three half panels.
                let ns = stage
                    + joint
                    + (count - 3) as f64 * joint.max(compute(d))
                    + tail.max(compute(d))
                    + price(&costs.pinned, last).max(compute(d))
                    + compute(last)
                    + count as f64 * launch;
                pipe += repeats * ns;
            }
        }
        pipe < sync
    }
}

#[test]
fn staging_contention_and_launch_cost_can_each_reject_pipelining() {
    let mut model = CostModel::default();
    let choose = |m: &CostModel| m.k_schedule([1, 33, 4], [1, 8, 4]);
    model.k_panel_upload(1024, 100);
    model.k_panel_staging(1024, 10, 20, 25);
    assert!(!choose(&model));
    model.k_panel_compute(1, 100, 1);
    assert!(choose(&model));
    model.k_panel_staging(1024, 500, 20, 25);
    assert!(!choose(&model));
    model.k_panel_staging(1024, 10, 20, 500);
    assert!(!choose(&model));
    model.k_panel_staging(1024, 10, 20, 25);
    model.k_panel_compute(500, 100, 500);
    assert!(!choose(&model));
    model.k_panel_compute(1, 100, 1);
    assert!(model.k_schedule([3, 33, 7], [2, 7, 4]));
    assert!(!model.k_schedule([3, 33, 7], [2, 1, 4]));
    assert!(!model.k_schedule([3, 33, 7], [2, 33, 4]));
}
