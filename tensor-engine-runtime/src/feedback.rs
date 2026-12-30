//! Feedback from the previous shared product in this session.
use crate::{CostModel, MatmulWorkload, worker::WeightId};
use std::time::Duration;
use tensor_engine_cpu::PackedMatrix;

/// Host-clock offsets from submitting a CPU task. The device branch
/// includes host staging and output download, not just kernel time.
#[derive(Default, Debug, Clone, Copy)]
pub struct MatmulTiming {
    pub dispatch: Duration,
    pub cpu_done: Duration,
    pub device_done: Duration,
    pub planned_cpu_rows: usize,
    pub cpu_rows: usize,
}

impl MatmulTiming {
    /// Time between the device branch returning and the CPU finishing.
    pub fn waiting_for_cpu(self) -> Duration {
        self.cpu_done.saturating_sub(self.device_done)
    }

    /// Time between CPU completion and the device branch returning.
    pub fn waiting_for_device(self) -> Duration {
        self.device_done.saturating_sub(self.cpu_done)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Observation {
    pub workload: MatmulWorkload,
    pub weight: WeightId,
    pub timing: MatmulTiming,
    pending: Option<usize>,
    reference: Option<Duration>,
}

impl Observation {
    pub fn record(
        previous: Option<Self>,
        workload: MatmulWorkload,
        weight: WeightId,
        timing: MatmulTiming,
        model: &CostModel,
    ) -> Self {
        let mut now = Self {
            workload,
            weight,
            timing,
            pending: None,
            reference: None,
        };
        let planned = timing.planned_cpu_rows;
        let previous = previous.filter(|p| p.matches(workload, Some(weight), planned));
        if timing.cpu_rows == planned {
            now.pending = now.neighbor(model).filter(|&r| r != planned);
            if let Some(last) = previous
                && now.pending.is_some()
                && last.pending == now.pending
                && last.timing.cpu_rows == planned
            {
                // Require two agreeing observations. The alternative must
                // beat both completed splits to remain in use.
                now.reference = Some(now.elapsed().min(last.elapsed()));
            }
        } else if let Some(limit) = previous.and_then(|p| p.reference)
            && now.elapsed() < limit
        {
            now.pending = Some(timing.cpu_rows);
            now.reference = Some(limit);
        }
        now
    }

    fn elapsed(&self) -> Duration {
        self.timing.cpu_done.max(self.timing.device_done)
    }

    fn matches(&self, workload: MatmulWorkload, key: Option<WeightId>, planned: usize) -> bool {
        self.workload == workload
            && Some(self.weight) == key
            && self.timing.planned_cpu_rows == planned
    }

    pub fn suggestion(
        &self,
        workload: MatmulWorkload,
        key: Option<WeightId>,
        planned: usize,
    ) -> Option<usize> {
        self.reference?;
        self.pending
            .filter(|_| self.matches(workload, key, planned))
    }

    /// Move one measured block at a time towards the earlier finisher.
    /// Keep dispatch fixed and scale the two branches by their work.
    fn neighbor(&self, model: &CostModel) -> Option<usize> {
        let ((m, k, n), _, _) = self.workload;
        let t = self.timing;
        let r = t.cpu_rows;
        let host = t.cpu_done.checked_sub(t.dispatch)?.as_secs_f64();
        let gpu = t.device_done.as_secs_f64();
        if host == 0. || gpu == 0. || r < PackedMatrix::MIN_ROWS || r >= m {
            return None;
        }
        let blocks = &model.worker_blocks;
        let current = *blocks.get(&(k, n, r))?;
        if current == 0 {
            return None;
        }
        let neighbor = if !t.waiting_for_device().is_zero() {
            blocks.range((k, n, r + 1)..(k, n, m)).next()
        } else if !t.waiting_for_cpu().is_zero() {
            blocks
                .range((k, n, PackedMatrix::MIN_ROWS)..(k, n, r))
                .next_back()
        } else {
            None
        };
        let Some((&(_, _, rows), &cost)) = neighbor else {
            return Some(r);
        };
        if cost == 0 {
            return None;
        }
        let cpu_next = t.dispatch.as_secs_f64() + host * cost as f64 / current as f64;
        let device_next = gpu * (m - rows) as f64 / (m - r) as f64;
        if cpu_next.max(device_next) < gpu.max(t.cpu_done.as_secs_f64()) {
            Some(rows)
        } else {
            Some(r)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(cpu: u64, device: u64, dispatch: u64) -> Observation {
        Observation {
            workload: ((512, 32, 32), 1024, true),
            weight: (1, [1; 16]),
            pending: None,
            reference: None,
            timing: MatmulTiming {
                dispatch: Duration::from_nanos(dispatch),
                cpu_done: Duration::from_nanos(cpu),
                device_done: Duration::from_nanos(device),
                planned_cpu_rows: 64,
                cpu_rows: 64,
            },
        }
    }

    #[test]
    fn use_the_earlier_branch_without_moving_the_bottleneck() {
        let mut model = CostModel::default();
        for rows in [32, 64, 128, 256] {
            model.matmul_worker((rows, 32, 32), rows as u64);
        }
        let slow = sample(200, 100, 0);
        assert_eq!(slow.timing.waiting_for_cpu(), Duration::from_nanos(100));
        assert_eq!(slow.timing.waiting_for_device(), Duration::ZERO);
        assert_eq!(slow.neighbor(&model), Some(32));
        assert_eq!(sample(100, 400, 0).neighbor(&model), Some(128));
        assert_eq!(sample(100, 150, 0).neighbor(&model), Some(64));
        // Only computation scales with row count.
        assert_eq!(sample(100, 150, 80).neighbor(&model), Some(128));
        assert_eq!(sample(100, 100, 0).neighbor(&model), Some(64));
        assert_eq!(sample(100, 200, 101).neighbor(&model), None);
        assert_eq!(slow.neighbor(&CostModel::default()), None);
    }

    #[test]
    fn stay_inside_calibrated_packed_blocks() {
        let mut model = CostModel::default();
        for rows in [8, 64, 512] {
            model.matmul_worker((rows, 32, 32), rows as u64);
        }
        assert_eq!(sample(200, 100, 0).neighbor(&model), Some(64));
        assert_eq!(sample(100, 200, 0).neighbor(&model), Some(64));
    }

    #[test]
    fn confirm_then_roll_back_and_invalidate() {
        let mut model = CostModel::default();
        for rows in [64, 128] {
            model.matmul_worker((rows, 32, 32), rows as u64);
        }
        let s = sample(50, 200, 0);
        let record = |prev, t| Observation::record(prev, s.workload, s.weight, t, &model);
        let pick = |obs: Observation| obs.suggestion(s.workload, Some(s.weight), 64);
        let first = record(None, s.timing);
        assert_eq!(pick(first), None);
        let second = record(Some(first), s.timing);
        assert_eq!(pick(second), Some(128));
        assert_eq!(second.suggestion(s.workload, None, 64), None);
        assert_eq!(second.suggestion(s.workload, Some(s.weight), 32), None);
        assert_eq!(
            second.suggestion((s.workload.0, 512, true), Some(s.weight), 64),
            None
        );
        let mut trial = sample(100, 150, 0).timing;
        trial.cpu_rows = 128;
        let accepted = record(Some(second), trial);
        assert_eq!(pick(accepted), Some(128));
        trial.cpu_done = Duration::from_nanos(201);
        assert_eq!(pick(record(Some(accepted), trial)), None);
        let interrupted = record(Some(first), sample(100, 110, 0).timing);
        assert_eq!(pick(record(Some(interrupted), s.timing)), None);
    }
}
