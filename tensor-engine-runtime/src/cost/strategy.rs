//! Compare measured whole-graph policies at the same I/O and budget.
use super::CostModel;
use tensor_engine_core::TensorBatch;
use tensor_engine_ir::ResolvedGraph;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Partition {
    #[default]
    Whole,
    Tiles,
    Stream,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionPolicy {
    pub partition: Partition,
    pub fusion: bool,
    pub replay: bool,
}

impl Default for ExecutionPolicy {
    fn default() -> Self {
        Self {
            partition: Partition::Whole,
            fusion: true,
            replay: false,
        }
    }
}

/// Warm and setup costs include host calls and their transfers. Peak records
/// execution storage against the per-worker budget, excluding reserved roots.
#[derive(Clone, Copy, Debug)]
pub struct PolicySample {
    pub policy: ExecutionPolicy,
    pub warm_ns: u64,
    pub p95_ns: u64,
    pub setup_ns: u64,
    pub peak_bytes: usize,
}

pub(super) struct Profile {
    pub rows: usize,
    pub budget: usize,
    pub resident: String,
    pub samples: Vec<PolicySample>,
}

/// A printable key for a calibration artifact. Include the resolved input
/// descriptors rather than tying the measurement to an in-process graph ID.
pub fn execution_key(graph: &ResolvedGraph<'_>, inputs: &[TensorBatch<'_>]) -> String {
    let mut key = graph
        .graph()
        .to_string()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    for input in inputs {
        use std::fmt::Write;
        write!(
            key,
            " {:?}{}",
            input.descriptor,
            if input.is_constant {
                " shared"
            } else {
                " varying"
            }
        )
        .unwrap();
    }
    key
}

impl CostModel {
    /// Register an alternative measured under the same conditions as the
    /// incumbent. The residency string has one bit per input.
    pub fn strategy_sample(
        &mut self,
        key: String,
        rows: usize,
        budget: usize,
        resident: String,
        sample: PolicySample,
    ) {
        let profiles = self.strategies.entry(key).or_default();
        if let Some(profile) = profiles
            .iter_mut()
            .find(|p| p.rows == rows && p.budget == budget && p.resident == resident)
        {
            profile.samples.push(sample);
        } else {
            profiles.push(Profile {
                rows,
                budget,
                resident,
                samples: vec![sample],
            });
        }
    }

    pub fn has_strategies(&self) -> bool {
        !self.strategies.is_empty()
    }

    /// Require a matching incumbent. Price setup against observed reuse and
    /// preserve the incumbent when the candidate increases p95 or cannot fit.
    pub fn execution_policy(
        &self,
        key: &str,
        rows: usize,
        budget: usize,
        resident: &str,
        reuse: u64,
    ) -> Option<ExecutionPolicy> {
        let profile = self
            .strategies
            .get(key)?
            .iter()
            .find(|p| p.rows == rows && p.budget == budget && p.resident == resident)?;
        let incumbent = profile
            .samples
            .iter()
            .find(|s| s.policy == ExecutionPolicy::default())?;
        let cost = |s: &PolicySample| {
            u128::from(s.warm_ns) * u128::from(reuse.max(1)) + u128::from(s.setup_ns)
        };
        let alternative = profile
            .samples
            .iter()
            .filter(|s| {
                s.peak_bytes <= budget && s.p95_ns <= incumbent.p95_ns && cost(s) < cost(incumbent)
            })
            .min_by_key(|s| cost(s));
        alternative
            .or((incumbent.peak_bytes <= budget).then_some(incumbent))
            .map(|s| s.policy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choose_from_all_policy_combinations() {
        let mut costs = CostModel::default();
        let winning = ExecutionPolicy {
            partition: Partition::Tiles,
            fusion: false,
            replay: true,
        };
        for partition in [Partition::Whole, Partition::Tiles, Partition::Stream] {
            for fusion in [false, true] {
                for replay in [false, true] {
                    let policy = ExecutionPolicy {
                        partition,
                        fusion,
                        replay,
                    };
                    let (warm_ns, p95_ns, setup_ns, peak_bytes) = match policy {
                        p if p == winning => (30, 50, 10, 64),
                        p if p == ExecutionPolicy::default() => (100, 120, 0, 32),
                        p if p.partition == Partition::Stream => (1, 2, 0, 65),
                        _ => (20, 121, 0, 32),
                    };
                    costs.strategy_sample(
                        "graph".into(),
                        16,
                        64,
                        "00".into(),
                        PolicySample {
                            policy,
                            warm_ns,
                            p95_ns,
                            setup_ns,
                            peak_bytes,
                        },
                    );
                }
            }
        }
        assert_eq!(
            costs.execution_policy("graph", 16, 64, "00", 1),
            Some(winning)
        );
    }

    #[test]
    fn compare_equal_budgets_residency_and_setup() {
        let mut costs = CostModel::default();
        let baseline = PolicySample {
            policy: ExecutionPolicy::default(),
            warm_ns: 100,
            p95_ns: 110,
            setup_ns: 0,
            peak_bytes: 40,
        };
        let candidate = PolicySample {
            policy: ExecutionPolicy {
                replay: true,
                ..ExecutionPolicy::default()
            },
            warm_ns: 80,
            p95_ns: 90,
            setup_ns: 500,
            peak_bytes: 44,
        };
        for sample in [
            baseline,
            candidate,
            PolicySample {
                policy: ExecutionPolicy {
                    partition: Partition::Stream,
                    ..candidate.policy
                },
                warm_ns: 1,
                peak_bytes: 100,
                ..candidate
            },
        ] {
            costs.strategy_sample("graph".into(), 16, 64, "01".into(), sample);
        }
        assert_eq!(
            costs.execution_policy("graph", 16, 64, "01", 25),
            Some(baseline.policy)
        );
        assert_eq!(costs.execution_policy("graph", 16, 64, "00", 26), None);
        assert_eq!(costs.execution_policy("graph", 16, 32, "01", 26), None);
        assert_eq!(
            costs.execution_policy("graph", 16, 64, "01", 26),
            Some(candidate.policy)
        );
    }
}
