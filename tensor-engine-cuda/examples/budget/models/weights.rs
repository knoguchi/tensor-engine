//! Compare identical, serialized three-layer models under one shared budget.
use super::*;
use std::sync::Arc;
use tensor_engine_runtime::CostModel;

const ROWS: usize = 32;
const MIB: usize = 1 << 20;
const LOADS: [(&str, [usize; 12]); 4] = [
    ("cycle", [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]),
    ("hot", [2, 2, 0, 2, 1, 2, 2, 0, 2, 1, 2, 2]),
    ("burst", [0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2]),
    ("shift", [0, 0, 1, 2, 0, 0, 1, 1, 2, 0, 1, 1]),
];

fn result(data: &mut [f32]) -> TensorBatchOutput<'_> {
    TensorBatchOutput {
        descriptor: TensorDescriptor::new(DType::Float32, [data.len() / ROWS]),
        rows: ROWS,
        data: MutableBufferView::from_slice(data),
    }
}

pub enum Sweep {
    Pricing,
    Bytes,
    Frequency,
}

pub fn run(sweep: Sweep) -> Result<(), TensorError> {
    // Upload medians from benchmarks/performance/placement.py (#81).
    let mut costs = CostModel::default();
    for (mib, ns) in [(1, 84829), (2, 147285), (4, 268782), (8, 549084)] {
        costs.upload(mib * MIB, ns);
    }
    let costs = Arc::new(costs);
    let mut meter = Trace::new()?;
    let graph:Graph="(graph (per_row x Float32) (shared a Float32) (shared b Float32) (shared c Float32) (output (matmul (matmul (matmul x a) b) c)))".parse()?;
    println!(
        "width,trace,policy,capacity_mib,budget_bytes,trial,h2d_bytes,d2h_bytes,uploads,peak_bytes,matched_bytes,elapsed_ns,max_error"
    );
    let mut seed = 17u32;
    let mut values = |size| {
        (0..size)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 16) as f32 - 32768.) / 1048576.
            })
            .collect::<Vec<_>>()
    };
    for (width, mut sizes) in [
        (512, [9, 10, 12, 14, 16, 17]),
        (1024, [20, 24, 28, 32, 36, 40]),
    ] {
        let hidden = [512, 1024, 2048];
        let data = hidden.map(|h| {
            [
                values(ROWS * width),
                values(width * width),
                values(width * h),
                values(h * width),
            ]
        });
        let mut models = Vec::new();
        for (id, &h) in hidden.iter().enumerate() {
            let desc = [
                vec![width],
                vec![width, width],
                vec![width, h],
                vec![h, width],
            ]
            .map(|dims| TensorDescriptor::new(DType::Float32, dims));
            let resolved = graph.resolve(&desc)?;
            let inputs = desc
                .into_iter()
                .enumerate()
                .map(|(i, descriptor)| TensorBatch {
                    descriptor,
                    rows: ROWS,
                    is_constant: i != 0,
                    data: BufferView::from_slice(&data[id][i]),
                })
                .collect::<Vec<_>>();
            let mut reference = vec![0.; ROWS * width];
            execute(&resolved, &inputs, &mut [result(&mut reference)])?;
            models.push((
                resolved,
                inputs,
                reference,
                4 * (width * width + 2 * width * h),
            ));
        }
        let io = 4 * ROWS * (width + 2048);
        let mut actual = vec![0.; ROWS * width];
        let mut policies = match sweep {
            Sweep::Pricing => vec![
                (EvictionPolicy::Lru, "Lru"),
                (EvictionPolicy::WeightCost, "WeightCost"),
            ],
            Sweep::Bytes => vec![(EvictionPolicy::WeightCost, "WeightBytes")],
            Sweep::Frequency => vec![
                (EvictionPolicy::WeightFrequency, "WeightFrequency"),
                (EvictionPolicy::WeightCost, "WeightBytes"),
            ],
        };
        for trial in 0..=11 {
            sizes.rotate_left(1);
            policies.reverse();
            for capacity in sizes {
                let budget = capacity * MIB + io;
                for (name, trace) in LOADS {
                    let recorded = matches!(name, "cycle" | "hot");
                    if !recorded && !matches!(sweep, Sweep::Frequency) {
                        continue;
                    }
                    for &(policy, label) in &policies {
                        // #92 already measured the byte policy on the original traces.
                        if recorded
                            && matches!(sweep, Sweep::Frequency)
                            && policy == EvictionPolicy::WeightCost
                        {
                            continue;
                        }
                        meter.reset();
                        let mut pool = ModelCache::new(budget, policy);
                        if matches!(sweep, Sweep::Pricing) {
                            pool.set_reload_costs(Some(costs.clone()));
                        }
                        let (mut elapsed, mut peak, mut matched, mut error) = (0, 0, 0, 0f32);
                        for id in trace {
                            let (resolved, inputs, reference, weights) = &models[id];
                            let key = |i| Some([id as u8 * 4 + i; 16]);
                            let keys = [None, key(1), key(2), key(3)];
                            actual.fill(f32::NAN);
                            let mut out = [result(&mut actual)];
                            let start = Instant::now();
                            pool.with_session(
                                &mut meter,
                                id as u64,
                                weights + io,
                                |session, available| {
                                    session
                                        .execute(resolved, inputs, &keys, &mut out, available)?;
                                    let stats = session.resources();
                                    peak = peak.max(budget - available + stats.peak_bytes);
                                    matched += stats.matched_weight_bytes;
                                    assert_eq!(session.cached_bytes(), *weights);
                                    Ok(())
                                },
                            )?;
                            elapsed += start.elapsed().as_nanos();
                            assert!(peak <= budget);
                            for (&a, &b) in actual.iter().zip(reference) {
                                let delta = (a - b).abs();
                                assert!(delta <= 1e-5 * b.abs().max(1.), "{a} vs {b}");
                                error = error.max(delta);
                            }
                        }
                        assert_eq!(meter.downloads, 12);
                        assert_eq!(
                            meter.up + matched,
                            trace.iter().map(|&id| models[id].3).sum::<usize>() + meter.down
                        );
                        if trial > 0 {
                            println!(
                                "{width},{name},{label},{capacity},{budget},{trial},{},{},{},{peak},{matched},{elapsed},{error}",
                                meter.up, meter.down, meter.uploads
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
