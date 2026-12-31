//! Replay the original joint benchmark prices. Prime outside the timer
//! so both keyed policies see identical weights, including partial hits.
use std::{collections::BTreeMap, sync::Arc, time::Instant};
use tensor_engine_core::{MutableBufferView, TensorBatch, TensorBatchOutput};
use tensor_engine_cuda::Device;
use tensor_engine_ir::ResolvedGraph;
use tensor_engine_runtime::{CostModel, DeviceSession, JointCosts, JointSearch};

pub const HEADER: &str = "graph,rows,k,n,budget,state,mode,trial,plan_ns,execute_ns,matched,upload,download,evictions,reload,peak,cpu,gpu,fused,estimated_ns,simulations,complete,max_abs";

pub fn run(
    prices: &str,
    kind: &str,
    [rows, k, n]: [usize; 3],
    s: &mut DeviceSession<'_, Device>,
    g: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    reference: &[Vec<f32>],
) -> Result<(), Box<dyn std::error::Error>> {
    let large = 128 << 20;
    let roots = s.fusion_candidates(g, inputs, rows, large)?;
    let mut table = BTreeMap::new();
    let mut transfers = CostModel::default();
    let prefix = format!("{kind},{rows},{k},{n},");
    for line in prices.lines().filter_map(|l| l.strip_prefix(&prefix)) {
        let mut fields = line.split(',');
        let budget: usize = fields.next().unwrap().parse()?;
        let op = fields.next().unwrap();
        let i: usize = fields.next().unwrap().parse()?;
        let ns = fields.next().unwrap();
        let ns = if ns.is_empty() { 0 } else { ns.parse()? };
        match op {
            "upload" => transfers.upload(i, ns),
            "download" => transfers.download(i, ns),
            _ => {
                table.insert((budget, op, i), ns);
            }
        }
    }
    let mut costs = JointCosts::new(g, rows);
    for (id, _) in g.graph().nodes() {
        let i = id.index();
        if let Some(&cpu) = table.get(&(0, "cpu", i)) {
            let fused = roots
                .iter()
                .find(|r| r.root == id)
                .map(|r| (r.name, table[&(0, "fused", i)]));
            costs.record(id, cpu, Some(table[&(0, "gpu", i)]), fused);
        }
    }
    let transfers = Arc::new(transfers);
    let keys: Vec<_> = (0..inputs.len())
        .map(|i| (i != 0).then_some([i as u8; 16]))
        .collect();
    let mut result = reference.to_vec();
    let panel = (rows * k + k * n + n + rows * n) * 4;
    for budget in [panel, large] {
        let mut regions = CostModel::default();
        for root in &roots {
            let i = root.root.index();
            let fused = table.contains_key(&(budget, "region_true", i));
            assert!(fused || table.contains_key(&(budget, "region_false", i)));
            regions
                .region_trials(g, rows, root.root, fused, &[])
                .unwrap();
        }
        let regions = Arc::new(regions);
        if std::env::args().any(|arg| arg == "--reuse") {
            // Let the policy itself populate the cache. Include any
            // automatic replanning in each subsequent execute timer.
            for mode in ["regions", "joint", "keyed"] {
                s.clear();
                s.set_cost_model(Some(if mode == "regions" {
                    regions.clone()
                } else {
                    transfers.clone()
                }));
                let now = Instant::now();
                let mut p = match mode {
                    "regions" => s.prepare_regions(g, inputs, rows, budget)?,
                    "joint" => {
                        s.prepare_joint(g, inputs, rows, budget, &costs, JointSearch::Bounded)?
                    }
                    _ => s.prepare_joint_keyed(
                        g,
                        inputs,
                        &keys,
                        rows,
                        budget,
                        &costs,
                        JointSearch::Bounded,
                    )?,
                }
                .expect("recorded costs");
                let setup = now.elapsed().as_nanos();
                for trial in 0..12 {
                    for v in &mut result {
                        v.fill(f32::NAN);
                    }
                    let mut out = outputs(g, rows, &mut result);
                    let start = Instant::now();
                    p.execute(inputs, if mode == "joint" { &[] } else { &keys }, &mut out)?;
                    let ns = start.elapsed().as_nanos();
                    let r = p.resources();
                    assert!(r.peak_bytes <= budget);
                    let error = check(&result, reference);
                    let plan_ns = if trial == 0 { setup } else { 0 };
                    println!(
                        "{kind},{rows},{k},{n},{budget},reuse,{mode},{trial},{plan_ns},{ns},{},{},{},{},{},{},,,,,,,{error:e}",
                        r.matched_weight_bytes,
                        r.uploaded_bytes,
                        r.downloaded_bytes,
                        r.evictions,
                        r.reload_bytes,
                        r.peak_bytes
                    );
                }
            }
            continue;
        }
        let mut seed = keys.clone();
        let mut bytes = 0;
        for (x, key) in inputs.iter().zip(&mut seed).skip(1) {
            let len = x.descriptor.byte_size(1)?;
            if bytes + len <= budget {
                bytes += len;
            } else {
                *key = None;
            }
        }
        for state in ["cold", "resident", "evicted"] {
            let mut best = None;
            for trial in 0..10 {
                let modes = if trial % 2 == 0 {
                    ["oracle", "regions", "joint", "keyed"]
                } else {
                    ["oracle", "keyed", "joint", "regions"]
                };
                for mode in modes {
                    if (mode == "oracle" && trial > 0) || (mode == "joint" && state != "cold") {
                        continue;
                    }
                    let mut out = outputs(g, rows, &mut result);
                    s.clear();
                    if state != "cold" {
                        s.set_cost_model(None);
                        s.execute(g, inputs, &seed, &mut out, large)?;
                        assert_eq!(s.cached_bytes(), bytes);
                        if state == "evicted" {
                            // Force the runtime to discard retained buffers
                            // by contracting the session budget for one call.
                            s.execute(g, inputs, &keys, &mut out, 1)?;
                            assert_eq!(s.cached_bytes(), 0);
                        }
                    }
                    drop(out);
                    for v in &mut result {
                        v.fill(f32::NAN);
                    }
                    let mut out = outputs(g, rows, &mut result);
                    s.set_cost_model(Some(if mode == "regions" {
                        regions.clone()
                    } else {
                        transfers.clone()
                    }));
                    let now = Instant::now();
                    let mut p = match mode {
                        "regions" => s.prepare_regions(g, inputs, rows, budget)?,
                        "joint" => {
                            s.prepare_joint(g, inputs, rows, budget, &costs, JointSearch::Bounded)?
                        }
                        _ => s.prepare_joint_keyed(
                            g,
                            inputs,
                            &keys,
                            rows,
                            budget,
                            &costs,
                            if mode == "oracle" {
                                JointSearch::Exhaustive
                            } else {
                                JointSearch::Bounded
                            },
                        )?,
                    }
                    .expect("recorded costs");
                    let plan_ns = now.elapsed().as_nanos();
                    let now = Instant::now();
                    p.execute(inputs, if mode == "joint" { &[] } else { &keys }, &mut out)?;
                    let ns = now.elapsed().as_nanos();
                    let r = p.resources();
                    assert_eq!(
                        r.matched_weight_bytes,
                        if state == "resident" { bytes } else { 0 }
                    );
                    assert!(r.peak_bytes <= budget);
                    let fields = if let Some(t) = p.joint_stats() {
                        if mode == "oracle" {
                            best = Some(t.estimated_ns);
                        }
                        if mode == "keyed" {
                            assert!(t.estimated_ns >= best.unwrap());
                            if t.complete {
                                assert_eq!(Some(t.estimated_ns), best);
                            }
                        }
                        format!(
                            "{},{},{},{},{},{}",
                            t.cpu, t.gpu, t.fused, t.estimated_ns, t.simulations, t.complete
                        )
                    } else {
                        ",,,,,".into()
                    };
                    let error = check(&result, reference);
                    if trial > 0 || mode == "oracle" {
                        println!(
                            "{kind},{rows},{k},{n},{budget},{state},{mode},{trial},{plan_ns},{ns},{},{},{},{},{},{},{fields},{error:e}",
                            r.matched_weight_bytes,
                            r.uploaded_bytes,
                            r.downloaded_bytes,
                            r.evictions,
                            r.reload_bytes,
                            r.peak_bytes
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

fn outputs<'a>(
    g: &ResolvedGraph<'_>,
    rows: usize,
    result: &'a mut [Vec<f32>],
) -> Vec<TensorBatchOutput<'a>> {
    result
        .iter_mut()
        .zip(g.output_descriptors())
        .map(|(v, d)| TensorBatchOutput {
            descriptor: d.clone(),
            rows,
            data: MutableBufferView::from_slice(v),
        })
        .collect::<Vec<_>>()
}

fn check(result: &[Vec<f32>], reference: &[Vec<f32>]) -> f32 {
    let mut error = 0f32;
    for (&a, &b) in result.iter().flatten().zip(reference.iter().flatten()) {
        assert!(a.is_finite() && (a - b).abs() < 1e-4 * (1. + b.abs()));
        error = error.max((a - b).abs());
    }
    error
}
