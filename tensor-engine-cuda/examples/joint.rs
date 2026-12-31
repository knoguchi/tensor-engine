//! Compare prepared regions and joint placement. Pass --resident=prices.csv
//! to reuse saved prices for keyed weight experiments.
#[cfg(target_os = "linux")]
#[path = "joint/resident.rs"]
mod resident;
#[cfg(not(target_os = "linux"))]
fn main() {}
#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{collections::BTreeMap, sync::Arc, time::Instant};
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_cuda::{Cones, Device as Cuda, Expressions};
    use tensor_engine_ir::Graph;
    use tensor_engine_runtime::{
        CostModel, Device, DeviceSession, JointCosts, JointSearch, execute,
    };
    fn median(mut v: Vec<u64>) -> u64 {
        v.sort_unstable();
        v[v.len() / 2]
    }
    let mut gpu = Cuda::new()?;
    let prices = std::env::args()
        .find_map(|arg| arg.strip_prefix("--resident=").map(std::fs::read_to_string))
        .transpose()?;
    if prices.is_some() {
        println!("{}", resident::HEADER);
    } else {
        eprintln!("graph,rows,k,n,budget,kind,index,ns");
        println!(
            "graph,rows,k,n,budget,mode,plan_ns,execute_ns,upload,download,evictions,peak,cpu,gpu,fused,estimated_ns,simulations,complete,max_abs"
        );
    }
    for (kind, body) in [
        ("fork", "a b"),
        ("join", "(add (softmax a) (softmax b))"),
        ("export", "a (add (softmax a) (softmax b)) z"),
    ] {
        let graph: Graph = format!(
            "(graph (per_row x Float32) (shared shift Float32)
              (shared w Float32) (shared bias Float32) (shared v Float32) (shared offset Float32)
              (let* ((z (add x shift))
                     (p (add (matmul z w) bias))
                     (a (mul p p))
                     (q (add (matmul z v) offset))
                     (b (mul q q))) (output {body})))"
        )
        .parse()?;
        let cones = Cones::new(&graph);
        for (k, n) in [(64, 64), (128, 512), (512, 128)] {
            let types = [vec![k], vec![k], vec![k, n], vec![n], vec![k, n], vec![n]]
                .map(|s| TensorDescriptor::new(DType::Float32, s));
            let g = graph.resolve(&types)?;
            for rows in [8, 64, 512] {
                let data = [rows * k, k, k * n, n, k * n, n].map(|len| {
                    (0..len)
                        .map(|i| ((i * 31 % 251) as f32 - 125.) / 1024.)
                        .collect::<Vec<_>>()
                });
                let inputs = std::array::from_fn::<_, 6, _>(|i| TensorBatch {
                    descriptor: types[i].clone(),
                    rows,
                    is_constant: i != 0,
                    data: BufferView::from_slice(&data[i]),
                });
                let mut reference = g
                    .output_descriptors()
                    .iter()
                    .map(|d| vec![0f32; d.byte_size(rows).unwrap() / 4])
                    .collect::<Vec<_>>();
                fn outputs<'a>(
                    g: &tensor_engine_ir::ResolvedGraph<'_>,
                    rows: usize,
                    v: &'a mut [Vec<f32>],
                ) -> Vec<TensorBatchOutput<'a>> {
                    v.iter_mut()
                        .zip(g.output_descriptors())
                        .map(|(x, d)| TensorBatchOutput {
                            descriptor: d.clone(),
                            rows,
                            data: MutableBufferView::from_slice(x),
                        })
                        .collect::<Vec<_>>()
                }
                execute(&g, &inputs, &mut outputs(&g, rows, &mut reference))?;
                if let Some(prices) = &prices {
                    let mut s = DeviceSession::new(&mut gpu);
                    s.set_fusion(Expressions::new(&cones));
                    resident::run(prices, kind, [rows, k, n], &mut s, &g, &inputs, &reference)?;
                    continue;
                }
                let mut result = reference.clone();
                let mut out = outputs(&g, rows, &mut result);
                let large = 128 << 20;
                let mut transfers = CostModel::default();
                let sizes = graph
                    .nodes()
                    .map(|(id, _)| {
                        g.descriptor(id)
                            .unwrap()
                            .byte_size(
                                if graph.cardinality(id) == tensor_engine_ir::Cardinality::Shared {
                                    1
                                } else {
                                    rows
                                },
                            )
                            .unwrap()
                    })
                    .collect::<std::collections::BTreeSet<_>>();
                for len in sizes {
                    let buf = vec![0u8; len];
                    let mut dst = buf.clone();
                    let (mut up, mut down) = (Vec::new(), Vec::new());
                    for _ in 0..15 {
                        let start = Instant::now();
                        let b = Device::upload(&mut gpu, BufferView::from_slice(&buf))?;
                        up.push(start.elapsed().as_nanos() as u64);
                        let start = Instant::now();
                        gpu.download(&b, &mut dst)?;
                        down.push(start.elapsed().as_nanos() as u64);
                    }
                    let (up, down) = (median(up), median(down));
                    transfers.upload(len, up);
                    transfers.download(len, down);
                    eprintln!("{kind},{rows},{k},{n},0,upload,{len},{up}");
                    eprintln!("{kind},{rows},{k},{n},0,download,{len},{down}");
                }
                let transfers = Arc::new(transfers);
                let roots = {
                    let mut s = DeviceSession::new(&mut gpu);
                    s.set_fusion(Expressions::new(&cones));
                    s.fusion_candidates(&g, &inputs, rows, large)?
                };
                assert_eq!(roots.len(), 2, "{kind} {rows} {roots:?}");
                let fixed = |flags: &[bool]| {
                    let mut m = CostModel::default();
                    for (root, &flag) in roots.iter().zip(flags) {
                        m.region_trials(&g, rows, root.root, flag, &[]).unwrap();
                    }
                    Arc::new(m)
                };
                let mut times = BTreeMap::new();
                for path in 0..3 {
                    let mut s = DeviceSession::new(&mut gpu);
                    if path == 2 {
                        s.set_fusion(Expressions::new(&cones));
                        s.set_cost_model(Some(fixed(&[true, true])));
                    }
                    s.set_profiling(true);
                    for _ in 0..15 {
                        s.execute(
                            &g,
                            &inputs,
                            &[],
                            &mut out,
                            if path == 0 { 0 } else { large },
                        )?;
                        for p in s.profile() {
                            if path == 2 && p.fused.is_none() {
                                continue;
                            }
                            assert_eq!(p.on_device, path != 0);
                            times
                                .entry((p.id.index(), path))
                                .or_insert_with(Vec::new)
                                .push(p.compute_elapsed.unwrap().as_nanos() as u64);
                        }
                    }
                }
                let mut costs = JointCosts::new(&g, rows);
                for (id, _) in graph.nodes() {
                    if let Some(cpu) = times.remove(&(id.index(), 0)) {
                        let fused = roots
                            .iter()
                            .find(|r| r.root == id)
                            .map(|r| (r.name, median(times.remove(&(id.index(), 2)).unwrap())));
                        let cpu = median(cpu);
                        let device = times.remove(&(id.index(), 1)).map(median).unwrap();
                        costs.record(id, cpu, Some(device), fused);
                        let i = id.index();
                        eprintln!("{kind},{rows},{k},{n},0,cpu,{i},{cpu}");
                        eprintln!("{kind},{rows},{k},{n},0,gpu,{i},{device}");
                        if let Some((_, ns)) = fused {
                            eprintln!("{kind},{rows},{k},{n},0,fused,{i},{ns}");
                        }
                    }
                }
                drop(out);
                let panel = (rows * k + k * n + n + rows * n) * 4;
                for budget in [panel / 2, panel, large] {
                    let mut flags = roots.iter().map(|r| r.default_fused).collect::<Vec<_>>();
                    let mut s = DeviceSession::new(&mut gpu);
                    s.set_fusion(Expressions::new(&cones));
                    // Previous greedy calibration holds earlier choices fixed.
                    for i in 0..roots.len() {
                        let mut pairs = Vec::new();
                        let original = flags[i];
                        for trial in 0..12 {
                            let mut pair = [0; 2];
                            for idx in [trial % 2, 1 - trial % 2] {
                                flags[i] = idx == 1;
                                s.set_cost_model(Some(fixed(&flags)));
                                let mut p = s.prepare_regions(&g, &inputs, rows, budget)?.unwrap();
                                let mut out = outputs(&g, rows, &mut result);
                                let start = Instant::now();
                                p.execute(&inputs, &[], &mut out)?;
                                pair[idx] = start.elapsed().as_nanos() as u64;
                            }
                            pairs.push((pair[0], pair[1]));
                        }
                        flags[i] = CostModel::default()
                            .region_trials(&g, rows, roots[i].root, original, &pairs)
                            .unwrap();
                    }
                    for (root, &flag) in roots.iter().zip(&flags) {
                        eprintln!(
                            "{kind},{rows},{k},{n},{budget},region_{flag},{},",
                            root.root.index()
                        );
                    }
                    let previous = fixed(&flags);
                    let mut optimum = None;
                    for (mode, search) in [
                        ("oracle", Some(JointSearch::Exhaustive)),
                        ("joint", Some(JointSearch::Bounded)),
                        ("regions", None),
                    ] {
                        s.set_cost_model(Some(if search.is_some() {
                            transfers.clone()
                        } else {
                            previous.clone()
                        }));
                        let mut planning = Vec::new();
                        let mut elapsed = Vec::new();
                        let mut error = 0f32;
                        let mut resources = Default::default();
                        let mut stats = None;
                        for trial in 0..7 {
                            let start = Instant::now();
                            let mut prepared = match search {
                                Some(m) => s.prepare_joint(&g, &inputs, rows, budget, &costs, m)?,
                                None => s.prepare_regions(&g, &inputs, rows, budget)?,
                            }
                            .expect("complete prices");
                            planning.push(start.elapsed().as_nanos() as u64);
                            stats = prepared.joint_stats();
                            if trial != 6 {
                                continue;
                            }
                            for v in &mut result {
                                v.fill(f32::NAN)
                            }
                            let mut out = outputs(&g, rows, &mut result);
                            for j in 0..24 {
                                let start = Instant::now();
                                prepared.execute(&inputs, &[], &mut out)?;
                                if j >= 3 {
                                    elapsed.push(start.elapsed().as_nanos() as u64)
                                }
                            }
                            resources = prepared.resources();
                            assert!(resources.peak_bytes <= budget);
                            for (&a, &b) in result.iter().flatten().zip(reference.iter().flatten())
                            {
                                assert!(
                                    a.is_finite() && (a - b).abs() < 1e-4 * (1. + b.abs()),
                                    "{a} {b}"
                                );
                                error = error.max((a - b).abs());
                            }
                        }
                        let r = resources;
                        let fields = if let Some(t) = stats {
                            if let Some(best) = optimum {
                                assert!(t.estimated_ns >= best);
                                if t.complete {
                                    assert_eq!(t.estimated_ns, best)
                                }
                            } else {
                                optimum = Some(t.estimated_ns)
                            }
                            format!(
                                "{},{},{},{},{},{}",
                                t.cpu, t.gpu, t.fused, t.estimated_ns, t.simulations, t.complete
                            )
                        } else {
                            ",,,,,".into()
                        };
                        println!(
                            "{kind},{rows},{k},{n},{budget},{mode},{},{},{},{},{},{},{fields},{error:e}",
                            median(planning),
                            median(elapsed),
                            r.uploaded_bytes,
                            r.downloaded_bytes,
                            r.evictions,
                            r.peak_bytes
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
