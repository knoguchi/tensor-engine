//! Warm, host-to-host calls. Change only one projection per calibration pair.
use std::{sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_cuda::{Cones, Device, Expressions};
use tensor_engine_ir::{Graph, ResolvedGraph, ValueId};
use tensor_engine_runtime::{CostModel, DeviceCache, DeviceSession, execute};

const BUDGET: usize = 128 << 20;

fn probe_shape() -> Option<(bool, usize, usize, usize)> {
    match std::env::args().nth(3).as_deref() {
        Some("--probe-join") => Some((true, 64, 64, 8)),
        Some("--probe-join-64") => Some((true, 64, 64, 64)),
        Some("--probe-odd-join") => Some((true, 127, 255, 64)),
        Some("--probe-large-join") => Some((true, 128, 512, 512)),
        Some("--probe-fork-512") => Some((false, 128, 512, 512)),
        Some("--probe-wide-join") => Some((true, 512, 128, 64)),
        _ => None,
    }
}

pub fn run(trace: bool, prepared: bool) -> Result<(), TensorError> {
    let probe = prepared.then(probe_shape).flatten();
    let mut device = Device::new()?;
    let replay = (trace || prepared).then(|| {
        std::fs::read_to_string(std::env::args().nth(2).expect("timings or calibration CSV"))
            .unwrap()
    });
    if !trace && !prepared {
        eprintln!("graph,k,n,right_n,rows,root,trial,default,separate,fused");
    }
    let extra = if prepared {
        ",discovery_ns,prepare_ns"
    } else {
        ""
    };
    println!(
        "graph,k,n,right_n,rows,policy,trial,left,right,elapsed_ns,peak_bytes,max_error{extra}"
    );
    for join in [false, true] {
        for (k, n) in [(64, 64), (128, 512), (512, 128), (127, 255), (512, 512)] {
            let m = if join { n } else { 64 };
            let (kind, body) = if join {
                ("join", "(add (softmax a) (softmax b))")
            } else {
                ("fork", "a b")
            };
            let graph: Graph = format!(
                "(graph (per_row x Float32) (shared shift Float32)
              (shared w Float32) (shared bias Float32) (shared v Float32) (shared offset Float32)
              (let* ((z (add x shift))
                     (p (add (matmul z w) bias))
                     (a (reciprocal (add (exp (mul p -1.0)) 1.0)))
                     (q (add (matmul z v) offset))
                     (b (mul q q))) (output {body})))"
            )
            .parse()?;
            let types = [vec![k], vec![k], vec![k, n], vec![n], vec![k, m], vec![m]]
                .map(|s| TensorDescriptor::new(DType::Float32, s));
            let resolved = graph.resolve(&types)?;
            let cones = Cones::new(&graph);
            for rows in [1, 8, 64, 512, 4096] {
                if probe.is_some_and(|shape| shape != (join, k, n, rows)) {
                    continue;
                }
                let label = format!("{kind},{k},{n},{m},{rows}");
                let data = [rows * k, k, k * n, n, k * m, m].map(|size| {
                    (0..size)
                        .map(|i| ((i * 31 % 251) as f32 - 125.) / 1024.)
                        .collect::<Vec<_>>()
                });
                let inputs = std::array::from_fn::<_, 6, _>(|i| TensorBatch {
                    descriptor: types[i].clone(),
                    rows,
                    is_constant: i != 0,
                    data: BufferView::from_slice(&data[i]),
                });
                let mut session = DeviceSession::new(&mut device);
                session.set_fusion(Expressions::new(&cones));
                let start = Instant::now();
                let candidates = session.fusion_candidates(&resolved, &inputs, rows, BUDGET)?;
                let discovery_ns = start.elapsed().as_nanos();
                // Only the fixture schema knows there are two projections.
                let candidates: [_; 2] = candidates.try_into().expect("two projections");
                let roots = candidates.map(|c| c.root);
                let defaults = candidates.map(|c| c.default_fused);
                let case = Case {
                    graph: &resolved,
                    cones: &cones,
                    inputs: &inputs,
                    roots,
                    rows,
                    keys: std::array::from_fn(|i| (i > 0).then_some([i as u8; 16])),
                };
                if prepared {
                    case.prepared(
                        session,
                        &label,
                        defaults,
                        discovery_ns,
                        replay.as_deref().unwrap(),
                        trace,
                    )?;
                } else {
                    drop(session);
                    case.measure(&mut device, &label, defaults, replay.as_deref())?;
                }
            }
        }
    }
    Ok(())
}

struct Case<'a> {
    graph: &'a ResolvedGraph<'a>,
    cones: &'a Cones,
    inputs: &'a [TensorBatch<'a>],
    roots: [ValueId; 2],
    rows: usize,
    keys: [Option<[u8; 16]>; 6],
}

impl Case<'_> {
    fn outputs<'a>(&self, values: &'a mut [Vec<f32>]) -> Vec<TensorBatchOutput<'a>> {
        values
            .iter_mut()
            .zip(self.graph.output_descriptors())
            .map(|(v, d)| TensorBatchOutput {
                descriptor: d.clone(),
                rows: self.rows,
                data: MutableBufferView::from_slice(v),
            })
            .collect()
    }
    fn fixed(&self, choices: [bool; 2]) -> Arc<CostModel> {
        let mut model = CostModel::default();
        for (id, fused) in self.roots.into_iter().zip(choices) {
            assert_eq!(
                model.region_trials(self.graph, self.rows, id, fused, &[]),
                Some(fused)
            );
        }
        Arc::new(model)
    }
    fn call(
        &self,
        device: &mut Device,
        cache: &mut DeviceCache<tensor_engine_cuda::GraphBuffer>,
        model: Option<Arc<CostModel>>,
        actual: &mut [Vec<f32>],
        reference: &[Vec<f32>],
    ) -> Result<(u64, usize, f32), TensorError> {
        for v in &mut *actual {
            v.fill(f32::NAN);
        }
        let mut outputs = self.outputs(actual);
        let mut session = DeviceSession::with_cache(device, std::mem::take(cache));
        session.set_fusion(Expressions::new(self.cones));
        session.set_cost_model(model);
        let start = Instant::now();
        session.execute(self.graph, self.inputs, &self.keys, &mut outputs, BUDGET)?;
        let ns = start.elapsed().as_nanos() as u64;
        let peak = session.resources().peak_bytes;
        *cache = session.into_cache();
        let error = check(actual, reference);
        Ok((ns, peak, error))
    }
    fn prepared(
        &self,
        mut session: DeviceSession<'_, Device>,
        label: &str,
        mut choices: [bool; 2],
        discovery_ns: u128,
        prices: &str,
        trace: bool,
    ) -> Result<(), TensorError> {
        let mut model = CostModel::default();
        for (i, choice) in choices.iter_mut().enumerate() {
            let prefix = format!("{label},{i},");
            let pairs = prices
                .lines()
                .filter_map(|line| line.strip_prefix(&prefix))
                .map(|data| {
                    let mut fields = data.split(',');
                    let _trial = fields.next();
                    assert_eq!(fields.next().unwrap().parse::<bool>().unwrap(), *choice);
                    (
                        fields.next().unwrap().parse().unwrap(),
                        fields.next().unwrap().parse().unwrap(),
                    )
                })
                .collect::<Vec<_>>();
            assert_eq!(pairs.len(), 20);
            *choice = model
                .region_trials(self.graph, self.rows, self.roots[i], *choice, &pairs)
                .unwrap();
        }
        session.set_cost_model(Some(Arc::new(model)));
        let mut reference = self
            .graph
            .output_descriptors()
            .iter()
            .map(|d| vec![0f32; d.byte_size(self.rows).unwrap() / 4])
            .collect::<Vec<_>>();
        execute(self.graph, self.inputs, &mut self.outputs(&mut reference))?;
        let mut actual = reference.clone();
        let start = Instant::now();
        let mut plan = session
            .prepare_regions(self.graph, self.inputs, self.rows, BUDGET)?
            .unwrap();
        let prepare_ns = start.elapsed().as_nanos();
        let probe = probe_shape().is_some();
        for t in 0..if probe {
            1024
        } else if trace {
            2
        } else {
            25
        } {
            for v in &mut actual {
                v.fill(f32::NAN);
            }
            let mut outputs = self.outputs(&mut actual);
            let start = Instant::now();
            plan.execute(self.inputs, &self.keys, &mut outputs)?;
            let ns = start.elapsed().as_nanos();
            let peak = plan.resources().peak_bytes;
            let error = check(&actual, &reference);
            if probe || trace || t >= 4 {
                let trial = if probe || trace { t } else { t - 3 };
                let [left, right] = choices;
                println!(
                    "{label},1,{trial},{left},{right},{ns},{peak},{error},{discovery_ns},{prepare_ns}"
                );
            }
        }
        Ok(())
    }
    fn measure(
        &self,
        device: &mut Device,
        label: &str,
        defaults: [bool; 2],
        replay: Option<&str>,
    ) -> Result<(), TensorError> {
        let mut reference = self
            .graph
            .output_descriptors()
            .iter()
            .map(|d| vec![0f32; d.byte_size(self.rows).unwrap() / 4])
            .collect::<Vec<_>>();
        execute(self.graph, self.inputs, &mut self.outputs(&mut reference))?;
        let mut actual = reference.clone();
        let mut choices = defaults;
        let model = if let Some(text) = replay {
            let prefix = format!("{label},1,1,");
            let row = text
                .lines()
                .find_map(|l| l.strip_prefix(&prefix))
                .expect("missing replay case");
            let mut values = row.split(',');
            for choice in &mut choices {
                *choice = values.next().unwrap().parse().unwrap();
            }
            self.fixed(choices)
        } else {
            let mut model = CostModel::default();
            for region in 0..2 {
                let variants = [false, true].map(|fused| {
                    let mut v = choices;
                    v[region] = fused;
                    self.fixed(v)
                });
                let mut caches = [DeviceCache::default(), DeviceCache::default()];
                let mut trials = Vec::new();
                for t in 0..24 {
                    let mut pair = [0; 2];
                    for i in [t % 2, 1 - t % 2] {
                        pair[i] = self
                            .call(
                                device,
                                &mut caches[i],
                                Some(variants[i].clone()),
                                &mut actual,
                                &reference,
                            )?
                            .0;
                    }
                    if t >= 4 {
                        trials.push((pair[0], pair[1]));
                        eprintln!(
                            "{label},{region},{},{},{},{}",
                            t - 3,
                            choices[region],
                            pair[0],
                            pair[1]
                        );
                    }
                }
                choices[region] = model
                    .region_trials(
                        self.graph,
                        self.rows,
                        self.roots[region],
                        choices[region],
                        &trials,
                    )
                    .unwrap();
            }
            Arc::new(model)
        };
        let mut caches = [DeviceCache::default(), DeviceCache::default()];
        for t in 0usize..if replay.is_some() { 2 } else { 25 } {
            for i in [t % 2, 1 - t % 2] {
                let (ns, peak, error) = self.call(
                    device,
                    &mut caches[i],
                    (i == 1).then(|| model.clone()),
                    &mut actual,
                    &reference,
                )?;
                if replay.is_some() || t >= 4 {
                    let [left, right] = if i == 0 { defaults } else { choices };
                    let trial = if replay.is_some() { t } else { t - 3 };
                    println!("{label},{i},{trial},{left},{right},{ns},{peak},{error}");
                }
            }
        }
        Ok(())
    }
}

fn check(actual: &[Vec<f32>], reference: &[Vec<f32>]) -> f32 {
    let mut error = 0f32;
    for (&a, &b) in actual.iter().flatten().zip(reference.iter().flatten()) {
        let delta = (a - b).abs();
        assert!(delta <= 1e-5 * b.abs().max(1.), "{a} vs {b}");
        error = error.max(delta);
    }
    error
}
