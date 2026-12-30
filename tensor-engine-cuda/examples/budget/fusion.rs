//! Compare the same graph with and without CUDA Expressions. --fusion-trace
//! emits exactly one cold call per case for independent Nsight kernel counts.
use std::time::Instant;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_cuda::{Cones, Device, EpilogueMode, Expressions};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{DeviceCache, DeviceSession, execute};

pub fn run(sweep: Sweep) -> Result<(), TensorError> {
    let mut device = Device::new()?;
    if matches!(sweep, Sweep::Trace | Sweep::Time) {
        println!("graph,shape,rows,fused,trial,elapsed_ns,peak_bytes,output_bytes,max_error");
    }
    for shape in [vec![3, 17], vec![1024], vec![8, 128]] {
        let width = *shape.last().unwrap();
        let name = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("x");
        for (kind, body) in [
            ("map", "(reciprocal (sqrt (mul z z)))".to_owned()),
            ("sum", format!("(reduce_sum (mul z z) {})", shape.len() - 1)),
        ] {
            let graph:Graph=format!("(graph (per_row x Float32) (shared b Float32) (let* ((z (add x b))) (output {body})))").parse()?;
            let cones = Cones::new(&graph);
            let types = [
                TensorDescriptor::new(DType::Float32, shape.clone()),
                TensorDescriptor::new(DType::Float32, [width]),
            ];
            let resolved = graph.resolve(&types)?;

            for rows in [1, 8, 64, 512, 4096] {
                let x = (0..rows * shape.iter().product::<usize>())
                    .map(|i| 0.5 + (i % 251) as f32 / 256.)
                    .collect::<Vec<_>>();
                let bias = (0..width)
                    .map(|i| (i % 23) as f32 / 64.)
                    .collect::<Vec<_>>();
                let inputs = [
                    TensorBatch {
                        descriptor: types[0].clone(),
                        rows,
                        is_constant: false,
                        data: BufferView::from_slice(&x),
                    },
                    TensorBatch {
                        descriptor: types[1].clone(),
                        rows,
                        is_constant: true,
                        data: BufferView::from_slice(&bias),
                    },
                ];
                measure(
                    &mut device,
                    sweep,
                    kind,
                    &name,
                    &resolved,
                    &cones,
                    &inputs,
                    [None, Some(EpilogueMode::Separate)],
                )?;
            }
        }
    }
    Ok(())
}

pub fn epilogue(sweep: Sweep) -> Result<(), TensorError> {
    let mut device = Device::new()?;
    if matches!(sweep, Sweep::Trace | Sweep::Time) {
        println!("graph,shape,rows,fused,trial,elapsed_ns,peak_bytes,output_bytes,max_error");
    }
    for (k, n) in [(64, 64), (128, 512), (512, 128), (512, 512), (127, 255)] {
        let name = format!("{k}x{n}");
        let types = [
            TensorDescriptor::new(DType::Float32, [k]),
            TensorDescriptor::new(DType::Float32, [k, n]),
            TensorDescriptor::new(DType::Float32, [n]),
        ];
        let mut seed = 13u32;
        let mut data = |len: usize| {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 16) as f32 - 32768.) / 262144.
                })
                .collect::<Vec<_>>()
        };
        let w = data(k * n);
        let b = data(n);
        for (kind, body) in [("sigmoid", "s"), ("silu", "(mul z s)")] {
            let graph: Graph = format!(
                "(graph (per_row x Float32) (shared w Float32) (shared b Float32)
                 (let* ((z (add (matmul x w) b)) (s (reciprocal (add (exp (mul z -1.0)) 1.0))))
                 (output {body})))"
            )
            .parse()?;
            let cones = Cones::new(&graph);
            let resolved = graph.resolve(&types)?;
            for rows in [1, 8, 64, 512, 4096] {
                let x = data(rows * k);
                let inputs = std::array::from_fn::<_, 3, _>(|i| TensorBatch {
                    descriptor: types[i].clone(),
                    rows,
                    is_constant: i != 0,
                    data: BufferView::from_slice([&x, &w, &b][i].as_slice()),
                });
                measure(
                    &mut device,
                    sweep,
                    kind,
                    &name,
                    &resolved,
                    &cones,
                    &inputs,
                    [
                        Some(EpilogueMode::Separate),
                        Some(EpilogueMode::Fused),
                        Some(EpilogueMode::Auto),
                    ],
                )?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn measure<const N: usize>(
    device: &mut Device,
    sweep: Sweep,
    kind: &str,
    name: &str,
    resolved: &tensor_engine_ir::ResolvedGraph<'_>,
    cones: &Cones,
    inputs: &[TensorBatch<'_>],
    modes: [Option<EpilogueMode>; N],
) -> Result<(), TensorError> {
    let output = resolved.output_descriptors()[0].clone();
    let rows = inputs[0].rows;
    let keys = inputs
        .iter()
        .enumerate()
        .map(|(i, v)| v.is_constant.then_some([i as u8; 16]))
        .collect::<Vec<_>>();
    let bytes = output.byte_size(rows)?;
    let mut reference = vec![0f32; bytes / 4];
    let mut actual = reference.clone();
    execute(
        resolved,
        inputs,
        &mut [TensorBatchOutput {
            descriptor: output.clone(),
            rows,
            data: MutableBufferView::from_slice(&mut reference),
        }],
    )?;
    let trace = matches!(sweep, Sweep::Trace | Sweep::CostTrace);
    let offset = inputs[1].data.as_slice::<f32>()?.as_ptr().addr() % 64;
    let label = format!("{kind},{name},{rows}");
    let mut out = [TensorBatchOutput {
        descriptor: output.clone(),
        rows,
        data: MutableBufferView::from_slice(&mut actual),
    }];
    if matches!(sweep, Sweep::Calibrate) {
        return calibrate(
            device, resolved, inputs, cones, &modes, &mut out, &label, bytes,
        );
    }
    if matches!(sweep, Sweep::Cost | Sweep::CostTrace) {
        let model = read_model(&label, resolved, inputs, bytes);
        let mut session = DeviceSession::new(device);
        session.set_fusion(Expressions::new(cones));
        session.execute(resolved, inputs, &keys, &mut out, 128 << 20)?;
        if trace {
            println!("{label},0,{bytes}");
        }
        session.set_cost_model(Some(Arc::new(model)));
        for trial in 0u32..if trace { 1 } else { 24 } {
            actual.fill(f32::NAN);
            let mut out = [TensorBatchOutput {
                descriptor: output.clone(),
                rows,
                data: MutableBufferView::from_slice(&mut actual),
            }];
            let start = Instant::now();
            session.execute(resolved, inputs, &keys, &mut out, 128 << 20)?;
            let elapsed = start.elapsed().as_nanos();
            let choice = session.fusion_choice().expect("complete calibration");
            let peak = session.resources().peak_bytes;
            let mut error = 0f32;
            for (&a, &b) in actual.iter().zip(&reference) {
                let delta = (a - b).abs();
                assert!(
                    delta <= 1e-5 * b.abs().max(1.),
                    "{label} {choice:?}: {a} vs {b}"
                );
                error = error.max(delta);
            }
            if trace {
                if choice != FusionChoice::Cpu {
                    println!("{label},1,{bytes}");
                }
            } else if trial >= 3 {
                println!(
                    "{label},{choice:?},{},{elapsed},{peak},{bytes},{error},{offset}",
                    trial - 2
                );
            }
        }
        return Ok(());
    }
    let mut caches = std::array::from_fn::<_, N, _>(|_| DeviceCache::default());
    let mut order = std::array::from_fn::<_, N, _>(|i| i);
    for trial in 0u32..if trace { 1 } else { 24 } {
        order.rotate_left(1);
        for fused in order {
            actual.fill(f32::NAN);
            let mut out = [TensorBatchOutput {
                descriptor: output.clone(),
                rows,
                data: MutableBufferView::from_slice(&mut actual),
            }];
            let mut session =
                DeviceSession::with_cache(&mut *device, std::mem::take(&mut caches[fused]));
            if let Some(mode) = modes[fused] {
                session.set_fusion(Expressions::new(cones).with_epilogues(mode));
            }
            let start = Instant::now();
            session.execute(resolved, inputs, &keys, &mut out, 128 << 20)?;
            let elapsed = start.elapsed().as_nanos();
            let peak = session.resources().peak_bytes;
            caches[fused] = session.into_cache();
            let mut error = 0f32;
            for (&a, &b) in actual.iter().zip(&reference) {
                let delta = (a - b).abs();
                assert!(
                    delta <= 1e-5 * b.abs().max(1.),
                    "{kind} {name} {rows} {fused}: {a} vs {b}"
                );
                error = error.max(delta);
            }
            if trace || trial >= 3 {
                println!(
                    "{kind},{name},{rows},{fused},{},{elapsed},{peak},{bytes},{error}",
                    trial.saturating_sub(2u32)
                );
            }
        }
    }
    Ok(())
}

use std::sync::Arc;
use tensor_engine_ir::ResolvedGraph;
use tensor_engine_runtime::{CostModel, Device as Backend, FusionChoice, FusionCosts};

#[derive(Clone, Copy)]
pub enum Sweep {
    Time,
    Trace,
    Calibrate,
    Cost,
    CostTrace,
}

pub fn priced(sweep: Sweep) -> Result<(), TensorError> {
    println!(
        "{}",
        match sweep {
            Sweep::Calibrate =>
                "graph,shape,rows,cpu_ns,separate_ns,fused_ns,separate_peak,fused_peak,download_ns,uploads_ns,incumbent_fused,pairs_ns,cpu_trials_ns,shared_mod64",
            Sweep::Cost =>
                "graph,shape,rows,choice,trial,elapsed_ns,peak_bytes,output_bytes,max_error,shared_mod64",
            Sweep::CostTrace => "graph,shape,rows,fused,output_bytes",
            _ => unreachable!(),
        }
    );
    run(sweep)?;
    epilogue(sweep)
}

fn median(mut f: impl FnMut() -> Result<(), TensorError>) -> Result<u64, TensorError> {
    f()?;
    f()?;
    let mut samples = [0; 11];
    for v in &mut samples {
        let start = Instant::now();
        f()?;
        *v = start.elapsed().as_nanos() as u64;
    }
    samples.sort_unstable();
    Ok(samples[5])
}

#[allow(clippy::too_many_arguments)]
fn calibrate(
    device: &mut Device,
    g: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    cones: &Cones,
    modes: &[Option<EpilogueMode>],
    out: &mut [TensorBatchOutput<'_>],
    label: &str,
    bytes: usize,
) -> Result<(), TensorError> {
    let cpu = median(|| execute(g, inputs, out))?;
    let mut resident = Vec::new();
    let mut uploads = Vec::new();
    for input in inputs {
        let mut buffer = None;
        uploads.push(
            median(|| {
                buffer = Some(Arc::new(Backend::upload(device, input.data)?));
                Ok(())
            })?
            .to_string(),
        );
        resident.push(buffer);
    }
    // Keep shared weights live through the epilogue, just as in the timed calls.
    let keys = inputs
        .iter()
        .enumerate()
        .map(|(i, x)| x.is_constant.then_some([i as u8; 16]))
        .collect::<Vec<_>>();
    let mut times = [0; 2];
    let mut peaks = [0; 2];
    let mut output = Vec::new();
    for i in 0..2 {
        times[i] = median(|| {
            output.clear();
            let mut session = DeviceSession::new(device);
            if let Some(mode) = modes[i] {
                session.set_fusion(Expressions::new(cones).with_epilogues(mode));
            }
            output = session.execute_batch_resident(
                g,
                inputs,
                &resident,
                &keys,
                inputs[0].rows,
                128 << 20,
            )?;
            peaks[i] = session.resources().peak_bytes;
            Ok(())
        })?;
    }
    let mut host = vec![0; bytes];
    let download = median(|| Backend::download(device, &output[0], &mut host))?;
    drop(output);
    drop(resident);
    // Alternate the order and retain separate caches. Pair full calls to
    // sample transfer noise without charging the timed policy for calibration.
    let mut caches = [DeviceCache::default(), DeviceCache::default()];
    let mut pairs = Vec::new();
    let mut cpu_trials = Vec::new();
    for trial in 0..24 {
        let mut pair = [0; 3];
        // Balance CPU first/last independently of the order of the GPU pair.
        let mut order = [trial % 2, 1 - trial % 2, 2];
        if trial % 4 >= 2 {
            order.rotate_right(1);
        }
        for i in order {
            if i == 2 {
                out[0].data.zeroed_bytes()?;
                let start = Instant::now();
                execute(g, inputs, out)?;
                pair[i] = start.elapsed().as_nanos();
                continue;
            }
            let mut session = DeviceSession::with_cache(device, std::mem::take(&mut caches[i]));
            if let Some(mode) = modes[i] {
                session.set_fusion(Expressions::new(cones).with_epilogues(mode));
            }
            // Touch the destination before the clock, as in the correctness sweep.
            out[0].data.zeroed_bytes()?;
            let start = Instant::now();
            session.execute(g, inputs, &keys, out, 128 << 20)?;
            pair[i] = start.elapsed().as_nanos();
            caches[i] = session.into_cache();
        }
        if trial >= 4 {
            cpu_trials.push(pair[2].to_string());
            pairs.push(format!("{}:{}", pair[0], pair[1]));
        }
    }
    let incumbent = modes[0].is_none()
        || EpilogueMode::auto_fuses(inputs[0].rows, inputs[0].descriptor.shape[0]);
    println!(
        "{label},{cpu},{},{},{},{},{download},{},{incumbent},{},{},{}",
        times[0],
        times[1],
        peaks[0],
        peaks[1],
        uploads.join(":"),
        pairs.join("|"),
        cpu_trials.join("|"),
        inputs[1].data.as_slice::<f32>()?.as_ptr().addr() % 64
    );
    Ok(())
}

fn read_model(
    label: &str,
    g: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    bytes: usize,
) -> CostModel {
    let file =
        std::fs::read_to_string(std::env::args().nth(2).expect("calibration CSV path")).unwrap();
    let prefix = format!("{label},");
    let data = file
        .lines()
        .find_map(|s| s.strip_prefix(&prefix))
        .expect("missing calibration");
    let mut fields = data.split(',');
    let mut next = || fields.next().unwrap().parse::<u64>().unwrap();
    let mut model = CostModel::default();
    let costs = FusionCosts {
        cpu_ns: next(),
        separate_ns: next(),
        fused_ns: next(),
        separate_peak: next() as usize,
        fused_peak: next() as usize,
    };
    model.download(bytes, next());
    // Repeated byte sizes use the measurement of the varying input.
    let uploads = fields.next().unwrap().split(':').collect::<Vec<_>>();
    assert_eq!(uploads.len(), inputs.len());
    for (input, value) in inputs.iter().zip(uploads).rev() {
        model.upload(input.data.byte_len(), value.parse().unwrap());
    }
    if let Some(default) = fields.next() {
        let pairs = fields
            .next()
            .unwrap()
            .split('|')
            .map(|v| {
                let (s, f) = v.split_once(':').unwrap();
                (s.parse().unwrap(), f.parse().unwrap())
            })
            .collect::<Vec<_>>();
        let incumbent = default.parse().unwrap();
        if let Some(cpu) = fields.next() {
            let trials = cpu
                .split('|')
                .zip(&pairs)
                .map(|(ns, &(s, f))| [ns.parse().unwrap(), s, f])
                .collect::<Vec<_>>();
            assert_eq!(trials.len(), pairs.len());
            model.placement_trials(g, inputs[0].rows, costs, incumbent, &trials);
        } else {
            model.fusion_trials(g, inputs[0].rows, costs, incumbent, &pairs);
        }
    } else {
        model.fusion(g, inputs[0].rows, costs);
    }
    model
}
