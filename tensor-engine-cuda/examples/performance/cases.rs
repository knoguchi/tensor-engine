use std::{thread, time::Instant};
use tensor_engine_core::{
    BufferView, DType, Encoding, MutableBufferView, Q8Block, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_engine_cuda::Device as Cuda;
use tensor_engine_ir::{Graph, ResolvedGraph};
use tensor_engine_runtime::{execute, execute_on};

#[path = "../common/meter.rs"]
mod meter;
use meter::{Counts, Meter};

struct Work<'a> {
    inputs: Vec<TensorBatch<'a>>,
    graph: Option<ResolvedGraph<'a>>,
    k: usize,
    n: usize,
}

impl Work<'_> {
    fn part(&self, x: &[f32], y: &mut [f32], gpu: Option<&mut Meter>) -> Result<(), TensorError> {
        let rows = x.len() / self.k;
        let mut args = self.inputs.clone();
        for arg in &mut args {
            arg.rows = rows;
        }
        args.push(TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [self.k]),
            data: BufferView::from_slice(x),
            rows,
            is_constant: false,
        });
        let mut out = TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, [self.n]),
            data: MutableBufferView::from_slice(y),
            rows,
        };
        if let Some(graph) = &self.graph {
            return match gpu {
                None => execute(graph, &args, &mut [out]),
                Some(device) => {
                    execute_on(graph, &args, &mut [out], device, usize::MAX)?;
                    assert_eq!(
                        device.counts.kernels,
                        if args.len() == 4 { 4 } else { 3 },
                        "unexpected CPU fallback"
                    );
                    Ok(())
                }
            };
        }
        match gpu {
            None => tensor_engine_cpu::matmul(&args[1], &args[0], &mut out),
            Some(device) => {
                let w = if args[0].descriptor.encoding == Encoding::Q8_0 {
                    device.gpu.upload_q81(&args[0])?
                } else {
                    device.gpu.upload(&args[0])?
                };
                device.gpu.matmul(&args[1], &w, &mut out)?;
                device.counts.h2d = args[0].data.byte_len() + size_of_val(x);
                device.counts.d2h = size_of_val(y);
                Ok(())
            }
        }
    }

    fn split(
        &self,
        x: &[f32],
        y: &mut [f32],
        cpu: usize,
        gpu: Option<&mut Meter>,
    ) -> Result<(), TensorError> {
        if cpu == 0 {
            return self.part(x, y, Some(gpu.unwrap()));
        }
        if cpu * self.k == x.len() {
            return self.part(x, y, None);
        }
        let (xc, xg) = x.split_at(cpu * self.k);
        let (yc, yg) = y.split_at_mut(cpu * self.n);
        thread::scope(|scope| {
            let worker = scope.spawn(|| self.part(xc, yc, None));
            self.part(xg, yg, Some(gpu.unwrap()))?;
            worker.join().unwrap()
        })
    }
}

fn shared<'a>(dtype: DType, shape: &[usize], data: BufferView<'a>) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::new(dtype, shape),
        rows: 1,
        data,
        is_constant: true,
    }
}

#[derive(Clone, Default)]
struct Sample {
    ns: u128,
    up: usize,
    down: usize,
    error: f32,
}

pub fn run() -> Result<(), TensorError> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let kind = args[0].as_str();
    let [rows, k, width, tiles, warmup, repeats]: [usize; 6] =
        std::array::from_fn(|i| args[i + 1].parse().unwrap());
    assert!(rows.is_multiple_of(3) && rows > 0 && k > 0 && width > 0 && tiles > 0 && repeats > 0);
    let mut gpu = match args[7].as_str() {
        "cpu" => None,
        "all" => Some(Meter {
            gpu: Cuda::new()?,
            counts: Counts::default(),
        }),
        _ => panic!("expected cpu or all"),
    };
    let mut splits = vec![rows];
    if gpu.is_some() {
        splits.extend([0, rows / 3, rows / 3 * 2]);
    }
    let graph: Option<Graph> = match kind {
        "direct" | "int8" | "q8" | "stream" => None,
        "pipeline" | "int8-pipeline" => {
            let dtype = if kind == "pipeline" {
                "Float32"
            } else {
                "Int8"
            };
            Some(
                format!(
                    "(graph (shared w {dtype}) (shared b Float32) (per_row x Float32)
                (let* ((z (add (matmul x w) b))) (output (mul z z))))"
                )
                .parse()?,
            )
        }
        "regression" => Some(
            "(graph (shared w Float32) (shared b Float32) (shared v Float32) (per_row x Float32)
            (let* ((z (add (matmul x w) b))) (output (matmul (mul z z) v))))"
                .parse()?,
        ),
        _ => panic!("unknown workload"),
    };
    let n = if kind == "regression" { 8 } else { width };
    // Integer-valued inputs with an exact unit quantization scale for Int8.
    let x: Vec<_> = (0..rows * k)
        .map(|i| {
            if i % 32 == 0 {
                127.
            } else {
                (i % 19) as f32 - 9.
            }
        })
        .collect();
    let mut results = vec![vec![Sample::default(); repeats]; splits.len()];
    for tile in 0..tiles {
        let mut seed = tile as u32 + 1;
        let mut weight = |_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) % 7) as i8 - 3
        };
        let (wf, wi, wq);
        let mut inputs = if kind == "q8" {
            assert!(k.is_multiple_of(32));
            // Unit activation scales make the CPU and Q8_1 rounding rules
            // agree. Vary the signed weight scale along K and across columns.
            wq = (0..width * (k / 32))
                .map(|i| Q8Block {
                    scale: if i % 3 == 0 { 0x3800u16 } else { 0xbc00u16 }.to_le_bytes(),
                    values: std::array::from_fn(&mut weight),
                })
                .collect::<Vec<_>>();
            {
                let mut weights = shared(DType::Float32, &[k, width], BufferView::from_slice(&wq));
                weights.descriptor.encoding = Encoding::Q8_0;
                vec![weights]
            }
        } else if matches!(kind, "int8" | "int8-pipeline") {
            wi = (0..k * width).map(&mut weight).collect::<Vec<_>>();
            vec![shared(
                DType::Int8,
                &[k, width],
                BufferView::from_slice(&wi),
            )]
        } else {
            wf = (0..k * width).map(|i| weight(i) as f32).collect::<Vec<_>>();
            vec![shared(
                DType::Float32,
                &[k, width],
                BufferView::from_slice(&wf),
            )]
        };
        let (bias, head);
        if graph.is_some() {
            bias = vec![1f32; width];
            inputs.push(shared(
                DType::Float32,
                &[width],
                BufferView::from_slice(&bias),
            ));
            if kind == "regression" {
                head = (0..width * n)
                    .map(|i| (i % 5 + 1) as f32 / 8.)
                    .collect::<Vec<_>>();
                inputs.push(shared(
                    DType::Float32,
                    &[width, n],
                    BufferView::from_slice(&head),
                ));
            }
        }
        let mut types = inputs
            .iter()
            .map(|i| i.descriptor.clone())
            .collect::<Vec<_>>();
        types.push(TensorDescriptor::new(DType::Float32, [k]));
        let graph = graph.as_ref().map(|g| g.resolve(&types)).transpose()?;
        let work = Work {
            inputs,
            graph,
            k,
            n,
        };
        let mut reference = vec![0.; rows * n];
        work.part(&x, &mut reference, None)?;
        let mut output = vec![0.; rows * n];
        for round in 0..warmup + repeats {
            for j in 0..splits.len() {
                let index = (j + round + tile) % splits.len();
                let cpu = splits[index];
                output.fill(f32::NAN);
                if let Some(m) = &mut gpu {
                    m.counts = Counts::default();
                }
                let start = Instant::now();
                work.split(&x, &mut output, cpu, gpu.as_mut())?;
                let ns = start.elapsed().as_nanos();
                let mut error = 0f32;
                for (&a, &b) in reference.iter().zip(&output) {
                    let delta = (a - b).abs();
                    assert!(delta <= 1e-5 * a.abs().max(1.), "CPU {a}, actual {b}");
                    error = error.max(delta);
                }
                if round >= warmup {
                    let s = &mut results[index][round - warmup];
                    s.ns += ns;
                    s.error = s.error.max(error);
                    if let Some(m) = &gpu {
                        s.up += m.counts.h2d;
                        s.down += m.counts.d2h;
                    }
                }
            }
        }
    }
    println!("cpu_rows,gpu_rows,elapsed_ns,h2d_bytes,d2h_bytes,max_abs_error");
    for (cpu, samples) in splits.into_iter().zip(results) {
        for s in samples {
            println!(
                "{cpu},{},{},{},{},{}",
                rows - cpu,
                s.ns,
                s.up,
                s.down,
                s.error
            );
        }
    }
    Ok(())
}
