//! Run identical graph fixtures on the local CPU and GPU. See docs/internal/validation.md.
#[cfg(not(any(target_os = "macos", all(target_os = "linux", feature = "cuda"))))]
fn main() {
    eprintln!("Run on macOS or Linux with --features cuda");
}

#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{fs, io::Write, time::Instant};
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    #[cfg(target_os = "linux")]
    use tensor_engine_cuda::Device;
    use tensor_engine_ir::Graph;
    #[cfg(target_os = "macos")]
    use tensor_engine_metal::Device;
    use tensor_engine_runtime::{DeviceSession, execute};

    let mut device = Device::new()?;
    println!("case,cpu_us,gpu_us,device_ops,profile_ops,max_abs");
    for name in ["dense64", "dense512", "d2q9", "dynamics", "rain"] {
        let base = format!("target/fixtures/{name}");
        let graph: Graph = fs::read_to_string(format!("{base}.te"))?.parse()?;
        let raw = fs::read(format!("{base}.bin"))?;
        let (words, tail) = raw.as_chunks::<4>();
        assert!(tail.is_empty());
        let storage = words
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>();
        let mut data = storage.as_slice();
        let mut inputs = Vec::new();
        for line in fs::read_to_string(format!("{base}.txt"))?.lines() {
            let mut cols = line.split_whitespace();
            let dtype = match cols.next() {
                Some("<u4") => DType::UInt32,
                Some("<f4") => DType::Float32,
                _ => return Err("unknown type".into()),
            };
            let is_constant = cols.next() == Some("1");
            let dims = cols
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()?;
            let descriptor = TensorDescriptor::new(dtype, dims.as_slice());
            let (part, rest) = data.split_at(descriptor.byte_size(1)? / 4);
            data = rest;
            inputs.push(TensorBatch {
                descriptor,
                data: BufferView::from_slice(part),
                rows: 1,
                is_constant,
            });
        }
        assert!(data.is_empty());
        let types = inputs
            .iter()
            .map(|x| x.descriptor.clone())
            .collect::<Vec<_>>();
        let resolved = graph.resolve(&types)?;
        let mut session = DeviceSession::new(&mut device);
        let mut times = [0.; 2];
        let mut results = Vec::new();
        for (which, time) in times.iter_mut().enumerate() {
            let mut buffers = Vec::new();
            for ty in resolved.output_descriptors() {
                assert_eq!(ty.dtype, DType::Float32);
                buffers.push(vec![0f32; ty.byte_size(1)? / 4]);
            }
            let mut outputs = resolved
                .output_descriptors()
                .iter()
                .zip(&mut buffers)
                .map(|(ty, buf)| TensorBatchOutput {
                    descriptor: ty.clone(),
                    data: MutableBufferView::from_slice(buf),
                    rows: 1,
                })
                .collect::<Vec<_>>();
            let mut samples = Vec::new();
            for trial in 0..12 {
                let start = Instant::now();
                if which == 0 {
                    execute(&resolved, &inputs, &mut outputs)?;
                } else {
                    session.execute(&resolved, &inputs, &[], &mut outputs, 256 << 20)?;
                }
                if trial > 0 {
                    samples.push(start.elapsed());
                }
            }
            samples.sort();
            *time = samples[5].as_secs_f64() * 1e6;
            drop(outputs);
            let flat = buffers.concat();
            let mut file = std::io::BufWriter::new(fs::File::create(format!("{base}.{which}"))?);
            for v in &flat {
                file.write_all(&v.to_le_bytes())?;
            }
            file.flush()?;
            results.push(flat);
        }
        let mut peak = 0f32;
        for (&a, &b) in results[0].iter().zip(&results[1]) {
            peak = peak.max((a - b).abs());
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-4 + 1e-5 * a.abs(),
                "{name}: {a} vs {b}"
            );
        }
        // Profiling uses a separate, synchronous execution. Keep it out of timings.
        let mut remaining = results[1].as_mut_slice();
        let mut outputs = Vec::new();
        for ty in resolved.output_descriptors() {
            let (buf, rest) = remaining.split_at_mut(ty.byte_size(1)? / 4);
            remaining = rest;
            outputs.push(TensorBatchOutput {
                descriptor: ty.clone(),
                data: MutableBufferView::from_slice(buf),
                rows: 1,
            });
        }
        session.set_profiling(true);
        session.execute(&resolved, &inputs, &[], &mut outputs, 256 << 20)?;
        let ops = session.profile();
        let gpu = ops.iter().filter(|op| op.on_device).count();
        println!(
            "{name},{:.2},{:.2},{gpu},{},{peak:.8e}",
            times[0],
            times[1],
            ops.len()
        );
        assert!(gpu > 0 && gpu == ops.len(), "{name} fell back to CPU");
    }
    Ok(())
}
