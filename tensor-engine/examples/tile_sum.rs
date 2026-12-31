//! Compare host-bounded reductions on macOS and Linux.
#[cfg(not(any(target_os = "macos", all(target_os = "linux", feature = "cuda"))))]
fn main() {
    eprintln!("Run on macOS or Linux with --features cuda");
}

#[cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tensor_engine_core::{DType, ErrorCode, TensorDescriptor, TensorError};
    #[cfg(target_os = "linux")]
    use tensor_engine_cuda::Device;
    use tensor_engine_ir::Graph;
    #[cfg(target_os = "macos")]
    use tensor_engine_metal::Device;
    use tensor_engine_runtime::{DeviceSession, TileIo};
    struct Io(Vec<u8>, Vec<u8>);
    impl TileIo for Io {
        fn read(&mut self, _: usize, offset: usize, dst: &mut [u8]) -> Result<(), TensorError> {
            dst.copy_from_slice(&self.0[offset..offset + dst.len()]);
            Ok(())
        }
        fn write(&mut self, _: usize, offset: usize, src: &[u8]) -> Result<(), TensorError> {
            assert_eq!(offset, 0);
            self.1.clear();
            self.1.extend_from_slice(src);
            Ok(())
        }
    }
    let mut dev = Device::new()?;
    let mut s = DeviceSession::new(&mut dev);
    let len = 32771;
    // The old scalar sum reserved 40 bytes beyond the input. Add the
    // difference for a second sweep with exactly the old split points.
    let matched = std::env::args().any(|arg| arg == "--matched");
    println!(
        "backend,dtype,budget,position,tiles,width,expected,actual,abs_error,median_ns,host_peak,gpu_peak,h2d,d2h,status"
    );
    for gpu in [false, true] {
        let backend = if !gpu {
            "cpu"
        } else if cfg!(target_os = "macos") {
            "metal"
        } else {
            "cuda"
        };
        if !gpu && cfg!(target_os = "linux") && !std::env::args().any(|arg| arg == "--include-cpu")
        {
            continue;
        }
        for ty in [DType::Float32, DType::Int8, DType::Int64, DType::Float64] {
            let ir: Graph =
                format!("(graph (per_row x {ty:?}) (output (reduce_sum x 0)))").parse()?;
            let g = ir.resolve(&[TensorDescriptor::new(ty, [len])])?;
            for budget in [4096, 16384, 65536, 524288] {
                let boundary = ((budget - 40) / ty.width()).min(len - 2);
                let budget = if matched {
                    if ty != DType::Float32 || budget >= len * 4 {
                        continue;
                    }
                    budget + 24
                } else {
                    budget
                };
                for pos in [1, boundary - 1, boundary] {
                    let mut io = Io(vec![0; ty.width() * len], vec![]);
                    let expected = match ty {
                        DType::Float32 | DType::Float64 => {
                            let mut put = |i: usize, x: f32| {
                                let d = &mut io.0[i * ty.width()..][..ty.width()];
                                if ty == DType::Float32 {
                                    d.copy_from_slice(&x.to_ne_bytes())
                                } else {
                                    d.copy_from_slice(&f64::from(x).to_ne_bytes())
                                }
                            };
                            put(0, 16777216.);
                            put(pos, 1.);
                            put(len - 1, -16777216.);
                            1.
                        }
                        DType::Int8 => {
                            io.0[0] = 100;
                            io.0[pos] = 100;
                            io.0[len - 1] = (-100i8) as u8;
                            100.
                        }
                        _ => {
                            for (i, x) in [(0, i64::MAX), (pos, 7), (len - 1, -i64::MAX)] {
                                io.0[i * 8..][..8].copy_from_slice(&x.to_ne_bytes());
                            }
                            7.
                        }
                    };
                    let label = format!("{backend},{ty:?},{budget},{pos}");
                    let mut run = || {
                        s.execute_host_stream(&g, 1, budget, if gpu { budget } else { 0 }, &mut io)
                    };
                    let stats = match run() {
                        Err(e) if e.code() == ErrorCode::ResourceExhausted => {
                            println!("{label},,,{expected},,,,,,,,unsupported");
                            continue;
                        }
                        r => r?,
                    };
                    let mut times = [0; 9];
                    for t in &mut times {
                        let start = std::time::Instant::now();
                        run()?;
                        *t = start.elapsed().as_nanos();
                    }
                    times.sort_unstable();
                    let bytes = io.1.as_slice();
                    let actual = match ty {
                        DType::Float32 => f32::from_ne_bytes(bytes.try_into()?) as f64,
                        DType::Float64 => f64::from_ne_bytes(bytes.try_into()?),
                        DType::Int8 => bytes[0] as i8 as f64,
                        _ => i64::from_ne_bytes(bytes.try_into()?) as f64,
                    };
                    let d = stats.device;
                    assert!(stats.host_reserved_peak <= budget && d.peak_bytes <= budget);
                    if matched {
                        assert_eq!(d.tile_extent, Some(boundary));
                    }
                    if gpu && !(backend == "metal" && ty == DType::Float64) {
                        assert!(d.peak_bytes > 0);
                    }
                    println!(
                        "{label},{},{},{expected},{actual},{},{},{},{},{},{},ok",
                        d.tiles,
                        d.tile_extent.unwrap_or(len),
                        (actual - expected).abs(),
                        times[4],
                        stats.host_reserved_peak,
                        d.peak_bytes,
                        d.uploaded_bytes,
                        d.downloaded_bytes
                    );
                }
            }
        }
    }
    Ok(())
}
