//! Run on both revisions. --baseline uses the leading-axis rewrite for the
//! oversized case to avoid materializing a >16 GiB CPU fallback.
#[cfg(not(target_os = "linux"))]
fn main() {}
#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
        memory::{self, Space},
    };
    use tensor_engine_runtime::DeviceSession;
    let panels = std::env::args().any(|s| s == "--panels");
    let baseline = std::env::args().any(|s| s == "--baseline");
    let strided = std::env::args().any(|s| s == "--strided");
    let mut dev = tensor_engine_cuda::Device::new()?;
    println!("mode,m,n,budget_mib,trial,ns,tiles,h2d,d2h,peak_device,peak_host_scratch,matched");
    let cases = &[
        (513, 257, 1),
        (2049, 1025, 4),
        (2049, 1025, 16),
        (65536, 65537, 128),
        (65536, 65537, 512),
    ];
    let strided_cases = &[(513, 257, 1), (2049, 1025, 4), (2049, 1025, 32)];
    for &(m, n, mib) in if strided {
        &strided_cases[..]
    } else {
        &cases[..]
    } {
        let large = m == 65536;
        if panels && !large {
            continue;
        }
        let manual = baseline && large && !panels;
        let (decl, x, shape, mode) = if manual {
            ("(shared x Float32)", "x", vec![m, 1], "manual-leading")
        } else {
            (
                "(per_row x Float32)",
                "(transpose x 1 0)",
                vec![1, m, 1],
                if panels {
                    "manual-panels"
                } else if baseline {
                    "original"
                } else {
                    "axis"
                },
            )
        };
        let axis = if manual { 1 } else { 2 };
        let ir: tensor_engine_ir::Graph = format!(
            "(graph (per_row b Float32) {decl}
              (let* ((z (add b {x})))
                (output (reduce_max z {axis}) (reduce_min z {axis}))))"
        )
        .parse()?;
        let b: Vec<_> = (0..m).map(|i| (i % 31) as f32).collect();
        let columns = if strided { m } else { 1 };
        let x: Vec<_> = (0..n * columns)
            .map(|i| ((i / columns) % 17 + i % columns % 5) as f32)
            .collect();
        let types = [
            TensorDescriptor::new(DType::Float32, shape),
            TensorDescriptor::new(DType::Float32, if manual { [1, n] } else { [n, columns] }),
        ];
        let g = ir.resolve(&types)?;
        let args = [&b, &x]
            .into_iter()
            .enumerate()
            .map(|(i, v)| TensorBatch {
                descriptor: types[i].clone(),
                rows: 1,
                is_constant: i == 1 && manual,
                data: BufferView::from_slice(v),
            })
            .collect::<Vec<_>>();
        let mut s = DeviceSession::new(&mut dev);
        for trial in 0..if large { 3 } else { 6 } {
            let mut y = [vec![0f32; m], vec![0f32; m]];
            let mut out = y
                .iter_mut()
                .zip(g.output_descriptors())
                .map(|(v, d)| TensorBatchOutput {
                    descriptor: d.clone(),
                    rows: 1,
                    data: MutableBufferView::from_slice(v),
                })
                .collect::<Vec<_>>();
            memory::reset_peaks();
            let now = std::time::Instant::now();
            let r = if panels {
                // #170 caller controls one slice of b and both output offsets.
                // Leave room for x and its transpose, z, b and both reductions.
                let width = ((mib << 20) - 8 * n) / (4 * n + 12);
                let mut total = tensor_engine_runtime::StreamStats::default();
                for start in (0..m).step_by(width) {
                    let len = width.min(m - start);
                    let mut ty = types.clone();
                    ty[0].shape[1] = len;
                    let tile = ir.resolve(&ty)?;
                    let mut a = args.clone();
                    a[0].descriptor = ty[0].clone();
                    a[0].data = BufferView::from_slice(&b[start..start + len]);
                    let mut targets = out
                        .iter_mut()
                        .zip(tile.output_descriptors())
                        .map(|(o, d)| TensorBatchOutput {
                            descriptor: d.clone(),
                            rows: 1,
                            data: o.data.subview(4 * start, 4 * len),
                        })
                        .collect::<Vec<_>>();
                    let part = s.execute_streaming(&tile, &a, &[], &mut targets, mib << 20)?;
                    total.tiles += part.tiles;
                    total.uploaded_bytes += part.uploaded_bytes;
                    total.downloaded_bytes += part.downloaded_bytes;
                    total.peak_bytes = total.peak_bytes.max(part.peak_bytes);
                }
                total
            } else {
                s.execute_streaming(&g, &args, &[], &mut out, mib << 20)?
            };
            let ns = now.elapsed().as_nanos();
            assert!(r.peak_bytes <= mib << 20);
            for (i, &bias) in b.iter().enumerate() {
                let lo = bias + (i % columns % 5) as f32;
                assert_eq!((y[0][i], y[1][i]), (lo + 16., lo));
            }
            if trial > 0 {
                println!(
                    "{mode},{m},{n},{mib},{trial},{ns},{},{},{},{},{},true",
                    r.tiles,
                    r.uploaded_bytes,
                    r.downloaded_bytes,
                    r.peak_bytes,
                    memory::peak(Space::Host)
                );
            }
        }
    }
    Ok(())
}
