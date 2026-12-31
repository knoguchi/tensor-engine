//! Copy to #169 and run there with --baseline. --large reads a zero-backed
//! 16 GiB + 512 KiB matrix on Linux. No sparse kernel or compressed upload.
#[cfg(not(target_os = "linux"))]
fn main() {}
#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use tensor_engine_core::{
        BufferView, Element, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
        TensorError,
        memory::{self, Space},
    };
    use tensor_engine_cuda::Device;
    use tensor_engine_runtime::DeviceSession;
    fn measure<T: Element + Default + PartialEq + std::fmt::Debug>(
        device: &mut Device,
        base: bool,
        shape: [usize; 3],
        x: &[T],
        w: &[T],
        expected: &[T],
        budgets: &[usize],
    ) -> Result<(), TensorError> {
        let [m, k, n] = shape;
        let ty = T::DTYPE;
        let graph: tensor_engine_ir::Graph =
            format!("(graph (per_row x {ty:?}) (shared w {ty:?}) (output (matmul x w)))")
                .parse()?;
        let types = [
            TensorDescriptor::new(ty, [k]),
            TensorDescriptor::new(ty, [k, n]),
        ];
        let g = graph.resolve(&types)?;
        let args = [
            TensorBatch {
                descriptor: types[0].clone(),
                rows: m,
                is_constant: false,
                data: BufferView::from_slice(x),
            },
            TensorBatch {
                descriptor: types[1].clone(),
                rows: m,
                is_constant: true,
                data: BufferView::from_slice(w),
            },
        ];
        let mut result = vec![T::default(); m * n];
        let bytes = size_of_val(w);
        let trials = if bytes > 1 << 30 { 1 } else { 6 };
        for &budget in budgets {
            let mut session = DeviceSession::new(device);
            session.set_k_tiling(true);
            for trial in 0..trials {
                let mut outputs = [TensorBatchOutput {
                    descriptor: g.output_descriptors()[0].clone(),
                    rows: m,
                    data: MutableBufferView::from_slice(&mut result),
                }];
                memory::reset_peaks();
                let start = std::time::Instant::now();
                session.execute(&g, &args, &[], &mut outputs, budget)?;
                let ns = start.elapsed().as_nanos();
                let r = session.resources();
                assert!(r.peak_bytes <= budget);
                let mode = if base { "baseline" } else { "panels" };
                if base {
                    assert_eq!(
                        (r.uploaded_bytes, r.downloaded_bytes, r.peak_bytes),
                        (0, 0, 0)
                    );
                } else {
                    assert!(r.uploaded_bytes >= bytes + size_of_val(x));
                }
                assert_eq!(result, expected);
                if trials == 1 || trial != 0 {
                    println!(
                        "{mode},{ty:?},{m},{k},{n},{bytes},{budget},{trial},{ns},{},{},{},{},{}",
                        r.uploaded_bytes,
                        r.downloaded_bytes,
                        r.peak_bytes,
                        memory::peak(Space::Host),
                        result.len()
                    );
                }
            }
        }
        Ok(())
    }
    let base = std::env::args().any(|a| a == "--baseline");
    let mut device = Device::new()?;
    println!(
        "mode,dtype,m,k,n,weight_bytes,budget,trial,ns,h2d,d2h,peak_device,peak_host_scratch,matched"
    );
    if std::env::args().any(|a| a == "--large") {
        let (k, n) = (32769, 65536);
        let mut x = vec![i64::MAX; k];
        let mut w = vec![0i64; k * n];
        for p in 0..3 {
            w[p * n..(p + 1) * n].fill(i64::MAX);
            w[(k - 1 - p) * n..(k - p) * n].fill(-i64::MAX);
        }
        x[k / 2] = 1;
        let expected: Vec<_> = (0..n).map(|j| j as i64 - 32768).collect();
        w[k / 2 * n..(k / 2 + 1) * n].copy_from_slice(&expected);
        return measure(
            &mut device,
            base,
            [1, k, n],
            &x,
            &w,
            &expected,
            &[256 << 20, 512 << 20],
        );
    }
    macro_rules! bench {
        ($t:ty) => {{
            for [m, k, n, budget] in [[3, 257, 67, 8192], [8, 1025, 129, 32768]] {
                let x: Vec<$t> = (0..m * k).map(|i| (i % 7 + 1) as $t).collect();
                let w: Vec<$t> = (0..k * n)
                    .map(|i| ((i % 11) as i32 - 5).max(if <$t>::MIN == 0 { 0 } else { -5 }) as $t)
                    .collect();
                let expected: Vec<_> = (0..m * n)
                    .map(|i| {
                        let sum = (0..k)
                            .map(|p| x[i / n * k + p] as i128 * w[p * n + i % n] as i128)
                            .sum::<i128>();
                        sum.clamp(<$t>::MIN as i128, <$t>::MAX as i128) as $t
                    })
                    .collect();
                measure(
                    &mut device,
                    base,
                    [m, k, n],
                    &x,
                    &w,
                    &expected,
                    &[budget, budget * 2],
                )?;
            }
        }};
    }
    bench!(i8);
    bench!(u8);
    bench!(i16);
    bench!(u16);
    bench!(i32);
    bench!(u32);
    bench!(i64);
    bench!(u64);
    Ok(())
}
