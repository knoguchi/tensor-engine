//! Linux only. Use a private immutable test file. See the storage panel benchmark.
#[cfg(not(target_os = "linux"))]
fn main() {}
#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{
        ffi::c_void,
        fs::File,
        os::{fd::AsRawFd, unix::fs::FileExt},
    };
    use tensor_engine_core::{
        BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorBatchOutput,
        TensorDescriptor, TensorError,
        memory::{self, Space},
    };
    use tensor_engine_runtime::{DeviceSession, TileIo};

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn posix_fadvise(fd: i32, offset: i64, length: i64, advice: i32) -> i32;
    }
    fn counter(path: &str, name: &str) -> usize {
        let data = std::fs::read_to_string(path).unwrap();
        data.lines()
            .find_map(|line| line.strip_prefix(name))
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap()
    }
    struct Io<'a> {
        file: &'a File,
        x: &'a [f32],
        y: &'a mut [f32],
        reads: usize,
        stop: bool,
        writes: usize,
        bytes: usize,
    }
    impl TileIo for Io<'_> {
        fn read(&mut self, i: usize, offset: usize, dst: &mut [u8]) -> Result<(), TensorError> {
            if i == 0 {
                dst.copy_from_slice(
                    BufferView::from_slice(self.x)
                        .subview(offset, dst.len())
                        .as_slice()?,
                );
            } else {
                if self.reads == 0 {
                    assert_eq!(offset, 0);
                }
                self.file
                    .read_exact_at(dst, offset as u64)
                    .map_err(|e| TensorError::new(ErrorCode::InvalidBuffer, e.to_string()))?;
                self.reads += 1;
                self.bytes += dst.len();
            }
            Ok(())
        }
        fn cancelled(&self) -> bool {
            self.stop && self.reads >= 2
        }
        fn write(&mut self, _: usize, offset: usize, src: &[u8]) -> Result<(), TensorError> {
            MutableBufferView::from_slice(self.y)
                .subview(offset, src.len())
                .overwrite_bytes()?
                .copy_from_slice(src);
            self.writes += 1;
            Ok(())
        }
    }
    let args: Vec<_> = std::env::args().collect();
    let mode = &args[1];
    let k: usize = args[2].parse()?;
    let n = 65536;
    let m = 2;
    let len = k
        .checked_mul(n * 4)
        .filter(|&bytes| bytes > 0 && bytes <= isize::MAX as usize)
        .ok_or("invalid file range")?;
    let gpu: usize = args[3].parse::<usize>()? << 20;
    let host = gpu + (8 << 20);
    let file = File::open(&args[4])?;
    assert!(file.metadata()?.len() >= len as u64);
    let ir: tensor_engine_ir::Graph =
        "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))".parse()?;
    let types = [
        TensorDescriptor::new(DType::Float32, [k]),
        TensorDescriptor::new(DType::Float32, [k, n]),
    ];
    let g = ir.resolve(&types)?;
    let mut dev = tensor_engine_cuda::Device::new()?;
    let mut s = DeviceSession::new(&mut dev);
    s.set_k_tiling(true);
    s.set_k_pipeline(false);
    let x: Vec<_> = (0..m * k)
        .map(|i| if i / k == 0 { 1. } else { -1. })
        .collect::<Vec<f32>>();
    let mut y = vec![0f32; m * n];
    let mut io = Io {
        file: &file,
        x: &x,
        y: &mut y,
        reads: 0,
        writes: 0,
        stop: mode == "retry",
        bytes: 0,
    };
    if io.stop {
        let err = s
            .execute_host_stream(&g, m, host, gpu, &mut io)
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::Cancelled);
        assert_eq!((io.reads, io.writes, s.cached_bytes()), (2, 0, 0));
        io.reads = 0;
        io.stop = false;
        io.bytes = 0;
        memory::reset_peaks();
        assert_eq!(
            (memory::peak(Space::Device), memory::peak(Space::Host)),
            (0, 0)
        );
        eprintln!("cancelled after 2 weight reads, 0 writes, 0 retained tensor bytes");
    }
    assert_eq!(
        // SAFETY: Linux POSIX_FADV_DONTNEED on our open, synced test file.
        unsafe { posix_fadvise(file.as_raw_fd(), 0, len as i64, 4) },
        0
    );
    let before = counter("/proc/self/io", "read_bytes:");
    memory::reset_peaks();
    let start = std::time::Instant::now();
    let (up, down, peak, reserved, logical) = if mode == "mapped" {
        // SAFETY: private read-only mapping of an immutable file of at least len bytes.
        // No mapping-backed references escape this scope.
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, file.as_raw_fd(), 0) };
        assert_ne!(ptr as isize, -1);
        {
            // SAFETY: mmap returns page-aligned storage, f32 accepts every bit pattern.
            let w = unsafe { std::slice::from_raw_parts(ptr.cast::<f32>(), len / 4) };
            let inputs = [x.as_slice(), w]
                .into_iter()
                .enumerate()
                .map(|(i, v)| TensorBatch {
                    descriptor: types[i].clone(),
                    rows: m,
                    is_constant: i == 1,
                    data: BufferView::from_slice(v),
                })
                .collect::<Vec<_>>();
            s.execute(
                &g,
                &inputs,
                &[],
                &mut [TensorBatchOutput {
                    descriptor: g.output_descriptors()[0].clone(),
                    rows: m,
                    data: MutableBufferView::from_slice(&mut y),
                }],
                gpu,
            )?;
        }
        // SAFETY: the mapping is no longer borrowed.
        assert_eq!(unsafe { munmap(ptr, len) }, 0);
        let r = s.resources();
        (r.uploaded_bytes, r.downloaded_bytes, r.peak_bytes, 0, len)
    } else {
        let r = s.execute_host_stream(&g, m, host, gpu, &mut io)?;
        assert!(r.host_reserved_peak <= host && io.reads >= 2);
        assert_eq!(io.bytes, len);
        (
            r.device.uploaded_bytes,
            r.device.downloaded_bytes,
            r.device.peak_bytes,
            r.host_reserved_peak,
            io.bytes,
        )
    };
    let ns = start.elapsed().as_nanos();
    let physical = counter("/proc/self/io", "read_bytes:") - before;
    assert!(peak <= gpu && up == len + m * k * 4 && down == m * n * 4);
    for (i, &v) in y.iter().enumerate() {
        assert_eq!(v, ((i % 8 + 1) * k) as f32 * if i < n { 1. } else { -1. });
    }
    let scratch = memory::peak(Space::Host);
    let rss = counter("/proc/self/status", "VmHWM:") * 1024;
    println!(
        "{mode},{k},{n},{gpu},{ns},{logical},{physical},{up},{down},{peak},{scratch},{rss},{reserved},true"
    );
    Ok(())
}
