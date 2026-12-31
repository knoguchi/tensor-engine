//! One process per case so Linux VmHWM covers one policy and size.
#[cfg(not(target_os = "linux"))]
fn main() {}
#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
        TensorError,
        memory::{self, Space},
    };
    use tensor_engine_runtime::{DeviceSession, TileIo};

    struct Generated {
        global: bool,
        written: usize,
        read: usize,
    }
    fn value(i: usize) -> f32 {
        let v = (1 + ((i / 2) & 15)) as f32;
        if i.is_multiple_of(2) { v } else { -v }
    }
    impl TileIo for Generated {
        fn read(&mut self, i: usize, offset: usize, dst: &mut [u8]) -> Result<(), TensorError> {
            assert_eq!(i, 0);
            self.read += dst.len();
            for (j, v) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *v = value(offset / 4 + j).to_ne_bytes();
            }
            Ok(())
        }
        fn write(&mut self, i: usize, offset: usize, src: &[u8]) -> Result<(), TensorError> {
            assert_eq!((i, offset), (0, self.written));
            self.written += src.len();
            for (j, v) in src.as_chunks::<4>().0.iter().enumerate() {
                let x = value(offset / 4 + j);
                let expected = if self.global { x + 1. } else { x + x };
                assert_eq!(f32::from_ne_bytes(*v), expected, "byte {}", offset + j * 4);
            }
            Ok(())
        }
    }
    let args: Vec<_> = std::env::args().collect();
    let [_, kind, mib, mode, host, trial] = args.as_slice() else {
        panic!("rows|sum input_MiB legacy|stream host_MiB trial")
    };
    let global = kind == "sum";
    assert!(global || kind == "rows");
    let host = host.parse::<usize>()? << 20;
    let mib = mib.parse::<usize>()?;
    let budget = 128 << 20;
    let len = (mib << 18) + if global { 1 } else { 4096 };
    let width = if global { len } else { 4096 };
    let rows = len / width;
    let graph: tensor_engine_ir::Graph = if global {
        "(graph (per_row x Float32) (output (add x (reduce_sum x 0))))"
    } else {
        "(graph (per_row x Float32) (output (add x x)))"
    }
    .parse()?;
    let desc = TensorDescriptor::new(DType::Float32, [width]);
    let g = graph.resolve(std::slice::from_ref(&desc))?;
    let mut gpu = tensor_engine_cuda::Device::new()?;
    let mut s = DeviceSession::new(&mut gpu);
    let mut io = Generated {
        global,
        read: 0,
        written: 0,
    };
    memory::reset_peaks();
    let t = Instant::now();
    let stats = if mode == "stream" {
        let stats = s.execute_host_stream(&g, rows, host, budget, &mut io)?;
        assert!(stats.host_reserved_peak <= host);
        assert_eq!(stats.read_bytes, io.read);
        assert_eq!(stats.written_bytes, io.written);
        stats.device
    } else {
        assert!(
            mode == "legacy" && mib <= 256,
            "refusing oversized legacy allocation"
        );
        let _held = memory::hold(Space::Host, len * 8);
        let mut input = vec![0f32; len];
        let mut output = vec![0f32; len];
        io.read(
            0,
            0,
            MutableBufferView::from_slice(&mut input).overwrite_bytes()?,
        )?;
        let args = [TensorBatch {
            descriptor: desc.clone(),
            rows,
            is_constant: false,
            data: BufferView::from_slice(&input),
        }];
        let mut out = [TensorBatchOutput {
            descriptor: desc,
            rows,
            data: MutableBufferView::from_slice(&mut output),
        }];
        let part = s.execute_streaming(&g, &args, &[], &mut out, budget)?;
        io.write(0, 0, BufferView::from_slice(&output).as_slice()?)?;
        part
    };
    let ns = t.elapsed().as_nanos();
    assert_eq!(io.written, len * 4);
    assert!(stats.peak_bytes <= budget);
    let peak = memory::peak(Space::Host);
    if mode == "stream" {
        assert!(peak <= host)
    }
    let status = std::fs::read_to_string("/proc/self/status")?;
    let rss = status
        .lines()
        .find(|s| s.starts_with("VmHWM:"))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<usize>()?
        * 1024;
    println!(
        "{kind},{mib},{mode},{host},{budget},{trial},{ns},{},{},{},{},{},{},{},{}",
        io.read,
        io.written,
        stats.uploaded_bytes,
        stats.downloaded_bytes,
        peak,
        stats.peak_bytes,
        rss,
        stats.tiles
    );
    Ok(())
}
