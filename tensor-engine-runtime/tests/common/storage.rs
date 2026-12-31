use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorDescriptor, TensorError,
    memory::{self, Space},
};
use tensor_engine_runtime::{Device, DeviceSession, TileIo};

struct Source {
    w: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
    reads: usize,
    writes: usize,
    interrupt: Option<ErrorCode>,
}
impl TileIo for Source {
    fn read(&mut self, i: usize, offset: usize, dst: &mut [u8]) -> Result<(), TensorError> {
        let data = if i == 0 {
            if self.reads == 0 {
                assert_eq!(offset, 0);
            }
            self.reads += 1;
            if self.reads == 2 && self.interrupt == Some(ErrorCode::InvalidBuffer) {
                return Err(TensorError::new(ErrorCode::InvalidBuffer, "short read"));
            }
            &self.w
        } else {
            &self.x
        };
        dst.copy_from_slice(
            BufferView::from_slice(data)
                .subview(offset, dst.len())
                .as_slice()?,
        );
        Ok(())
    }
    fn cancelled(&self) -> bool {
        self.reads >= 2 && self.interrupt == Some(ErrorCode::Cancelled)
    }
    fn write(&mut self, _: usize, offset: usize, src: &[u8]) -> Result<(), TensorError> {
        self.writes += 1;
        MutableBufferView::from_slice(&mut self.y)
            .subview(offset, src.len())
            .overwrite_bytes()?
            .copy_from_slice(src);
        Ok(())
    }
}
pub fn check(device: &mut impl Device) {
    let (m, k, n) = (3, 101, 67);
    let ir: tensor_engine_ir::Graph =
        "(graph (shared w Float32) (per_row x Float32) (output (matmul x w)))"
            .parse()
            .unwrap();
    let g = ir
        .resolve(&[
            TensorDescriptor::new(DType::Float32, [k, n]),
            TensorDescriptor::new(DType::Float32, [k]),
        ])
        .unwrap();
    let mut io = Source {
        w: (0..k * n).map(|i| (i % 13) as f32 - 6.).collect(),
        x: (0..m * k).map(|i| (i % 5) as f32 - 2.).collect(),
        y: vec![f32::NAN; m * n],
        reads: 0,
        writes: 0,
        interrupt: None,
    };
    let mut session = DeviceSession::new(device);
    session.set_k_tiling(true);
    for budget in [192, 1024] {
        for interrupt in [
            Some(ErrorCode::Cancelled),
            Some(ErrorCode::InvalidBuffer),
            None,
        ] {
            io.interrupt = interrupt;
            io.reads = 0;
            io.writes = 0;
            io.y.fill(f32::NAN);
            memory::reset_peaks();
            let result = session.execute_host_stream(&g, m, 1900, budget, &mut io);
            assert!(memory::peak(Space::Host) <= 1900);
            memory::reset_peaks();
            assert_eq!(
                (memory::peak(Space::Host), memory::peak(Space::Device)),
                (0, 0)
            );
            if let Some(code) = interrupt {
                assert_eq!(result.unwrap_err().code(), code);
                assert_eq!((io.reads, io.writes), (2, 0));
                continue;
            }
            let stats = result.unwrap();
            assert!(
                stats.device.tiles > m
                    && stats.device.peak_bytes <= budget
                    && stats.host_reserved_peak <= 1900
            );
            for (i, &v) in io.y.iter().enumerate() {
                let expected: f32 = (0..k)
                    .map(|p| io.x[i / n * k + p] * io.w[p * n + i % n])
                    .sum();
                assert_eq!(v, expected);
            }
        }
    }
}
