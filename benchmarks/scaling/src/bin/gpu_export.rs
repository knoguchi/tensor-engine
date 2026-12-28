//! Time of a graph on the GPU, split into transfers and the rest. The weights
//! stay on the device. Uses 8192 rows. Operations are queued, so a download
//! includes the wait for those that are not finished.

use scaling::*;
use std::time::{Duration, Instant};
use tensor_engine_core::{BufferView, TensorError};
use tensor_engine_runtime::{Device, DeviceOp, DeviceSession, execute};

const ROWS: usize = 8192;

/// Measures the transfers of a device.
struct Timed {
    device: tensor_engine_cuda::Device,
    upload: Duration,
    download: Duration,
}

impl Device for Timed {
    type Buffer = <tensor_engine_cuda::Device as Device>::Buffer;

    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        self.device.workspace(op)
    }

    fn upload(&mut self, data: BufferView<'_>) -> Result<Self::Buffer, TensorError> {
        let start = Instant::now();
        let buffer = Device::upload(&mut self.device, data);
        self.upload += start.elapsed();
        buffer
    }

    fn download(&mut self, buffer: &Self::Buffer, data: &mut [u8]) -> Result<(), TensorError> {
        let start = Instant::now();
        let result = self.device.download(buffer, data);
        self.download += start.elapsed();
        result
    }

    fn enqueue(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError> {
        self.device.enqueue(op, inputs)
    }

    fn finish(&mut self) -> Result<(), TensorError> {
        self.device.finish()
    }

    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError> {
        self.device.compute(op, inputs)
    }
}

fn main() {
    let (x, all_weights) = (data(ROWS * N, 1, 1.0), weights(16));
    let mut y = vec![0.0; ROWS * N];
    println!("median ms per batch of {ROWS} rows");
    println!(
        "{:>6}{:>8}{:>8}{:>10}{:>8}",
        "layers", "total", "upload", "download", "rest"
    );
    for layers in [1, 16] {
        let graph = graph(layers);
        let inputs = inputs(&x, ROWS, &all_weights[..layers]);
        let resolved = graph.resolve(&descriptors(&inputs)).unwrap();
        let keys: Vec<_> = (0..inputs.len())
            .map(|i| (i > 0).then_some([i as u8; 16]))
            .collect();
        let mut expected = vec![0.0; ROWS * N];
        execute(&resolved, &inputs, &mut [output(&mut expected, ROWS)]).unwrap();
        let mut device = Timed {
            device: tensor_engine_cuda::Device::new().unwrap(),
            upload: Duration::ZERO,
            download: Duration::ZERO,
        };
        let mut session = DeviceSession::new(&mut device);
        let mut times = [vec![], vec![], vec![], vec![]];
        let mut before = (Duration::ZERO, Duration::ZERO);
        for turn in 0..24 {
            let start = Instant::now();
            let outputs = &mut [output(&mut y, ROWS)];
            session
                .execute(&resolved, &inputs, &keys, outputs, 12 << 30)
                .unwrap();
            let total = start.elapsed();
            let now = (session.device().upload, session.device().download);
            let (up, down) = (now.0 - before.0, now.1 - before.1);
            before = now;
            if turn > 2 {
                for (times, time) in times.iter_mut().zip([total, up, down, total - up - down]) {
                    times.push(time.as_secs_f64() * 1e3);
                }
            }
            assert!(expected.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-5));
            y.fill(-1.0);
        }
        let [total, up, down, rest] = times.map(median);
        println!("{layers:>6}{total:>8.1}{up:>8.1}{down:>10.1}{rest:>8.1}");
    }
}
