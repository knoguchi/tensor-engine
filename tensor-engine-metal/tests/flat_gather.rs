//! Resident one-dimensional neighbour lookup, independent of application code.
#![cfg(target_os = "macos")]
use std::{sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_metal::Device;
use tensor_engine_runtime::{Device as Backend, DeviceSession};

#[allow(
    clippy::arc_with_non_send_sync,
    reason = "The resident API uses Arc even within one session"
)]
fn check(device: &mut Device, n: usize, depth: usize, trials: usize, invalid: bool) {
    let body = (0..depth).fold("x".to_owned(), |x, _| format!("(gather {x} i 0)"));
    let graph: Graph = format!("(graph (per_row x Float32) (shared i UInt32) (output {body}))")
        .parse()
        .unwrap();
    let mut indices: Vec<_> = (0..n).map(|i| ((i + 17) % n) as u32).collect();
    indices[0] = indices[1];
    if invalid {
        indices[n - 1] = n as u32;
    }
    // Use distinct bit patterns including NaNs and negative zero.
    let mut data: Vec<f32> = (0..n + 9)
        .map(|i| f32::from_bits((i as u32).wrapping_mul(0x9e3779b1)))
        .collect();
    data[4] = -0.;
    data[5] = f32::from_bits(0x7fc0_0055);
    let types = [
        TensorDescriptor::new(DType::Float32, [data.len()]),
        TensorDescriptor::new(DType::UInt32, [n]),
    ];
    let g = graph.resolve(&types).unwrap();
    let args = [
        BufferView::from_slice(&data),
        BufferView::from_slice(&indices),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, data)| TensorBatch {
        descriptor: types[i].clone(),
        rows: 1,
        is_constant: i == 1,
        data,
    })
    .collect::<Vec<_>>();
    let uploaded: Vec<_> = args
        .iter()
        .map(|t| Some(Arc::new(Backend::upload(device, t.data).unwrap())))
        .collect();
    let before = device.dispatch_count();
    let mut session = DeviceSession::new(device);
    let mut times = vec![];
    for trial in 0..trials + 3 {
        let t = Instant::now();
        let result = session.execute_batch_resident(&g, &args, &uploaded, &[], 1, 1 << 28);
        if invalid {
            assert_eq!(result.err().unwrap().code(), ErrorCode::IndexOutOfRange);
            return;
        }
        let result = result.unwrap();
        let elapsed = t.elapsed().as_nanos();
        if trial >= 3 {
            times.push(elapsed);
        }
        assert_eq!(session.resources().uploaded_bytes, 0);
        assert_eq!(session.resources().downloaded_bytes, 0);
        if trial == trials + 2 {
            let mut out = vec![0f32; n];
            assert_eq!(
                session.device().dispatch_count() - before,
                ((trials + 3) * depth) as u64
            );
            drop(session);
            device
                .download_output(&result[0], &mut MutableBufferView::from_slice(&mut out))
                .unwrap();
            for (i, y) in out.iter().enumerate() {
                let source = (0..depth).fold(i, |j, _| indices[j] as usize);
                assert_eq!(data[source].to_bits(), y.to_bits());
            }
            break;
        }
    }
    times.sort_unstable();
    eprintln!("flat-gather,{n},{depth},{trials},{}", times[trials / 2]);
    tensor_engine_metal::flush_timeline();
}

#[test]
fn flat_gather_checks_indices_and_preserves_bits() {
    let mut device = Device::new().unwrap();
    check(&mut device, 257, 2, 1, true);
    check(&mut device, 257, 2, 1, false);
    check(&mut device, 4096, 1, 1, false);
}

#[test]
#[ignore = "component benchmark on Metal"]
fn flat_gather_chain() {
    let mut device = Device::new().unwrap();
    for n in [4096, 9 * 256 * 96, 1 << 20] {
        check(&mut device, n, 32, 51, false);
    }
}
