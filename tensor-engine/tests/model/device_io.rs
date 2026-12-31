use super::*;
use cudarc::driver::{CudaContext, DevicePtr, DevicePtrMut};
use std::time::Instant;

// Run explicitly with TE_IO_BENCH=time or trace. An ordinary test run
// still checks all shapes against a host reference.
#[test]
#[ignore = "needs a CUDA GPU"]
fn device_io_sweep() {
    let _selection = CUDA_SELECTION.lock().unwrap();
    // SAFETY: a null error pointer is allowed.
    assert_eq!(unsafe { te_gpu_set_device(0, null_mut()) }, 0);
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let mode = std::env::var("TE_IO_BENCH").unwrap_or_default();
    for (name, expr) in [("add", "a"), ("softmax", "s")] {
        let text = format!(
            "(graph (per_row x Float32) (per_row y Float32) (let* ((a (add x y)) (s (softmax a))) (output {expr})))"
        );
        let model = load(text.as_bytes(), &[]).unwrap();
        for rows in [1, 128, 1024, 4096] {
            let len = rows * 512;
            let x: Vec<f32> = (0..len).map(|i| (i % 7) as f32 * 0.125).collect();
            let y = vec![0.25f32; len];
            let left = stream.clone_htod(&x).unwrap();
            let right = stream.clone_htod(&y).unwrap();
            let mut out = stream.alloc_zeros::<f32>(len).unwrap();
            let bytes = (len * 4) as u64;
            {
                let (a, _a) = left.device_ptr(&stream);
                let (b, _b) = right.device_ptr(&stream);
                let (c, _c) = out.device_ptr_mut(&stream);
                let inputs = [a, b].map(|p| te_batch {
                    descriptor: descriptor(1, &[512]),
                    data: p as *const c_void,
                    byte_len: bytes,
                    rows: rows as u64,
                    is_constant: 0,
                    cache_key: null(),
                });
                let output = te_batch_output {
                    descriptor: descriptor(1, &[512]),
                    data: c as *mut c_void,
                    byte_len: bytes,
                    rows: rows as u64,
                };
                let run = || {
                    // SAFETY: all allocations remain live through synchronization.
                    let code = unsafe {
                        te_model_execute_on_device(
                            model.0,
                            inputs.as_ptr(),
                            2,
                            &output,
                            1,
                            stream.cu_stream().cast(),
                            null_mut(),
                        )
                    };
                    assert_eq!(code, 0);
                    stream.synchronize().unwrap();
                };
                run();
                if mode == "time" {
                    for _ in 0..9 {
                        run();
                    }
                    for trial in 0..31 {
                        let start = Instant::now();
                        for _ in 0..10 {
                            run();
                        }
                        println!(
                            "IO,{name},{rows},{trial},{}",
                            start.elapsed().as_nanos() / 10
                        );
                    }
                } else if mode == "trace" {
                    #[cfg(not(feature = "rocm"))]
                    // SAFETY: the stream's primary context is current.
                    unsafe {
                        cudarc::driver::sys::cuProfilerStart().result().unwrap();
                    }
                    run();
                    #[cfg(not(feature = "rocm"))]
                    // SAFETY: ends this call's capture range.
                    unsafe {
                        cudarc::driver::sys::cuProfilerStop().result().unwrap();
                    }
                }
            }
            let values = stream.clone_dtoh(&out).unwrap();
            for (input, actual) in x
                .as_chunks::<512>()
                .0
                .iter()
                .zip(values.as_chunks::<512>().0)
            {
                let sum: f32 = input.iter().map(|v| v.exp()).sum();
                for (&x, &v) in input.iter().zip(actual) {
                    let expected = if name == "add" {
                        x + 0.25
                    } else {
                        x.exp() / sum
                    };
                    assert!((v - expected).abs() < 1e-6);
                }
            }
        }
    }
    // SAFETY: a null error pointer is allowed.
    assert_eq!(unsafe { te_gpu_set_device(-1, null_mut()) }, 0);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn duplicate_and_reshaped_outputs() {
    let _selection = CUDA_SELECTION.lock().unwrap();
    // SAFETY: a null error pointer is allowed.
    assert_eq!(unsafe { te_gpu_set_device(0, null_mut()) }, 0);
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let model = load(
        b"(graph (per_row x Float32) (let* ((a (add x x)) (b (mul a x))) (output a b a (reshape x 2))))",
        &[],
    )
    .unwrap();
    let x = stream.clone_htod(&[1f32, 2., 3., 4.]).unwrap();
    let mut out = stream.alloc_zeros::<f32>(16).unwrap();
    for _ in 0..2 {
        {
            let (a, _read) = x.device_ptr(&stream);
            let (b, _write) = out.device_ptr_mut(&stream);
            let input = te_batch {
                descriptor: descriptor(1, &[2]),
                data: a as *const c_void,
                byte_len: 16,
                rows: 2,
                is_constant: 0,
                cache_key: null(),
            };
            let outputs = [0, 16, 32, 48].map(|offset| te_batch_output {
                descriptor: descriptor(1, &[2]),
                data: (b + offset) as *mut c_void,
                byte_len: 16,
                rows: 2,
            });
            // SAFETY: disjoint ranges remain valid through the download.
            let code = with_error(|e| unsafe {
                te_model_execute_on_device(
                    model.0,
                    &input,
                    1,
                    outputs.as_ptr(),
                    4,
                    stream.cu_stream().cast(),
                    e,
                )
            });
            assert_eq!(code, 0);
        }
        assert_eq!(
            stream.clone_dtoh(&out).unwrap(),
            [
                2., 4., 6., 8., 2., 8., 18., 32., 2., 4., 6., 8., 1., 2., 3., 4.
            ]
        );
        assert_eq!(stream.clone_dtoh(&x).unwrap(), [1., 2., 3., 4.]);
    }
    // SAFETY: a null error pointer is allowed.
    assert_eq!(unsafe { te_gpu_set_device(-1, null_mut()) }, 0);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn double_shared_input_on_device() {
    let _selection = CUDA_SELECTION.lock().unwrap();
    // SAFETY: a null error pointer is allowed.
    assert_eq!(unsafe { te_gpu_set_device(0, null_mut()) }, 0);
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let bias = [1e-12f64, -1e-12];
    let model = load(
        b"(graph (shared b Float64 (2)) (per_row x Float64) (output (add x b)))",
        &[te_shared {
            descriptor: descriptor(2, &[2]),
            data: bias.as_ptr().cast(),
            byte_len: 16,
        }],
    )
    .unwrap();
    let x = stream.clone_htod(&[1f64, 2., 3., 4.]).unwrap();
    let mut out = stream.alloc_zeros::<f64>(4).unwrap();
    {
        let (a, _read) = x.device_ptr(&stream);
        let (b, _write) = out.device_ptr_mut(&stream);
        let input = te_batch {
            descriptor: descriptor(2, &[2]),
            data: a as *const c_void,
            byte_len: 32,
            rows: 2,
            is_constant: 0,
            cache_key: null(),
        };
        let output = te_batch_output {
            descriptor: descriptor(2, &[2]),
            data: b as *mut c_void,
            byte_len: 32,
            rows: 2,
        };
        // SAFETY: disjoint ranges remain valid through the download.
        let code = with_error(|e| unsafe {
            te_model_execute_on_device(model.0, &input, 1, &output, 1, stream.cu_stream().cast(), e)
        });
        assert_eq!(code, 0);
    }
    assert_eq!(
        stream.clone_dtoh(&out).unwrap(),
        [1. + bias[0], 2. + bias[1], 3. + bias[0], 4. + bias[1]]
    );
    // SAFETY: a null error pointer is allowed.
    assert_eq!(unsafe { te_gpu_set_device(-1, null_mut()) }, 0);
}
