//! Compare an ordered scan and chained one-step submissions on the shared CUDA and ROCm backend.
#![cfg(all(target_os = "linux", any(feature = "cuda", feature = "rocm")))]

use backend::{Device, GraphBuffer, RankOneScan};
use std::time::Instant;
use tensor_engine_core::{BufferView, ErrorCode, MutableBufferView};
#[cfg(feature = "cuda")]
use tensor_engine_cuda as backend;
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
use tensor_engine_rocm as backend;
use tensor_engine_runtime::Device as Backend;

type Inputs = [Vec<f32>; 6];

fn data([t, b, r, c]: [usize; 4]) -> Inputs {
    let mut seed = 35u32;
    let mut values = |n| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as f32 / u32::MAX as f32 - 0.5) / 4.
            })
            .collect()
    };
    [
        values(b * r * c),
        values(t * b * r),
        values(t * b * c),
        values(t * b * r),
        (0..t * b).map(|i| 0.99 - (i % 5) as f32 * 0.01).collect(),
        (0..t * b).map(|i| (i % 7) as f32 / 7.).collect(),
    ]
}

fn reference([t, b, r, c]: [usize; 4], inputs: &Inputs) -> (Vec<f32>, Vec<f32>) {
    let [initial, k, v, q, d, g] = inputs;
    let mut s = initial.clone();
    let mut y = vec![0.; t * b * c];
    for i in 0..t * b {
        let base = i % b * r * c;
        for col in 0..c {
            let mut p = 0.;
            for row in 0..r {
                let w = &mut s[base + row * c + col];
                *w *= d[i];
                p += k[i * r + row] * *w;
            }
            let correction = g[i] * (v[i * c + col] - p);
            for row in 0..r {
                let w = &mut s[base + row * c + col];
                *w += k[i * r + row] * correction;
                y[i * c + col] += q[i * r + row] * *w;
            }
        }
    }
    (s, y)
}

fn upload(dev: &mut Device, x: &[f32]) -> GraphBuffer {
    Backend::upload(dev, BufferView::from_slice(x)).unwrap()
}

fn read(dev: &mut Device, buffer: &GraphBuffer, values: &mut [f32]) {
    dev.download_output(buffer, &mut MutableBufferView::from_slice(values))
        .unwrap();
}

#[test]
#[ignore = "requires CUDA or HIP"]
fn invalid_scan_inputs() {
    let mut dev = Device::new().unwrap();
    let shape = [5, 2, 17, 7];
    let [t, b, r, c] = shape;
    let [s, k, v, q, d, g] = data(shape).each_ref().map(|x| upload(&mut dev, x));
    let op = RankOneScan {
        shape,
        initial: &s,
        key: &k,
        target: &v,
        query: &q,
        decay: &d,
        gain: &g,
    };
    for (shape, code) in [
        ([0, b, r, c], ErrorCode::ShapeMismatch),
        ([t, 0, r, c], ErrorCode::ShapeMismatch),
        ([t, b, 0, c], ErrorCode::ShapeMismatch),
        ([t, b, r, 0], ErrorCode::ShapeMismatch),
        ([t, b, 129, c], ErrorCode::ShapeMismatch),
        ([t, b, r, c + 1], ErrorCode::InvalidBuffer),
        // Explicit scans accept whole tensors only.
        ([t - 1, b, r, c], ErrorCode::InvalidBuffer),
        ([usize::MAX, b, r, c], ErrorCode::SizeOverflow),
    ] {
        let err = dev
            .enqueue_rank_one_scan(RankOneScan { shape, ..op })
            .err()
            .unwrap();
        assert_eq!(err.code(), code, "shape {shape:?}");
    }
    let mut other = Device::new().unwrap();
    {
        assert!(!s.is_on(&other));
        let err = other
            .enqueue_rank_one_scan(RankOneScan { ..op })
            .err()
            .unwrap();
        assert_eq!(err.code(), ErrorCode::InvalidBuffer);
    }
    let _output = dev.enqueue_rank_one_scan(op).unwrap();
    dev.finish().unwrap();
}

const WARM: usize = 3;
const TRIALS: usize = 11;

fn check(dev: &mut Device, shape: [usize; 4], measure: bool) {
    let [t, b, r, c] = shape;
    let data = data(shape);
    let (expected_state, expected_projections) = reference(shape, &data);
    let state_size = b * r * c;
    let initial = upload(dev, &data[0]);
    let mut baseline = None;
    for chained in [true, false] {
        let calls = if chained { t } else { 1 };
        let steps = t / calls;
        // Disjoint inputs are preloaded for the current variant only. No
        // device slicing or per-step uploads enter the timing interval.
        let pieces: Vec<[GraphBuffer; 5]> = (0..calls)
            .map(|i| {
                std::array::from_fn(|j| {
                    let x = &data[j + 1];
                    let len = x.len() / calls;
                    upload(dev, &x[i * len..(i + 1) * len])
                })
            })
            .collect();
        dev.finish().unwrap();
        let mut times = Vec::with_capacity(TRIALS);
        let mut error = 0f32;
        let runs = if measure { WARM + TRIALS } else { 2 };
        for trial in 0..runs {
            let mut state = None;
            let mut projections = Vec::with_capacity(calls);
            let start = Instant::now();
            for [key, target, query, decay, gain] in &pieces {
                let (next, y) = dev
                    .enqueue_rank_one_scan(RankOneScan {
                        shape: [steps, b, r, c],
                        initial: state.as_ref().unwrap_or(&initial),
                        key,
                        target,
                        query,
                        decay,
                        gain,
                    })
                    .unwrap();
                state = Some(next);
                projections.push(y);
            }
            dev.finish().unwrap();
            if trial >= WARM {
                times.push(start.elapsed().as_nanos());
            }
            if measure && trial + 1 < runs {
                continue;
            }
            let mut s = vec![f32::NAN; state_size];
            read(dev, &state.unwrap(), &mut s);
            let mut y = vec![f32::NAN; t * b * c];
            for (buffer, dst) in projections.iter().zip(y.chunks_exact_mut(steps * b * c)) {
                read(dev, buffer, dst);
            }
            for (i, (&value, &expected)) in s
                .iter()
                .chain(&y)
                .zip(expected_state.iter().chain(&expected_projections))
                .enumerate()
            {
                let delta = (value - expected).abs();
                assert!(
                    delta < 2e-6,
                    "shape={shape:?} chained={chained} element {i} got {value}, expected {expected}"
                );
                error = error.max(delta);
            }
            let bits: Vec<_> = s.iter().chain(&y).map(|v| v.to_bits()).collect();
            if let Some(previous) = &baseline {
                assert!(
                    &bits == previous,
                    "state or projection mismatch at {shape:?}"
                );
            } else {
                baseline = Some(bits);
            }
        }
        let mut unchanged = vec![f32::NAN; state_size];
        read(dev, &initial, &mut unchanged);
        assert_eq!(unchanged, data[0]);
        if measure {
            // Logical live payload at the final enqueue. Both variants
            // retain the immutable initial state and every projection.
            // On a chain, the prior state still lives alongside its successor.
            let inputs: usize = data.iter().map(Vec::len).sum();
            let peak =
                (inputs + t * b * c + state_size * (1 + usize::from(calls > 1))) * size_of::<f32>();
            let variant = if chained { "chained" } else { "scan" };
            times.sort_unstable();
            println!(
                "scan,{t},{b},{r},{c},{variant},{calls},{peak},{error},{}",
                times[TRIALS / 2]
            );
        }
    }
}

#[test]
#[ignore = "requires CUDA or HIP"]
fn ordered_scan_matches_reference_and_restarts() {
    let gpu = &mut Device::new().unwrap();
    for shape in [
        [1, 1, 1, 1],
        [5, 2, 17, 7],
        [13, 3, 33, 17],
        [3, 1, 96, 4],
        [8, 2, 128, 31],
        [5, 3, 128, 24],
    ] {
        check(gpu, shape, false);
    }
}

/// Nsight order per length: chained then scan, each with three warm and
/// eleven timed forwards, T or one enqueue per forward. One finish per
/// forward. Readback follows the last trial and is outside the timer.
#[test]
#[ignore = "resident CUDA or HIP rank-one scan microbenchmark"]
fn measure() {
    let gpu = &mut Device::new().unwrap();
    println!(
        "case,steps,batch,rows,columns,variant,enqueues,logical_peak_bytes,max_cpu_error,median_ns"
    );
    for t in [1, 8, 32, 128] {
        check(gpu, [t, 8, 128, 128], true);
    }
}
