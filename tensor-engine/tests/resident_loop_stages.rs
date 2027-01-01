//! Check sampled, loop-carried state after batching independent projections.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]

use std::sync::Arc;
use tensor_engine_core::{BufferView, DType, MutableBufferView, TensorBatch, TensorDescriptor};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device as Gpu;
use tensor_engine_ir::Program;
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device as Gpu;
use tensor_engine_runtime::{Device, EvictionPolicy, ResidentPipeline};

const K: usize = 128;

fn program(stop: &str) -> Program {
    format!(
        "(graph (shared w Float32 ({K} {K})) (per_row x Float32) (per_row z Float32)
          (loop 8 ((tail x) (s z))
            (let* ((p (matmul (slice tail 0 0 1) w)) (sum (add s p)))
              (next (slice tail 0 1 (sub (size tail 0) 1)) sum)
              {stop}
              (collect (every 3 last) sum p))))"
    )
    .parse()
    .unwrap()
}

#[test]
#[ignore = "requires a CUDA or Metal GPU"]
#[allow(clippy::arc_with_non_send_sync)]
fn sliding_prefixes_rebind_and_preserve_samples() {
    let p = program("");
    let mut dev = Gpu::new().unwrap();
    let mut upload =
        |v: &[f32]| Arc::new(Device::upload(&mut dev, BufferView::from_slice(v)).unwrap());
    let mut w = vec![0f32; K * K];
    for i in 0..K {
        w[i * K + i] = 2.;
    }
    let w = upload(&w);
    let x = upload(
        &(0..9 * K)
            .map(|i| (i / K + 1 + i % K) as f32)
            .collect::<Vec<_>>(),
    );
    let seeds = [0usize, 37].map(|seed| (seed, upload(&[seed as f32; K])));
    let inputs = [[K, K], [9, K], [1, K], [9, K], [1, K]]
        .into_iter()
        .enumerate()
        .map(|(i, shape)| TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, shape),
            data: BufferView::from_slice(&[] as &[f32]),
            rows: 1,
            is_constant: i == 0,
        })
        .collect::<Vec<_>>();
    let mut pipe = ResidentPipeline::new(dev, 64 << 20, EvictionPolicy::Lru, 10)
        .with_fusion()
        .with_batch_stages();
    let mut times = [vec![], vec![]];
    for round in 0..13 {
        for j in 0..2 {
            let mode = (j + round) % 2;
            let (seed, z) = seeds[round % 2].clone();
            let buffers = [w.clone(), x.clone(), z.clone(), x.clone(), z].map(Some);
            let hits = pipe.batch_stats().hits;
            // The control submits eight separate graphs on one ordered queue.
            // Construct each step before timing and keep one cache slot per graph.
            let graphs: Vec<tensor_engine_ir::Graph> = (0..if mode == 0 { 8 } else { 0 })
                .map(|t| {
                    format!(
            "(graph (shared w Float32 ({K} {K})) (per_row x Float32) (per_row z Float32)
              (let* ((p (matmul (slice x 0 {t} 1) w))) (output (add z p) p)))"
        )
                    .parse()
                    .unwrap()
                })
                .collect();
            let begin = std::time::Instant::now();
            let outputs = if mode == 0 {
                let mut state = buffers[2].clone();
                let mut sampled = Vec::new();
                for (i, g) in graphs.into_iter().enumerate() {
                    let args = [buffers[0].clone(), buffers[1].clone(), state];
                    let out = pipe
                        .submit(i as u64, g, &inputs[..3], &args, &[], 1, 4 << 20)
                        .unwrap();
                    state = Some(out.buffers[0].clone());
                    if matches!(i, 2 | 5 | 7) {
                        sampled.extend(out.buffers)
                    }
                }
                sampled
            } else {
                pipe.try_submit_loop(9, &p, &inputs, &buffers, 1, 4 << 20)
                    .unwrap()
                    .expect("bounded loop should batch")
                    .buffers
            };
            pipe.finish().unwrap();
            if round >= 2 {
                times[mode].push(begin.elapsed().as_nanos());
            }
            if mode == 1 {
                assert_eq!(pipe.batch_stats().products_saved, 7);
                if round > 0 {
                    assert!(pipe.batch_stats().hits > hits);
                }
            }
            assert_eq!(outputs.len(), 6);
            for (tick, pair) in [3usize, 6, 8].into_iter().zip(outputs.as_chunks::<2>().0) {
                for (i, buf) in pair.iter().enumerate() {
                    let mut result = [f32::NAN; K];
                    pipe.download_output(buf, &mut MutableBufferView::from_slice(&mut result))
                        .unwrap();
                    for (col, actual) in result.into_iter().enumerate() {
                        let expected = if i == 0 {
                            seed + tick * (tick + 1) + 2 * tick * col
                        } else {
                            2 * (tick + col)
                        };
                        assert_eq!(
                            actual, expected as f32,
                            "step {tick}, sample {i}, column {col}"
                        );
                    }
                }
            }
            // A different loop at the same model ID must not inherit the cached expansion.
            if round == 12 && mode == 1 {
                let conditional = program("(until (top_k_indices (reshape p _) 1))");
                assert!(
                    pipe.try_submit_loop(9, &conditional, &inputs, &buffers, 1, 4 << 20)
                        .unwrap()
                        .is_none()
                );
            }
        }
    }
    let [old, new] = times.map(|mut t| {
        t.sort_unstable();
        t[t.len() / 2]
    });
    println!("loop,8,{K},{old},{new}");
}
