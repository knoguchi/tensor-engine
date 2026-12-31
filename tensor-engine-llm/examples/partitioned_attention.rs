//! Compare full and independently resident CUDA KV caches at identical precision.
#[cfg(not(all(target_os = "linux", feature = "cuda")))]
fn main() {}

#[cfg(all(target_os = "linux", feature = "cuda"))]
use tensor_engine_llm::{AttentionShape, KvShard, PartitionedAttention};

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tensor_engine_core::ErrorCode;
    use tensor_engine_runtime::DeviceBudgets;
    println!(
        "tokens,parts,width,kv_heads,mask,full_us,split_us,full_peak,split_peak,partial_bytes,max_abs,relative_l2,full_cpu_max,split_cpu_max"
    );
    let mut seed = 17u32;
    let mut data = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / 8388608. - 1.
            })
            .collect::<Vec<_>>()
    };
    let heads = 8;
    for (width, kv_heads, lens) in [
        (32, 1, vec![0, 0]),
        (64, 2, vec![0, 1, 0]),
        (32, 8, vec![1, 29, 2, 33]),
        (64, 2, vec![64, 64]),
        (128, 4, vec![1, 31, 0, 225]),
        (256, 2, vec![513, 2, 509]),
        (64, 4, vec![1, 255, 768, 3072]),
        (64, 2, vec![128; 32]),
    ] {
        let tokens = lens.iter().sum::<usize>();
        let shape = AttentionShape {
            heads,
            kv_heads,
            width,
            scale: 1. / (width as f32).sqrt(),
        };
        let stride = kv_heads * width;
        let k = data(tokens * stride);
        let v = data(tokens * stride);
        let rows = 4;
        let q = data(rows * heads * width);
        let budgets = || DeviceBudgets::new(&[(0, 128 << 20)]).unwrap();
        let a = budgets();
        let b = budgets();
        let mut full = PartitionedAttention::new(
            shape,
            &[KvShard {
                ordinal: 0,
                keys: &k,
                values: &v,
            }],
            &a,
        )?;
        let mut offset = 0;
        let shards = lens
            .iter()
            .map(|&n| {
                let start = offset;
                offset += n * stride;
                KvShard {
                    ordinal: 0,
                    keys: &k[start..offset],
                    values: &v[start..offset],
                }
            })
            .collect::<Vec<_>>();
        let mut split = PartitionedAttention::new(shape, &shards, &b)?;
        let resident = b.usage(0)?.reserved;
        let mask = vec![1; tokens * rows];
        let mut checks = 0;
        let cancelled = split.run_cancellable(&q, &mask, || {
            checks += 1;
            checks == 3
        });
        assert_eq!(cancelled.unwrap_err().code(), ErrorCode::Cancelled);
        assert_eq!(b.usage(0)?.reserved, resident);
        let blocker = b.reserve(&[(0, (128 << 20) - resident)])?;
        assert_eq!(
            split.run(&q, &mask).unwrap_err().code(),
            ErrorCode::ResourceExhausted
        );
        drop(blocker);
        let retried = split.run(&q, &mask)?;
        // Use a fresh pool for peak measurements after the synthetic blocker.
        drop(split);
        assert_eq!(b.usage(0)?.reserved, 0);
        let b = budgets();
        let mut split = PartitionedAttention::new(shape, &shards, &b)?;
        for mode in ["all", "causal", "holes", "tail", "masked"] {
            let mask: Vec<u8> = (0..rows * tokens)
                .map(|i| {
                    let (r, t) = (i / tokens, i % tokens);
                    u8::from(match mode {
                        "all" => true,
                        "causal" => t < tokens * (r + 1) / rows,
                        "holes" => r != 0 && (t + 3 * r) % 7 < 2,
                        "tail" => t + 1 == tokens,
                        _ => false,
                    })
                })
                .collect();
            let (ref_out, full_us) = timed(&mut full, &q, &mask)?;
            let (out, split_us) = timed(&mut split, &q, &mask)?;
            if mode == "all" {
                assert_eq!(out, retried);
            }
            let cpu = reference(shape, &q, &k, &v, &mask);
            let mut err = 0.;
            let mut norm = 0.;
            let mut maxima = [0f32; 3];
            for (i, ((&x, &y), &z)) in ref_out.iter().zip(&out).zip(&cpu).enumerate() {
                assert!(x.is_finite() && y.is_finite() && z.is_finite());
                let r = i / (width * heads);
                if mask[r * tokens..(r + 1) * tokens].iter().all(|&b| b == 0) {
                    assert_eq!((x, y), (0., 0.));
                }
                err += f64::from(x - y).powi(2);
                norm += f64::from(x).powi(2);
                for (m, d) in maxima.iter_mut().zip([x - y, x - z, y - z]) {
                    *m = m.max(d.abs());
                }
            }
            assert!(maxima.iter().all(|&m| m < 2e-5), "{maxima:?}");
            let rel = if norm == 0. { 0. } else { (err / norm).sqrt() };
            println!(
                "{tokens},{},{width},{kv_heads},{mode},{full_us:.2},{split_us:.2},{},{},{},{:e},{rel:e},{:e},{:e}",
                lens.len(),
                a.usage(0)?.peak,
                b.usage(0)?.peak,
                split.partial_bytes_per_token(),
                maxima[0],
                maxima[1],
                maxima[2]
            );
        }
        drop((full, split));
        assert_eq!((a.usage(0)?.reserved, b.usage(0)?.reserved), (0, 0));
    }
    fn timed(
        plan: &mut PartitionedAttention,
        q: &[f32],
        mask: &[u8],
    ) -> Result<(Vec<f32>, f64), tensor_engine_core::TensorError> {
        let first = plan.run(q, mask)?;
        let mut samples = Vec::new();
        for _ in 0..7 {
            let start = Instant::now();
            let result = plan.run(q, mask)?;
            samples.push(start.elapsed());
            assert_eq!(first, result);
        }
        samples.sort_unstable();
        Ok((first, samples[3].as_secs_f64() * 1e6))
    }
    Ok(())
}

// Independent two-pass CPU oracle with the same Float32 inputs and arithmetic.
#[cfg(all(target_os = "linux", feature = "cuda"))]
fn reference(shape: AttentionShape, q: &[f32], k: &[f32], v: &[f32], mask: &[u8]) -> Vec<f32> {
    let AttentionShape {
        heads,
        kv_heads,
        width,
        scale,
    } = shape;
    let stride = kv_heads * width;
    let tokens = k.len() / stride;
    let mut output = vec![0.; q.len()];
    for (i, (x, y)) in q
        .chunks_exact(width)
        .zip(output.chunks_exact_mut(width))
        .enumerate()
    {
        let col = (i % heads) / (heads / kv_heads) * width;
        let scores: Vec<_> = (0..tokens)
            .filter(|&t| mask[i / heads * tokens + t] != 0)
            .map(|t| {
                let start = t * stride + col;
                let dot = x
                    .iter()
                    .zip(&k[start..start + width])
                    .fold(0f32, |acc, (&a, &b)| a.mul_add(b, acc));
                (start, dot * scale)
            })
            .collect();
        if scores.is_empty() {
            continue;
        }
        let max = scores.iter().map(|s| s.1).fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.;
        for (start, score) in scores {
            let weight = (score - max).exp();
            sum += weight;
            for (dst, &value) in y.iter_mut().zip(&v[start..start + width]) {
                *dst = weight.mul_add(value, *dst);
            }
        }
        for dst in y {
            *dst /= sum;
        }
    }
    output
}

#[cfg(all(test, target_os = "linux", feature = "cuda"))]
#[test]
#[ignore = "requires CUDA"]
fn compare_shards() {
    main().unwrap();
}
