//! `rms_norm` and `silu_mul` on the GPU, against the CPU, through graphs of several
//! rows. Needs a CUDA GPU.

#![cfg(target_os = "linux")]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cuda::CachedDevice;
use tensor_engine_ir::{Cardinality, Graph, GraphBuilder, ShapeConstraint, TensorType};
use tensor_engine_runtime::execute_with;

const TOKENS: usize = 5;
const WIDTH: usize = 37;
const ROWS: usize = 3;

fn values(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|i| (((i * 7919 + seed * 104729) % 2001) as f32 - 1000.0) / 500.0)
        .collect()
}

fn per_row(dtype: DType) -> TensorType {
    TensorType {
        dtype,
        shape: ShapeConstraint::Unknown,
    }
}

fn rms_graph() -> Graph {
    let mut b = GraphBuilder::new();
    let x = b.input(per_row(DType::Float32), Cardinality::PerRow);
    let weight = b.input(
        TensorType {
            dtype: DType::Float32,
            shape: ShapeConstraint::Fixed(vec![WIDTH]),
        },
        Cardinality::Shared,
    );
    let y = b.rms_norm(x, weight, 1e-6).unwrap();
    b.finish([y]).unwrap()
}

const HEADS: usize = 2;
const HEAD: usize = 8;

fn rope_graph() -> Graph {
    let mut b = GraphBuilder::new();
    let x = b.input(per_row(DType::Float32), Cardinality::PerRow);
    let table = |b: &mut GraphBuilder| {
        b.input(
            TensorType {
                dtype: DType::Float32,
                shape: ShapeConstraint::Fixed(vec![TOKENS, HEAD / 2, 1]),
            },
            Cardinality::Shared,
        )
    };
    let cos = table(&mut b);
    let sin = table(&mut b);
    let y = b.rope(x, cos, sin).unwrap();
    b.finish([y]).unwrap()
}

const KV_HEADS: usize = 2;
const GROUPS: usize = 2;
const ATT_HEAD: usize = 8;
const LENS: [usize; 2] = [3, 4];

fn attention_graph() -> Graph {
    let mut b = GraphBuilder::new();
    let query = b.input(per_row(DType::Float32), Cardinality::PerRow);
    let mask = b.input(
        TensorType {
            dtype: DType::Float32,
            shape: ShapeConstraint::Fixed(vec![TOKENS, LENS.iter().sum()]),
        },
        Cardinality::Shared,
    );
    let mut blocks = Vec::new();
    for _ in LENS {
        let keys = b.input(per_row(DType::Float32), Cardinality::PerRow);
        let values = b.input(per_row(DType::Float32), Cardinality::PerRow);
        blocks.push((keys, values));
    }
    let out = b.attention(query, mask, blocks).unwrap();
    b.finish([out]).unwrap()
}

fn silu_graph() -> Graph {
    let mut b = GraphBuilder::new();
    let gate = b.input(per_row(DType::Float32), Cardinality::PerRow);
    let up = b.input(per_row(DType::Float32), Cardinality::PerRow);
    let y = b.silu_mul(gate, up).unwrap();
    b.finish([y]).unwrap()
}

/// Runs `graph` on the GPU and on the CPU, and checks the outputs agree.
fn check(graph: &Graph, data: &[&[f32]], shapes: &[(&[usize], bool)]) -> Vec<f32> {
    let inputs: Vec<TensorBatch<'_>> = data
        .iter()
        .zip(shapes)
        .map(|(values, &(shape, constant))| TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, shape),
            data: BufferView::from_slice(values),
            rows: ROWS,
            is_constant: constant,
        })
        .collect();
    let types: Vec<_> = inputs.iter().map(|b| b.descriptor.clone()).collect();
    // Each constant has its own key, so that the device keeps each one apart.
    let keys: Vec<Option<[u8; 16]>> = inputs
        .iter()
        .enumerate()
        .map(|(i, b)| (b.is_constant).then_some([i as u8 + 1; 16]))
        .collect();
    let resolved = graph.resolve(&types).unwrap();
    let out_desc = resolved.output_descriptors()[0].clone();
    let out_len = out_desc.byte_size(ROWS).unwrap() / 4;

    let mut cpu = vec![0.0f32; out_len];
    let mut outputs = [TensorBatchOutput {
        descriptor: out_desc.clone(),
        data: MutableBufferView::from_slice(&mut cpu),
        rows: ROWS,
    }];
    execute_with(&resolved, &inputs, &keys, &mut outputs, None).unwrap();
    drop(outputs);

    let mut device = CachedDevice::new().unwrap();
    let mut gpu = vec![0.0f32; out_len];
    let mut outputs = [TensorBatchOutput {
        descriptor: out_desc,
        data: MutableBufferView::from_slice(&mut gpu),
        rows: ROWS,
    }];
    device
        .execute(&resolved, &inputs, &keys, &mut outputs)
        .unwrap();
    drop(outputs);

    for (i, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
        assert!(
            (g - c).abs() <= 1e-5 * c.abs().max(1.0),
            "element {i}: gpu {g}, cpu {c}"
        );
    }
    cpu
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn rms_norm_matches_the_cpu() {
    let x = values(ROWS * TOKENS * WIDTH, 1);
    let weight = values(WIDTH, 2);
    let cpu = check(
        &rms_graph(),
        &[&x, &weight],
        &[(&[TOKENS, WIDTH], false), (&[WIDTH], true)],
    );
    // The CPU result against the formula, in f64.
    for (line, out) in x.chunks_exact(WIDTH).zip(cpu.chunks_exact(WIDTH)) {
        let mean: f64 = line.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / WIDTH as f64;
        let scale = 1.0 / (mean + 1e-6).sqrt();
        for (j, (&v, &o)) in line.iter().zip(out).enumerate() {
            let expected = v as f64 * scale * weight[j] as f64;
            assert!((o as f64 - expected).abs() <= 1e-4 * expected.abs().max(1.0));
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn silu_mul_matches_the_cpu() {
    let gate = values(ROWS * TOKENS * WIDTH, 3);
    let up = values(ROWS * TOKENS * WIDTH, 4);
    let cpu = check(
        &silu_graph(),
        &[&gate, &up],
        &[(&[TOKENS, WIDTH], false), (&[TOKENS, WIDTH], false)],
    );
    for (i, &o) in cpu.iter().enumerate() {
        let g = gate[i] as f64;
        let expected = g / (1.0 + (-g).exp()) * up[i] as f64;
        assert!((o as f64 - expected).abs() <= 1e-5 * expected.abs().max(1.0));
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn text_form_round_trips() {
    for graph in [rms_graph(), silu_graph()] {
        let text = graph.to_string();
        let parsed: Graph = text.parse().unwrap();
        assert_eq!(parsed.to_string(), text);
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn rope_matches_the_cpu() {
    // Rows of [heads, tokens, head], with angles shared by all rows.
    let x = values(ROWS * HEADS * TOKENS * HEAD, 5);
    let angles: Vec<f32> = values(TOKENS * HEAD / 2, 6)
        .iter()
        .map(|v| v * 3.0)
        .collect();
    let cos: Vec<f32> = angles.iter().map(|a| a.cos()).collect();
    let sin: Vec<f32> = angles.iter().map(|a| a.sin()).collect();
    let cpu = check(
        &rope_graph(),
        &[&x, &cos, &sin],
        &[
            (&[HEADS, TOKENS, HEAD], false),
            (&[TOKENS, HEAD / 2, 1], true),
            (&[TOKENS, HEAD / 2, 1], true),
        ],
    );
    // The pairs of one token, against the formula.
    for (p, pair) in x.chunks_exact(2).enumerate() {
        let (i, t) = (p % (HEAD / 2), (p / (HEAD / 2)) % TOKENS);
        let (c, s) = (
            cos[t * (HEAD / 2) + i] as f64,
            sin[t * (HEAD / 2) + i] as f64,
        );
        let (a, b) = (pair[0] as f64, pair[1] as f64);
        let expected = [a * c - b * s, b * c + a * s];
        for (k, &e) in expected.iter().enumerate() {
            assert!((cpu[2 * p + k] as f64 - e).abs() <= 1e-5 * e.abs().max(1.0));
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn attention_matches_the_cpu() {
    let positions: usize = LENS.iter().sum();
    let query = values(ROWS * KV_HEADS * GROUPS * TOKENS * ATT_HEAD, 7);
    let mask: Vec<f32> = (0..TOKENS)
        .flat_map(|t| (0..positions).map(move |p| if p <= t + 2 { 0.0 } else { f32::NEG_INFINITY }))
        .collect();
    let keys: Vec<Vec<f32>> = LENS
        .iter()
        .enumerate()
        .map(|(b, &len)| values(ROWS * KV_HEADS * len * ATT_HEAD, 8 + b))
        .collect();
    let vals: Vec<Vec<f32>> = LENS
        .iter()
        .enumerate()
        .map(|(b, &len)| values(ROWS * KV_HEADS * len * ATT_HEAD, 20 + b))
        .collect();
    let mut data: Vec<&[f32]> = vec![&query, &mask];
    let mut shapes: Vec<(Vec<usize>, bool)> = vec![
        (vec![KV_HEADS, GROUPS, TOKENS, ATT_HEAD], false),
        (vec![TOKENS, positions], true),
    ];
    for (b, &len) in LENS.iter().enumerate() {
        data.push(&keys[b]);
        shapes.push((vec![KV_HEADS, len, ATT_HEAD], false));
        data.push(&vals[b]);
        shapes.push((vec![KV_HEADS, len, ATT_HEAD], false));
    }
    let shape_refs: Vec<(&[usize], bool)> =
        shapes.iter().map(|(s, c)| (s.as_slice(), *c)).collect();
    let cpu = check(&attention_graph(), &data, &shape_refs);

    // Against the formula, for each row and each line of the query.
    let lines = KV_HEADS * GROUPS * TOKENS;
    for r in 0..ROWS {
        for line in 0..lines {
            let (h, t) = (line / (GROUPS * TOKENS), line % TOKENS);
            let q = &query[(r * lines + line) * ATT_HEAD..][..ATT_HEAD];
            let mut scores = Vec::new();
            for (b, &len) in LENS.iter().enumerate() {
                for j in 0..len {
                    let k = &keys[b][((r * KV_HEADS + h) * len + j) * ATT_HEAD..][..ATT_HEAD];
                    let dot: f64 = q.iter().zip(k).map(|(&x, &y)| x as f64 * y as f64).sum();
                    scores.push(dot + mask[t * positions + scores.len()] as f64);
                }
            }
            let big = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - big).exp()).collect();
            let total: f64 = weights.iter().sum();
            let mut expected = vec![0.0f64; ATT_HEAD];
            let mut at = 0;
            for (b, &len) in LENS.iter().enumerate() {
                for j in 0..len {
                    let v = &vals[b][((r * KV_HEADS + h) * len + j) * ATT_HEAD..][..ATT_HEAD];
                    for d in 0..ATT_HEAD {
                        expected[d] += weights[at] / total * v[d] as f64;
                    }
                    at += 1;
                }
            }
            for d in 0..ATT_HEAD {
                let got = cpu[(r * lines + line) * ATT_HEAD + d] as f64;
                assert!((got - expected[d]).abs() <= 1e-4 * expected[d].abs().max(1.0));
            }
        }
    }
}
