//! `Node::SoftmaxWeightedSum` on the GPU, against the CPU runtime, and its text
//! form. Needs a CUDA GPU.

#![cfg(target_os = "linux")]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cuda::CachedDevice;
use tensor_engine_ir::{Cardinality, Graph, GraphBuilder, ShapeConstraint, TensorType};

const ROWS: usize = 3;
const C: usize = 5;
const SIZES: [usize; 3] = [1024, 300, 40];

fn declared() -> TensorType {
    TensorType {
        dtype: DType::Float32,
        shape: ShapeConstraint::Unknown,
    }
}

fn pattern(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|i| (((i * 7919 + seed * 104729) % 2001) as f32 - 1000.0) / 1000.0)
        .collect()
}

/// Graph with one `(scores, values)` pair per block. Values are shared when `shared_values` is set.
fn graph(shared_values: bool) -> Graph {
    let mut b = GraphBuilder::new();
    let mut blocks = Vec::new();
    for _ in SIZES {
        let scores = b.input(declared(), Cardinality::PerRow);
        let values = b.input(
            declared(),
            if shared_values {
                Cardinality::Shared
            } else {
                Cardinality::PerRow
            },
        );
        blocks.push((scores, values));
    }
    let out = b.softmax_weighted_sum(blocks).unwrap();
    b.finish([out]).unwrap()
}

/// The inputs of `graph`, in order, with their data kept alive by the caller.
fn inputs<'a>(
    scores: &'a [Vec<f32>],
    values: &'a [Vec<f32>],
    shared_values: bool,
) -> Vec<TensorBatch<'a>> {
    let mut out = Vec::new();
    for (i, &n) in SIZES.iter().enumerate() {
        out.push(TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [n]),
            data: BufferView::from_slice(&scores[i]),
            rows: ROWS,
            is_constant: false,
        });
        out.push(TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [n, C]),
            data: BufferView::from_slice(&values[i]),
            rows: ROWS,
            is_constant: shared_values,
        });
    }
    out
}

/// Expected output per row: the softmax over all scores of the row, weighted into the values.
fn reference(scores: &[Vec<f32>], values: &[Vec<f32>], shared_values: bool) -> Vec<f32> {
    let mut out = Vec::new();
    for row in 0..ROWS {
        let mut all_scores = Vec::new();
        let mut all_rows = Vec::new();
        for (i, &n) in SIZES.iter().enumerate() {
            let s = &scores[i][row * n..(row + 1) * n];
            let v_row = if shared_values { 0 } else { row };
            let v = &values[i][v_row * n * C..(v_row + 1) * n * C];
            all_scores.extend(s.iter().map(|&x| x as f64));
            all_rows.extend(v.iter().map(|&x| x as f64));
        }
        let big = all_scores.iter().cloned().fold(f64::MIN, f64::max);
        let weights: Vec<f64> = all_scores.iter().map(|s| (s - big).exp()).collect();
        let total: f64 = weights.iter().sum();
        for j in 0..C {
            let acc: f64 = weights
                .iter()
                .enumerate()
                .map(|(i, w)| w * all_rows[i * C + j])
                .sum();
            out.push((acc / total) as f32);
        }
    }
    out
}

fn run(graph: &Graph, inputs: &[TensorBatch<'_>], gpu: Option<&mut CachedDevice>) -> Vec<f32> {
    let types: Vec<_> = inputs.iter().map(|b| b.descriptor.clone()).collect();
    let resolved = graph.resolve(&types).unwrap();
    let mut buf = vec![f32::NAN; ROWS * C];
    {
        let descriptor = resolved.output_descriptors()[0].clone();
        let mut outputs = vec![TensorBatchOutput {
            descriptor,
            data: MutableBufferView::from_slice(&mut buf),
            rows: ROWS,
        }];
        match gpu {
            Some(device) => device
                .execute(&resolved, inputs, &[], &mut outputs)
                .unwrap(),
            None => tensor_engine_runtime::execute_with(&resolved, inputs, &[], &mut outputs, None)
                .unwrap(),
        }
    }
    buf
}

fn assert_close(got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len());
    for (i, (g, e)) in got.iter().zip(expected).enumerate() {
        assert!((g - e).abs() < 1e-4, "element {i}: {g} vs {e}");
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn per_row_blocks_match_the_cpu_and_the_reference() {
    for shared_values in [false, true] {
        let g = graph(shared_values);
        let scores: Vec<Vec<f32>> = SIZES
            .iter()
            .enumerate()
            .map(|(i, &n)| pattern(ROWS * n, i + 1))
            .collect();
        let values: Vec<Vec<f32>> = SIZES
            .iter()
            .enumerate()
            .map(|(i, &n)| pattern(if shared_values { n * C } else { ROWS * n * C }, i + 7))
            .collect();
        let ins = inputs(&scores, &values, shared_values);
        let expected = reference(&scores, &values, shared_values);
        let cpu = run(&g, &ins, None);
        assert_close(&cpu, &expected);
        let mut device = CachedDevice::with_ordinal(0).unwrap();
        let gpu = run(&g, &ins, Some(&mut device));
        assert_close(&gpu, &expected);
    }
}

#[test]
fn text_form_round_trips() {
    let g = graph(false);
    let text = g.to_string();
    assert!(text.contains("softmax_weighted_sum"), "{text}");
    let parsed: Graph = text.parse().unwrap();
    assert_eq!(parsed.to_string(), text);
}

/// Two blocks whose values are shared constants, each with a cache key, so
/// that the device keeps them in its cache.
fn cached_graph() -> Graph {
    let mut b = GraphBuilder::new();
    let mut blocks = Vec::new();
    for _ in 0..2 {
        let scores = b.input(declared(), Cardinality::PerRow);
        let values = b.input(declared(), Cardinality::Shared);
        blocks.push((scores, values));
    }
    let out = b.softmax_weighted_sum(blocks).unwrap();
    b.finish([out]).unwrap()
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn evicting_cached_constants_does_not_change_the_result() {
    const SIZE: usize = 600;
    const BLOCKS: usize = 2;
    let graph = cached_graph();
    let block_bytes = SIZE * C * 4;
    let limit = block_bytes + block_bytes / 2; // one cached block fits, two never do.
    let mut capped = CachedDevice::with_limit(0, limit).unwrap();
    let mut free = CachedDevice::with_ordinal(0).unwrap();

    let scores: Vec<Vec<f32>> = (0..BLOCKS).map(|i| pattern(ROWS * SIZE, i + 3)).collect();
    // Two sets of constant values. Each round uses one set, so the cache must
    // drop the other set's blocks to make room.
    let sets: Vec<Vec<Vec<f32>>> = (0..2)
        .map(|set| {
            (0..BLOCKS)
                .map(|i| pattern(SIZE * C, 10 * set + i + 1))
                .collect()
        })
        .collect();

    for round in 0..6 {
        let set = &sets[round % 2];
        let inputs: Vec<TensorBatch<'_>> = (0..BLOCKS)
            .flat_map(|i| {
                [
                    TensorBatch {
                        descriptor: TensorDescriptor::new(DType::Float32, [SIZE]),
                        data: BufferView::from_slice(&scores[i]),
                        rows: ROWS,
                        is_constant: false,
                    },
                    TensorBatch {
                        descriptor: TensorDescriptor::new(DType::Float32, [SIZE, C]),
                        data: BufferView::from_slice(&set[i]),
                        rows: ROWS,
                        is_constant: true,
                    },
                ]
            })
            .collect();
        // Keys name the contents: the set and the block.
        let keys: Vec<Option<[u8; 16]>> = (0..BLOCKS)
            .flat_map(|i| {
                let key = [(round % 2 * BLOCKS + i + 1) as u8; 16];
                [None, Some(key)]
            })
            .collect();

        let types: Vec<_> = inputs.iter().map(|b| b.descriptor.clone()).collect();
        let resolved = graph.resolve(&types).unwrap();
        let run_on = |device: &mut CachedDevice| {
            let mut out = vec![f32::NAN; ROWS * C];
            let mut outputs = vec![TensorBatchOutput {
                descriptor: resolved.output_descriptors()[0].clone(),
                data: MutableBufferView::from_slice(&mut out),
                rows: ROWS,
            }];
            device
                .execute(&resolved, &inputs, &keys, &mut outputs)
                .unwrap();
            drop(outputs);
            out
        };
        let got_capped = run_on(&mut capped);
        assert!(
            capped.cached_bytes() <= limit,
            "round {round}: cache over its limit"
        );
        // Two blocks were used and only one fits, so the other was evicted.
        assert_eq!(
            capped.cached_bytes(),
            block_bytes,
            "round {round}: nothing was evicted"
        );
        let got_free = run_on(&mut free);

        let mut expected = Vec::new();
        for row in 0..ROWS {
            let mut all_scores = Vec::new();
            let mut all_rows = Vec::new();
            for i in 0..BLOCKS {
                all_scores.extend(
                    scores[i][row * SIZE..(row + 1) * SIZE]
                        .iter()
                        .map(|&x| x as f64),
                );
                all_rows.extend(set[i].iter().map(|&x| x as f64));
            }
            let big = all_scores.iter().cloned().fold(f64::MIN, f64::max);
            let weights: Vec<f64> = all_scores.iter().map(|s| (s - big).exp()).collect();
            let total: f64 = weights.iter().sum();
            for j in 0..C {
                let acc: f64 = weights
                    .iter()
                    .enumerate()
                    .map(|(i, w)| w * all_rows[i * C + j])
                    .sum();
                expected.push((acc / total) as f32);
            }
        }
        assert_close(&got_capped, &expected);
        assert_close(&got_free, &expected);
    }
}
