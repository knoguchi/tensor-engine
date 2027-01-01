//! Execute a single token using Tensor Engine's F32 operators.
use super::*;
use crate::Op;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::{
    BinaryOp::*, Cardinality, GraphBuilder, ShapeConstraint, TensorType, ValueId,
};

fn input(data: &[f32], shape: impl Into<Vec<usize>>) -> TensorBatch<'_> {
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data: BufferView::from_slice(data),
        rows: 1,
        is_constant: false,
    }
}
fn shared(x: &[f32], width: usize) -> TensorBatch<'_> {
    let mut t = input(x, [x.len() / width, width]);
    t.is_constant = true;
    t
}

#[derive(Hash, PartialEq, Eq)]
enum Block {
    Dynamic,
    Projection,
    Expert(usize),
    SharedExpert,
    Route(usize),
    Norm(usize, u64),
    Gate,
    Delta,
    Attention(usize),
}

#[derive(Default)]
pub struct Executor {
    pub backend: Option<Box<dyn device::Backend>>,
    graphs: std::collections::HashMap<Block, tensor_engine_ir::Graph>,
    slots: std::collections::HashMap<(String, usize), u64>,
}

impl Executor {
    fn slot(&mut self, name: &str, start: usize) -> u64 {
        if self.backend.is_none() {
            return 0;
        }
        let next = self.slots.len() as u64 + 1;
        *self.slots.entry((name.to_owned(), start)).or_insert(next)
    }
    fn run<const N: usize>(
        &mut self,
        block: Block,
        slot: u64,
        args: [TensorBatch<'_>; N],
        build: impl FnOnce(&mut GraphBuilder, [ValueId; N]) -> Result<Vec<ValueId>>,
    ) -> Result<Vec<Vec<f32>>> {
        let graph = match self.graphs.entry(block) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let mut g = GraphBuilder::new();
                let ids = std::array::from_fn(|i| {
                    g.input(
                        TensorType::new(DType::Float32, ShapeConstraint::Unknown),
                        if args[i].is_constant {
                            Cardinality::Shared
                        } else {
                            Cardinality::PerRow
                        },
                    )
                });
                let outputs = build(&mut g, ids)?;
                e.insert(g.finish(outputs)?)
            }
        };
        let resolved = graph.resolve(&args.each_ref().map(|x| x.descriptor.clone()))?;
        let mut data: Vec<_> = resolved
            .output_descriptors()
            .iter()
            .map(|d| vec![0f32; d.shape.iter().product()])
            .collect();
        let mut out: Vec<_> = data
            .iter_mut()
            .zip(resolved.output_descriptors())
            .map(|(v, d)| TensorBatchOutput {
                descriptor: d.clone(),
                rows: 1,
                data: MutableBufferView::from_slice(v),
            })
            .collect();
        if let Some(b) = &mut self.backend {
            b.execute(&resolved, &args, &mut out, slot)?;
        } else {
            tensor_engine_runtime::execute(&resolved, &args, &mut out)?;
        }
        Ok(data)
    }
    pub fn project(
        &mut self,
        w: &[f32],
        x: &[f32],
        weight: Option<(&str, usize)>,
    ) -> Result<Vec<f32>> {
        if x.is_empty() || !w.len().is_multiple_of(x.len()) {
            return Err("invalid projection shape".into());
        }
        let (slot, matrix) = match weight {
            Some((name, start)) => (self.slot(name, start), shared(w, x.len())),
            None => (0, input(w, [w.len() / x.len(), x.len()])),
        };
        let block = if weight.is_some() {
            Block::Projection
        } else {
            Block::Dynamic
        };
        Ok(self
            .run(
                block,
                slot,
                [matrix, input(x, [x.len(), 1])],
                |g, [w, x]| Ok(vec![g.matmul(w, x)?]),
            )?
            .remove(0))
    }

    // Keep intermediate projections and SiLU multiplication in one graph.
    // Only the routed expert's two contiguous ranges are needed on the host.
    pub fn expert(
        &mut self,
        name: &str,
        index: usize,
        x: &[f32],
        pair: &[f32],
        down: &[f32],
    ) -> Result<Vec<f32>> {
        let slot = self.slot(name, index);
        let width = pair.len() / x.len() / 2;
        Ok(self
            .run(
                Block::Expert(width),
                slot,
                [
                    shared(pair, x.len()),
                    shared(down, width),
                    input(x, [x.len(), 1]),
                ],
                |g, [pair, down, x]| {
                    let combined = g.matmul(pair, x)?;
                    let gate = g.slice(combined, 0, 0, width)?;
                    let up = g.slice(combined, 0, width, width)?;
                    let hidden = Op::SiluMul { gate, up }.lower(g)?;
                    Ok(vec![g.matmul(down, hidden)?])
                },
            )?
            .remove(0))
    }
    pub fn shared_expert(
        &mut self,
        name: &str,
        x: &[f32],
        routed: &[f32],
        [gate, up, down, scale]: [&[f32]; 4],
    ) -> Result<Vec<f32>> {
        use tensor_engine_ir::UnaryOp::{Exp, Reciprocal};
        if !gate.len().is_multiple_of(x.len())
            || gate.len() != up.len()
            || gate.len() != down.len()
            || scale.len() != x.len()
        {
            return Err("invalid shared expert shape".into());
        }
        let slot = self.slot(name, 0);
        let h = x.len();
        Ok(self
            .run(
                Block::SharedExpert,
                slot,
                [
                    shared(gate, h),
                    shared(up, h),
                    shared(down, gate.len() / h),
                    shared(scale, h),
                    input(x, [h, 1]),
                    input(routed, [h, 1]),
                ],
                |g, [gate, up, down, scale, x, routed]| {
                    let gate = g.matmul(gate, x)?;
                    let up = g.matmul(up, x)?;
                    let hidden = Op::SiluMul { gate, up }.lower(g)?;
                    let shared = g.matmul(down, hidden)?;
                    let logit = g.matmul(scale, x)?;
                    let neg = crate::ir::scale(g, logit, -1.)?;
                    let exp = g.unary(Exp, neg)?;
                    let one = g.scalar(DType::Float32, 1.)?;
                    let denom = g.binary(Add, one, exp)?;
                    let gain = g.unary(Reciprocal, denom)?;
                    let weighted = g.binary(Mul, shared, gain)?;
                    Ok(vec![g.binary(Add, routed, weighted)?])
                },
            )?
            .remove(0))
    }

    // Only the selected IDs and their probabilities must cross the graph
    // boundary, since those IDs determine which file ranges to read next.
    pub fn route(
        &mut self,
        name: &str,
        w: &[f32],
        x: &[f32],
        k: usize,
    ) -> Result<Vec<(usize, f32)>> {
        let slot = self.slot(name, 0);
        let graph = match self.graphs.entry(Block::Route(k)) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let mut g = GraphBuilder::new();
                let ty = TensorType::new(DType::Float32, ShapeConstraint::Unknown);
                let w = g.input(ty.clone(), Cardinality::Shared);
                let x = g.input(ty, Cardinality::PerRow);
                let logits = g.matmul(w, x)?;
                let row = g.transpose(logits, [1, 0])?;
                let probs = g.softmax(row)?;
                let values = g.top_k_values(probs, k)?;
                let ids = g.top_k_indices(probs, k)?;
                e.insert(g.finish([values, ids])?)
            }
        };
        select(
            graph,
            &[shared(w, x.len()), input(x, [x.len(), 1])],
            k,
            &mut self.backend,
            slot,
        )
    }

    pub fn norm(
        &mut self,
        x: &[f32],
        w: &[f32],
        width: usize,
        eps: f64,
        offset: f32,
    ) -> Result<Vec<f32>> {
        let shape = [x.len() / width, width];
        let weights: Vec<_> = w.iter().map(|a| a + offset).collect();
        Ok(self
            .run(
                Block::Norm(width, eps.to_bits()),
                0,
                [input(x, shape), input(&weights, [w.len() / width, width])],
                |g, [x, weight]| {
                    Ok(vec![
                        Op::RmsNorm {
                            x,
                            weight,
                            width,
                            epsilon: eps,
                        }
                        .lower(g)?,
                    ])
                },
            )?
            .remove(0))
    }
    pub fn swiglu(&mut self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>> {
        Ok(self
            .run(
                Block::Gate,
                0,
                [input(gate, [gate.len()]), input(up, [up.len()])],
                |g, [gate, up]| Ok(vec![Op::SiluMul { gate, up }.lower(g)?]),
            )?
            .remove(0))
    }
}
pub fn top(x: &[f32], k: usize, normalize: bool) -> Result<Vec<(usize, f32)>> {
    let mut g = GraphBuilder::new();
    let id = g.input(
        TensorType::new(DType::Float32, ShapeConstraint::Unknown),
        Cardinality::PerRow,
    );
    let scores = if normalize { g.softmax(id)? } else { id };
    let values = g.top_k_values(scores, k)?;
    let indices = g.top_k_indices(scores, k)?;
    let graph = g.finish([values, indices])?;
    select(&graph, &[input(x, [x.len()])], k, &mut None, 0)
}
fn select(
    graph: &tensor_engine_ir::Graph,
    args: &[TensorBatch<'_>],
    k: usize,
    backend: &mut Option<Box<dyn device::Backend>>,
    slot: u64,
) -> Result<Vec<(usize, f32)>> {
    let resolved = graph.resolve(
        &args
            .iter()
            .map(|t| t.descriptor.clone())
            .collect::<Vec<_>>(),
    )?;
    let mut values = vec![0f32; k];
    let mut ids = vec![0u32; k];
    let [a, b] = resolved.output_descriptors() else {
        unreachable!()
    };
    let mut out = [
        TensorBatchOutput {
            descriptor: a.clone(),
            data: MutableBufferView::from_slice(&mut values),
            rows: 1,
        },
        TensorBatchOutput {
            descriptor: b.clone(),
            data: MutableBufferView::from_slice(&mut ids),
            rows: 1,
        },
    ];
    if let Some(b) = backend {
        b.execute(&resolved, args, &mut out, slot)?
    } else {
        tensor_engine_runtime::execute(&resolved, args, &mut out)?
    }
    Ok(ids
        .into_iter()
        .zip(values)
        .map(|(id, v)| (id as usize, v))
        .collect())
}

// S' = decay*S + k (beta*(v - k^T decay*S)), y = q^T S'.
impl Executor {
    pub fn delta(
        &mut self,
        state: &mut Vec<f32>,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        decay: &[f32],
        beta: &[f32],
    ) -> Result<Vec<f32>> {
        let h = beta.len();
        let d = k.len() / h;
        let n = v.len() / h;
        if state.is_empty() {
            state.resize(h * d * n, 0.)
        }
        let mut out = self.run(
            Block::Delta,
            0,
            [
                input(state, [h, d, n]),
                input(q, [h, 1, d]),
                input(k, [h, d, 1]),
                input(v, [h, 1, n]),
                input(decay, [h, 1, 1]),
                input(beta, [h, 1, 1]),
            ],
            |g, [s, q, k, v, decay, beta]| {
                let s = g.binary(Mul, s, decay)?;
                let kt = g.transpose(k, [0, 2, 1])?;
                let prediction = g.matmul(kt, s)?;
                let error = g.binary(Sub, v, prediction)?;
                let correction = g.binary(Mul, beta, error)?;
                let update = g.matmul(k, correction)?;
                let next = g.binary(Add, s, update)?;
                Ok(vec![next, g.matmul(q, next)?])
            },
        )?;
        *state = out.remove(0);
        Ok(out.remove(0))
    }
    pub fn attention(
        &mut self,
        q: &[f32],
        keys: &[f32],
        values: &[f32],
        kv: usize,
        d: usize,
    ) -> Result<Vec<f32>> {
        let n = keys.len() / (kv * d);
        let mask = vec![0.; n];
        Ok(self
            .run(
                Block::Attention(d),
                0,
                [
                    input(q, [kv, q.len() / (kv * d), 1, d]),
                    input(keys, [kv, n, d]),
                    input(values, [kv, n, d]),
                    input(&mask, [1, n]),
                ],
                |g, [query, keys, values, mask]| {
                    Ok(vec![
                        Op::Attention {
                            query,
                            keys,
                            values,
                            mask,
                            scale: 1. / (d as f64).sqrt(),
                        }
                        .lower(g)?,
                    ])
                },
            )?
            .remove(0))
    }
}
