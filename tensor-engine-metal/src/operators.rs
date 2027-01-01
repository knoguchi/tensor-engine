//! Launches the kernels that `strided::Call` selects, except
//! products of `Float32` matrices.
use super::{Device, Encoder, GraphBuffer, Pipeline, SharedBuffer};
use objc2_metal::MTLComputePipelineState;
use tensor_engine_core::TensorError;
use tensor_engine_runtime::DeviceOp;
use tensor_engine_runtime::strided::{COPY, COPY_8, COPY_16, COPY_64, Call, Strided, elements};

/// Threads of a threadgroup. The kernels of `top_k` rely on it.
const THREADS: usize = 256;

pub(super) struct Operators {
    sum_partial: Pipeline,
    contains: Pipeline,
    dequantize_q8: Pipeline,
    pub(super) wide: Pipeline,
    map: Pipeline,
    transpose: [Pipeline; 4],
    gather_flat_32: Pipeline,
    gather_32: Pipeline,
    gather_64: Pipeline,
    gather_16: Pipeline,
    gather_8: Pipeline,
    sum_threads: Pipeline,
    sum_simds: Pipeline,
    sum_groups: Pipeline,
    rms_norm: Pipeline,
    softmax_simds: Pipeline,
    softmax_groups: Pipeline,
    softmax_parts: Pipeline,
    softmax_join: Pipeline,
    top_ranks: Pipeline,
    top_1: Pipeline,
    top_threads: Pipeline,
    top_groups: Pipeline,
    top_parts: Pipeline,
    top_join: Pipeline,
    reduce_threads: Pipeline,
    reduce_groups: Pipeline,
    cumulative_groups: Pipeline,
    large_top_k: Pipeline,
    sort_groups: Pipeline,
}

impl Operators {
    pub fn new(
        pipeline: impl Fn(&str) -> Result<Pipeline, TensorError>,
    ) -> Result<Self, TensorError> {
        Ok(Self {
            sum_partial: pipeline("sum_partial")?,
            contains: pipeline("set_contains")?,
            dequantize_q8: pipeline("dequantize_q8")?,
            wide: pipeline("wide_arithmetic")?,
            map: pipeline("strided_map")?,
            transpose: [
                pipeline("transpose_8")?,
                pipeline("transpose_16")?,
                pipeline("transpose_32")?,
                pipeline("transpose_64")?,
            ],
            gather_flat_32: pipeline("gather_flat_32")?,
            gather_32: pipeline("gather_32")?,
            gather_64: pipeline("gather_64")?,
            gather_16: pipeline("gather_16")?,
            gather_8: pipeline("gather_8")?,
            sum_threads: pipeline("sum_threads")?,
            sum_simds: pipeline("sum_simds")?,
            sum_groups: pipeline("sum_groups")?,
            rms_norm: pipeline("rms_norm")?,
            softmax_simds: pipeline("softmax_simds")?,
            softmax_groups: pipeline("softmax_groups")?,
            softmax_parts: pipeline("softmax_parts")?,
            softmax_join: pipeline("softmax_join")?,
            top_ranks: pipeline("top_ranks")?,
            top_1: pipeline("top_1")?,
            top_threads: pipeline("top_threads")?,
            top_groups: pipeline("top_groups")?,
            top_parts: pipeline("top_parts")?,
            top_join: pipeline("top_join")?,
            reduce_threads: pipeline("reduce_threads")?,
            reduce_groups: pipeline("reduce_groups")?,
            cumulative_groups: pipeline("cumulative_groups")?,
            large_top_k: pipeline("large_top_k")?,
            sort_groups: pipeline("sort_groups")?,
        })
    }

    // Strided has already merged contiguous axes. Put the input and
    // output unit strides last so each tile reads and writes whole rows.
    fn transpose(&self, mut s: Strided) -> Option<(&Pipeline, Strided, usize)> {
        let pipeline = &self.transpose[match s.op {
            COPY_8 => 0,
            COPY_16 => 1,
            COPY => 2,
            COPY_64 => 3,
            _ => return None,
        }];
        let y = (s.axes as usize).checked_sub(1)?;
        let x = s.a[..y].iter().position(|&stride| stride == 1)?;
        let w = s.dims[x] as usize;
        let h = s.dims[y] as usize;
        if s.out[y] != 1 || w < 32 || h < 32 || pipeline.maxTotalThreadsPerThreadgroup() < THREADS {
            return None;
        }
        let planes = s.count as usize / w / h;
        for steps in [&mut s.dims, &mut s.a, &mut s.out] {
            steps.swap(x, y - 1);
        }
        Some((pipeline, s, planes * w.div_ceil(32) * h.div_ceil(32)))
    }

    /// Whether the device can run `call`.
    pub fn support(&self, call: &Call) -> bool {
        let fits = |pipelines: &[&Pipeline]| {
            pipelines
                .iter()
                .all(|pipeline| pipeline.maxTotalThreadsPerThreadgroup() >= THREADS)
        };
        match call {
            Call::SumPartial { .. } => fits(&[&self.sum_partial]),
            Call::Contains { .. }
            | Call::DequantizeQ8 { .. }
            | Call::Wide(_)
            | Call::Map(..)
            | Call::Gather { .. }
            | Call::Bytes(_) => true,
            Call::ReduceSum { .. } => fits(&[&self.sum_simds, &self.sum_groups]),
            Call::Reduce { .. } => fits(&[&self.reduce_groups]),
            Call::Cumulative { .. } => fits(&[&self.cumulative_groups]),
            Call::LargeTopK(_) => fits(&[&self.large_top_k]),
            Call::Sort { .. } => fits(&[&self.sort_groups]),
            Call::Softmax { .. } => fits(&[
                &self.softmax_simds,
                &self.softmax_groups,
                &self.softmax_parts,
                &self.softmax_join,
            ]),
            Call::TopK { .. } => fits(&[
                &self.top_1,
                &self.top_groups,
                &self.top_parts,
                &self.top_join,
            ]),
            Call::MatMul { .. } | Call::SelectedMatMul { .. } => false,
        }
    }
}

/// `Gather` of the kernels.
#[repr(C)]
#[derive(Clone, Copy)]
struct Gather {
    outer: u32,
    len: u32,
    inner: u32,
    selected: u32,
    x_step: u32,
    index_step: u32,
}

/// `Lines` of the kernels.
#[repr(C)]
#[derive(Clone, Copy)]
struct Lines {
    count: u32,
    len: u32,
    inner: u32,
    parts: u32,
    k: u32,
    indices: u32,
}

impl Device {
    /// Encodes `call`, for which `Operators::support` is true. The operands
    /// must be inside of the buffers.
    pub(super) fn operator(
        &self,
        encoder: &Encoder,
        op: &DeviceOp<'_>,
        call: &Call,
        inputs: &[&SharedBuffer],
        out: &GraphBuffer,
    ) -> Result<(), TensorError> {
        let kernels = &self.operators;
        let out = &out.buffer;
        let count = elements(op.output, op.rows);
        let simds = |pipeline: &Pipeline, lines: u32| {
            (lines as usize).div_ceil(THREADS / pipeline.threadExecutionWidth())
        };
        match *call {
            Call::SumPartial { dtype, len, inner } => {
                self.groups(
                    encoder,
                    &kernels.sum_partial,
                    &[inputs[0], out],
                    &[dtype, len, inner],
                    count / 2,
                );
            }
            Call::Contains {
                len,
                queries,
                set_step,
                query_step,
            } => {
                self.step(
                    encoder,
                    &kernels.contains,
                    &[inputs[0], inputs[1], out],
                    &[len, queries, set_step, query_step],
                    [count, 1, 1],
                );
            }
            Call::DequantizeQ8 { n, m, stored } => {
                self.step(
                    encoder,
                    &kernels.dequantize_q8,
                    &[inputs[0], out],
                    &[n, m, stored],
                    [count, 1, 1],
                );
            }
            Call::Wide(params) => {
                let y = inputs.get(1).unwrap_or(&inputs[0]);
                self.step(
                    encoder,
                    &kernels.wide,
                    &[inputs[0], y, out],
                    &params,
                    [count, 1, 1],
                );
            }
            Call::Map(first, second) => {
                if second.is_none()
                    && first.count > 0
                    && let Some((pipeline, params, groups)) = kernels.transpose(first)
                {
                    self.groups(encoder, pipeline, &[inputs[0], out], &params, groups);
                    return Ok(());
                }
                let y = inputs.get(1).unwrap_or(&inputs[0]);
                let second = second.map(|space| (space, *y));
                for (space, x) in [(first, inputs[0])].into_iter().chain(second) {
                    if space.count > 0 {
                        self.step(
                            encoder,
                            &kernels.map,
                            &[x, y, out],
                            &space,
                            [space.count as usize, 1, 1],
                        );
                    }
                }
            }
            Call::Gather {
                outer,
                len,
                inner,
                selected,
                input_step,
                index_step,
                width,
            } => {
                let count = op.output.byte_size(op.rows)? / width as usize;
                let pipeline = match width {
                    1 => &kernels.gather_8,
                    2 => &kernels.gather_16,
                    4 if outer == 1 && inner == 1 && op.rows == 1 => &kernels.gather_flat_32,
                    4 => &kernels.gather_32,
                    _ => &kernels.gather_64,
                };
                let params = Gather {
                    outer,
                    len,
                    inner,
                    selected,
                    x_step: input_step,
                    index_step,
                };
                self.step(
                    encoder,
                    pipeline,
                    &[inputs[0], inputs[1], out, &self.invalid_index],
                    &params,
                    [count, 1, 1],
                );
            }
            Call::ReduceSum { len, inner } => {
                let params = Lines {
                    count: count as u32,
                    len,
                    inner,
                    parts: 1,
                    k: 0,
                    indices: 0,
                };
                self.sums(encoder, params, inputs[0], out)?;
            }
            Call::Reduce { op, len, inner } => {
                let params = Lines {
                    count: count as u32,
                    len,
                    inner,
                    parts: 1,
                    k: op,
                    indices: 0,
                };
                let buffers = [inputs[0], out];
                // Many results keep the device busy with a thread each.
                if len < 64 || count >= 4096 {
                    let grid = [count, 1, 1];
                    self.step(encoder, &kernels.reduce_threads, &buffers, &params, grid);
                } else {
                    self.groups(encoder, &kernels.reduce_groups, &buffers, &params, count);
                }
            }
            Call::Cumulative { op, lines, len } => {
                let params = Lines {
                    count: lines,
                    len,
                    inner: 1,
                    parts: 1,
                    k: op,
                    indices: 0,
                };
                let buffers = [inputs[0], out];
                let pipeline = &kernels.cumulative_groups;
                self.groups(encoder, pipeline, &buffers, &params, lines as usize);
            }
            Call::LargeTopK(plan) => {
                let mut src = self.graph_buffer(plan.buffer_bytes())?;
                let mut dst = self.graph_buffer(plan.buffer_bytes())?;
                for pass in plan.passes() {
                    let target = if pass.final_pass { out } else { &dst.buffer };
                    self.groups(
                        encoder,
                        &kernels.large_top_k,
                        &[inputs[0], &src.buffer, target],
                        &pass.args,
                        pass.blocks as usize,
                    );
                    std::mem::swap(&mut src, &mut dst);
                }
            }
            Call::Sort {
                lines,
                len,
                k,
                indices,
            } => {
                let params = Lines {
                    count: lines,
                    len,
                    inner: 1,
                    parts: 1,
                    k,
                    indices: indices.into(),
                };
                let buffers = [inputs[0], out];
                let pipeline = &kernels.sort_groups;
                self.groups(encoder, pipeline, &buffers, &params, lines as usize);
            }
            Call::Softmax { lines, len } => {
                // As measured. Many threadgroups keep all cores busy to the end.
                let parts = if lines < 1024 && len >= 8192 {
                    (2048 / lines).min(len / 4096)
                } else {
                    1
                };
                let params = Lines {
                    count: lines,
                    len,
                    inner: 1,
                    parts,
                    k: 0,
                    indices: 0,
                };
                if len <= 512 {
                    let pipeline = &kernels.softmax_simds;
                    self.groups(
                        encoder,
                        pipeline,
                        &[inputs[0], out],
                        &params,
                        simds(pipeline, lines),
                    );
                } else if parts == 1 {
                    self.groups(
                        encoder,
                        &kernels.softmax_groups,
                        &[inputs[0], out],
                        &params,
                        lines as usize,
                    );
                } else {
                    let groups = (lines * parts) as usize;
                    let partial = self.graph_buffer(groups * 8)?;
                    self.groups(
                        encoder,
                        &kernels.softmax_parts,
                        &[inputs[0], &partial.buffer],
                        &params,
                        groups,
                    );
                    self.groups(
                        encoder,
                        &kernels.softmax_join,
                        &[inputs[0], &partial.buffer, out],
                        &params,
                        groups,
                    );
                }
            }
            Call::TopK {
                lines,
                len,
                k,
                indices,
            } => {
                let parts = (128 / lines).min(len / 4096).max(1);
                let params = Lines {
                    count: lines,
                    len,
                    inner: 1,
                    parts,
                    k,
                    indices: indices.into(),
                };
                let buffers = [inputs[0], out];
                if k == 1 && parts == 1 {
                    self.groups(
                        encoder,
                        &kernels.top_1,
                        &buffers,
                        &params,
                        simds(&kernels.top_1, lines),
                    );
                } else if lines >= 2048 && (len <= 256 || k <= 16 && len <= 4096) {
                    self.step(
                        encoder,
                        &kernels.top_threads,
                        &buffers,
                        &params,
                        [lines as usize, 1, 1],
                    );
                } else if len <= 128 {
                    self.step(
                        encoder,
                        &kernels.top_ranks,
                        &buffers,
                        &params,
                        [lines as usize * len as usize, 1, 1],
                    );
                } else if parts == 1 {
                    self.groups(
                        encoder,
                        &kernels.top_groups,
                        &buffers,
                        &params,
                        lines as usize,
                    );
                } else {
                    let groups = (lines * parts) as usize;
                    let partial = self.graph_buffer(groups * k as usize * 8)?;
                    self.groups(
                        encoder,
                        &kernels.top_parts,
                        &[inputs[0], &partial.buffer],
                        &params,
                        groups,
                    );
                    self.groups(
                        encoder,
                        &kernels.top_join,
                        &[inputs[0], &partial.buffer, out],
                        &params,
                        lines as usize,
                    );
                }
            }
            Call::Bytes(call) => self.bytes(encoder, &call, inputs, out)?,
            Call::MatMul { .. } | Call::SelectedMatMul { .. } => {
                unreachable!("not an operator")
            }
        }
        Ok(())
    }

    fn sums(
        &self,
        encoder: &Encoder,
        params: Lines,
        x: &SharedBuffer,
        out: &SharedBuffer,
    ) -> Result<(), TensorError> {
        let kernels = &self.operators;
        let Lines { count, len, .. } = params;
        let simds = |count: u32| {
            (count as usize).div_ceil(THREADS / kernels.sum_simds.threadExecutionWidth())
        };
        // As measured. For few elements, threads that read adjacent ones win.
        if len <= 32 {
            self.step(
                encoder,
                &kernels.sum_threads,
                &[x, out],
                &params,
                [count as usize, 1, 1],
            );
        } else if len <= 256 || count >= 2048 {
            self.groups(
                encoder,
                &kernels.sum_simds,
                &[x, out],
                &params,
                simds(count),
            );
        } else {
            let parts = (128 / count.max(1)).min(len.div_ceil(2048)).max(1);
            let params = Lines { parts, ..params };
            let groups = (count * parts) as usize;
            if parts == 1 {
                self.groups(encoder, &kernels.sum_groups, &[x, out], &params, groups);
                return Ok(());
            }
            let partial = self.graph_buffer(groups * 16)?;
            self.groups(
                encoder,
                &kernels.sum_groups,
                &[x, &partial.buffer],
                &params,
                groups,
            );
            let join = Lines {
                len: parts,
                inner: 1,
                ..params
            };
            self.groups(
                encoder,
                &kernels.sum_simds,
                &[&partial.buffer, out],
                &join,
                simds(count),
            );
        }
        Ok(())
    }
}

/// Last-axis Float32 RMS normalization. Preserve the scale from the graph
/// and round intermediate results in the same order as the source operators.
pub(super) struct RmsNorm {
    width: usize,
    scale: f32,
    epsilon: f32,
}

impl RmsNorm {
    pub(super) fn select(
        g: &tensor_engine_ir::ResolvedGraph<'_>,
        id: tensor_engine_ir::ValueId,
    ) -> Option<(tensor_engine_runtime::Replacement, Self)> {
        use tensor_engine_core::DType;
        use tensor_engine_ir::{
            BinaryOp::{Add, Mul},
            Node,
            UnaryOp::{Reciprocal, Sqrt},
        };
        let binary = |v, op| match *g.node(v) {
            Node::Binary {
                op: actual,
                lhs,
                rhs,
            } if actual == op => Some((lhs, rhs)),
            _ => None,
        };
        let unary = |v, op| match *g.node(v) {
            Node::Unary { op: actual, input } if actual == op => Some(input),
            _ => None,
        };
        let scalar = |v| match *g.node(v) {
            Node::Scalar {
                dtype: DType::Float32,
                value,
            } => Some(value as f32),
            _ => None,
        };
        let (normalized, weight) = binary(id, Mul)?;
        let (x, inv) = binary(normalized, Mul)?;
        let (mean, eps) = binary(unary(unary(inv, Reciprocal)?, Sqrt)?, Add)?;
        let (sum, scale) = binary(mean, Mul)?;
        let Node::ReduceSum { input, axis } = *g.node(sum) else {
            return None;
        };
        let ty = g.descriptor(x)?;
        let w = g.descriptor(weight)?;
        let width = *ty.shape.last()?;
        if binary(input, Mul)? != (x, x)
            || axis + 1 != ty.rank()
            // Short lines do not amortize a full threadgroup and barriers.
            || width <= THREADS
            || ty.shape.contains(&0)
            || ty.plain() != Some(DType::Float32)
            || g.descriptor(id)? != ty
            || w.plain() != Some(DType::Float32)
            || !(w == ty
                || w.shape.last() == Some(&width)
                    && w.byte_size(1).ok()? == width.checked_mul(4)?)
        {
            return None;
        }
        Some((
            tensor_engine_runtime::Replacement {
                name: "RmsNorm",
                inputs: vec![x, weight],
            },
            Self {
                width,
                scale: scalar(scale)?,
                epsilon: scalar(eps)?,
            },
        ))
    }

    pub(super) fn enqueue(
        &self,
        device: &Device,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        let bytes = op.output.byte_size(op.rows)?;
        let out = device.graph_buffer(bytes)?;
        let lines = op.output.byte_size(1)? / 4 / self.width;
        let weights = op.operands[1].descriptor.byte_size(1)? / 4 / self.width;
        let params = [
            self.width as u32,
            lines as u32,
            weights as u32,
            u32::from(!op.operands[0].is_constant),
            u32::from(!op.operands[1].is_constant),
            self.scale.to_bits(),
            self.epsilon.to_bits(),
        ];
        device.queued(|d, q| {
            d.groups(
                &*q.encoder()?,
                &d.operators.rms_norm,
                &[&inputs[0].buffer, &inputs[1].buffer, &out.buffer],
                &params,
                lines * op.rows,
            );
            Ok(())
        })?;
        Ok(out)
    }
}
