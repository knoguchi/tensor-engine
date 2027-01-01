//! A matrix bank selected on the device multiplies either one shared
//! column or one column per index. Gather stays implicit in the row dot.
use super::*;
use tensor_engine_core::DType;
use tensor_engine_ir::Node;

#[derive(PartialEq, Eq)]
pub(super) struct Column {
    matrices: u32,
    rows: u32,
    k: u32,
    choices: u32,
    step: u32,
}
impl Column {
    fn layout([weights, ids, x]: [&TensorDescriptor; 3], out: &TensorDescriptor) -> Option<Self> {
        if [weights, ids, x, out].map(|d| d.plain())
            != [
                DType::Float32,
                DType::UInt32,
                DType::Float32,
                DType::Float32,
            ]
            .map(Some)
        {
            return None;
        }
        let &[matrices, rows, k] = weights.shape.as_slice() else {
            return None;
        };
        let &[choices] = ids.shape.as_slice() else {
            return None;
        };
        if [matrices, rows, k, choices].contains(&0)
            || choices > 65535
            || out.shape != [choices, rows, 1]
        {
            return None;
        }
        let step = if x.shape == [k, 1] || x.shape == [1, k, 1] {
            0
        } else if x.shape == [choices, k, 1] {
            k
        } else {
            return None;
        };
        weights.byte_size(1).ok()?;
        x.byte_size(1).ok()?;
        out.byte_size(1).ok()?;
        Some(Self {
            matrices: matrices.try_into().ok()?,
            rows: rows.try_into().ok()?,
            k: k.try_into().ok()?,
            choices: choices as u32,
            step: step as u32,
        })
    }

    pub(super) fn select(graph: &ResolvedGraph<'_>, id: ValueId) -> Option<(Replacement, Self)> {
        let Node::MatMul { lhs, rhs } = *graph.node(id) else {
            return None;
        };
        let Node::Gather {
            input,
            indices,
            axis: 0,
        } = *graph.node(lhs)
        else {
            return None;
        };
        let layout = Self::layout(
            [
                graph.descriptor(input)?,
                graph.descriptor(indices)?,
                graph.descriptor(rhs)?,
            ],
            graph.descriptor(id)?,
        )?;
        Some((
            Replacement {
                name: "SelectedColumn",
                inputs: vec![input, indices, rhs],
            },
            layout,
        ))
    }

    pub(super) fn run(
        &self,
        device: &mut Device,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        let invalid = || error(ErrorCode::InvalidBuffer, "invalid selected column product");
        let [a, b, c] = op.operands else {
            return Err(invalid());
        };
        if op.rows != 1
            || !matches!(op.node, Node::MatMul { .. })
            || inputs.len() != 3
            || Self::layout([a.descriptor, b.descriptor, c.descriptor], op.output).as_ref()
                != Some(self)
        {
            return Err(invalid());
        }
        for (arg, buffer) in op.operands.iter().zip(inputs) {
            if arg.offset != 0
                || arg.is_converted
                || !buffer.is_on(device)
                || buffer.byte_len() < arg.descriptor.byte_size(1)?
            {
                return Err(invalid());
            }
        }
        let mut out = device.graph_output(op)?;
        device.check_status = true;
        let stream = device.kernel_stream().clone();
        let mut launch = stream.launch_builder(&device.expression.selected_column);
        launch
            .arg(inputs[0].values())
            .arg(inputs[1].values())
            .arg(inputs[2].values())
            .arg(out.values_mut())
            .arg(&mut device.status)
            .arg(&self.matrices)
            .arg(&self.rows)
            .arg(&self.k)
            .arg(&self.step);
        // SAFETY: sizes checked above. Every warp writes one result, using
        // zero and reporting deferred failure for out-of-bounds IDs.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (self.rows.div_ceil(4), self.choices, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_error("selected column product", &e))?;
        Ok(out)
    }
}
