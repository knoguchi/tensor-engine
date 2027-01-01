//! Shared shape and indexing checks for dense Float32 device kernels.
//! A backend can decline any other layout before the runtime uploads inputs.
use crate::{DeviceOp, Operand};
use tensor_engine_core::{DType, ErrorCode, TensorDescriptor, TensorError, infer_matmul};
use tensor_engine_ir::{BinaryOp, Node, UnaryOp};

/// Codes shared by the Metal and CUDA elementwise kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Elementwise {
    Add = 0,
    Mul = 1,
    Exp = 2,
    Sqrt = 3,
    Reciprocal = 4,
}

/// An operand repeats every `width` elements within a row. Shared inputs
/// have zero stride between rows.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub width: u32,
    pub stride: u32,
}

#[derive(Clone, Copy, Debug)]
pub enum Kernel {
    Scalar(f32),
    /// The matrix on the right is shared. A zero period advances the left
    /// operand on every matrix row.
    MatMul {
        rows: u32,
        n: u32,
        m: u32,
        lhs_period: u32,
    },
    Elementwise {
        op: Elementwise,
        width: u32,
        lhs: Layout,
        rhs: Layout,
    },
}

fn elements(desc: &TensorDescriptor, rows: usize) -> Option<u32> {
    if desc.plain() != Some(DType::Float32) {
        return None;
    }
    let len = desc.byte_size(rows).ok()? / size_of::<f32>();
    u32::try_from(len).ok().filter(|&n| n > 0)
}

fn layout(input: &Operand<'_>, output: &TensorDescriptor) -> Option<Layout> {
    // A suffix, optionally preceded by singleton dimensions, repeats as
    // one contiguous block. Interior broadcasting needs different indexing.
    let shape = &input.descriptor.shape;
    let first = shape.iter().position(|&d| d != 1).unwrap_or(shape.len());
    if shape.len() > output.rank() || !output.shape.ends_with(&shape[first..]) {
        return None;
    }
    let width = elements(input.descriptor, 1)?;
    Some(Layout {
        width,
        stride: if input.is_constant { 0 } else { width },
    })
}

/// Exact one-to-one Float32 binary upload. Repeated operands would
/// race with other lanes writing the same storage.
pub fn binary_upload_code(op: &DeviceOp<'_>) -> Option<u32> {
    if op.rows != 1
        || op.operands.len() != 2
        || op.operands.iter().any(|v| v.descriptor != op.output)
    {
        return None;
    }
    match Kernel::select(op)? {
        Kernel::Elementwise {
            op: code @ (Elementwise::Add | Elementwise::Mul),
            ..
        } => Some(code as u32),
        _ => None,
    }
}

impl Kernel {
    /// Return None for unsupported types, operations, offsets and dimensions.
    pub fn select(call: &DeviceOp<'_>) -> Option<Self> {
        elements(call.output, call.rows)?;
        for operand in call.operands {
            if operand.offset != 0 {
                return None;
            }
            elements(
                operand.descriptor,
                if operand.is_constant { 1 } else { call.rows },
            )?;
        }
        match (call.node, call.operands) {
            (
                Node::Scalar {
                    dtype: DType::Float32,
                    value,
                },
                [],
            ) if call.rows == 1 && call.output.shape.is_empty() => {
                Some(Self::Scalar(*value as f32))
            }
            (Node::MatMul { .. }, [lhs, rhs]) if rhs.is_constant => {
                if infer_matmul(lhs.descriptor, rhs.descriptor).ok()? != *call.output {
                    return None;
                }
                let n = rhs.descriptor.shape[0] as u32;
                let m = rhs.descriptor.shape[1] as u32;
                let rows = elements(call.output, call.rows)? / m;
                let lhs_period = if lhs.is_constant {
                    elements(lhs.descriptor, 1)? / n
                } else {
                    0
                };
                Some(Self::MatMul {
                    rows,
                    n,
                    m,
                    lhs_period,
                })
            }
            (Node::Binary { op, .. }, [a, b]) => {
                let op = match op {
                    BinaryOp::Add => Elementwise::Add,
                    BinaryOp::Mul => Elementwise::Mul,
                    _ => return None,
                };
                Some(Self::Elementwise {
                    op,
                    width: elements(call.output, 1)?,
                    lhs: layout(a, call.output)?,
                    rhs: layout(b, call.output)?,
                })
            }
            (Node::Unary { op, .. }, [a]) if a.descriptor == call.output => {
                let op = match op {
                    UnaryOp::Exp => Elementwise::Exp,
                    UnaryOp::Sqrt => Elementwise::Sqrt,
                    UnaryOp::Reciprocal => Elementwise::Reciprocal,
                    _ => return None,
                };
                let lhs = layout(a, call.output)?;
                Some(Self::Elementwise {
                    op,
                    width: lhs.width,
                    lhs,
                    rhs: lhs,
                })
            }
            _ => None,
        }
    }

    /// Validate the physical bindings as well as the logical call. The public
    /// Device trait can also be invoked independently of the runtime.
    pub fn bind(
        call: &DeviceOp<'_>,
        lengths: impl ExactSizeIterator<Item = usize>,
    ) -> Result<Self, TensorError> {
        let kernel = Self::select(call).ok_or_else(|| {
            TensorError::new(
                ErrorCode::InvalidGraph,
                "unsupported dense Float32 device operation",
            )
        })?;
        if lengths.len() != call.operands.len() {
            return Err(TensorError::new(
                ErrorCode::InputMismatch,
                "wrong device operand count",
            ));
        }
        for (length, operand) in lengths.zip(call.operands) {
            let rows = if operand.is_constant { 1 } else { call.rows };
            if length < operand.descriptor.byte_size(rows)? {
                return Err(TensorError::new(
                    ErrorCode::InvalidBuffer,
                    "device operand is too short",
                ));
            }
        }
        Ok(kernel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor_engine_ir::{Cardinality, GraphBuilder, ShapeConstraint, TensorType};

    #[test]
    fn decline_interior_broadcast_and_invalid_physical_bindings() {
        let mut builder = GraphBuilder::new();
        let id = builder.input(
            TensorType::new(DType::Float32, ShapeConstraint::Unknown),
            Cardinality::PerRow,
        );
        let output = TensorDescriptor::new(DType::Float32, [2, 3]);
        let column = TensorDescriptor::new(DType::Float32, [2, 1]);
        let row = TensorDescriptor::new(DType::Float32, [3]);
        let node = Node::Binary {
            op: BinaryOp::Add,
            lhs: id,
            rhs: id,
        };
        let test = |desc: &TensorDescriptor, offset, bytes| {
            let operands = [
                Operand {
                    descriptor: &output,
                    offset: 0,
                    is_constant: false,
                    is_converted: false,
                },
                Operand {
                    descriptor: desc,
                    offset,
                    is_constant: true,
                    is_converted: false,
                },
            ];
            let call = DeviceOp {
                id,
                node: &node,
                operands: &operands,
                output: &output,
                rows: 2,
            };
            Kernel::bind(&call, [48, bytes].into_iter())
        };
        assert!(test(&row, 0, 12).is_ok());
        assert_eq!(
            test(&row, 0, 8).unwrap_err().code(),
            ErrorCode::InvalidBuffer
        );
        assert!(test(&row, 4, 16).is_err());
        assert!(test(&column, 0, 8).is_err());
    }
}
