//! Products of `Float32` matrices, shared by direct and graph execution.
//! Metal Performance Shaders computes them with kernels that Apple tunes for
//! each GPU.
use super::{Device, SharedBuffer, queue::Queue};
use objc2::AnyThread;
use objc2::rc::{Retained, autoreleasepool};
use objc2_metal::MTLComputePipelineState;
use objc2_metal_performance_shaders::{
    MPSDataType, MPSMatrix, MPSMatrixDescriptor, MPSMatrixMultiplication,
};
use tensor_engine_core::TensorError;
use tensor_engine_runtime::strided::{Call, Strided};
use tensor_engine_runtime::{DeviceOp, dense};

const F32: usize = size_of::<f32>();

/// `Product` of the kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct Product {
    pub(super) batch: Strided,
    pub(super) rows: u32,
    pub(super) k: u32,
    pub(super) m: u32,
    pub(super) period: u32,
    pub(super) transpose: [u32; 2],
    pub(super) accumulate: u32,
}

impl Product {
    /// One product. If `period` is not 0, the left matrix has that many rows,
    /// which repeat.
    pub fn new(rows: u32, k: u32, m: u32, period: u32) -> Self {
        let batch = Strided {
            count: 1,
            ..Default::default()
        };
        Self {
            batch,
            rows,
            k,
            m,
            period,
            transpose: [0; 2],
            accumulate: 0,
        }
    }

    /// None if the operation is not such a product, or if another device has
    /// to compute it.
    pub fn select(op: &DeviceOp<'_>) -> Option<Self> {
        if let Some(dense::Kernel::MatMul {
            rows,
            n,
            m,
            lhs_period,
        }) = dense::Kernel::select(op)
        {
            return Some(Self::new(rows, n, m, lhs_period));
        }
        Self::strided(op, [false; 2])
    }

    /// The descriptors describe the logical product. Swapping the last
    /// two axes leaves the stride between successive matrices unchanged.
    pub(super) fn strided(op: &DeviceOp<'_>, transpose: [bool; 2]) -> Option<Self> {
        let Call::MatMul {
            mut batch,
            mut rows,
            k,
            m,
            bytes: false,
        } = Call::select(op)?
        else {
            return None;
        };
        // Matrices next to each other that are multiplied by the same matrix
        // are one matrix.
        // Adjacent transposed left matrices cannot be flattened together.
        if !transpose[0]
            && let Some(last) = (batch.axes as usize).checked_sub(1)
            && batch.b[last] == 0
            && u64::from(batch.a[last]) == u64::from(rows) * u64::from(k)
        {
            rows = rows.checked_mul(batch.dims[last])?;
            batch.count /= batch.dims[last];
            batch.axes -= 1;
        }
        Some(Self {
            batch,
            rows,
            k,
            m,
            period: 0,
            transpose: transpose.map(u32::from),
            accumulate: 0,
        })
    }
}

/// A `Product` as calls of Metal Performance Shaders.
struct Calls {
    /// Elements before both operands and the result of each call.
    starts: Vec<[usize; 3]>,
    /// Matrices of each call, and the elements from one to the next.
    count: usize,
    steps: [usize; 3],
}

impl Calls {
    /// None if the rows of the left matrix repeat, or for small matrices, for
    /// which `product_elements` is faster.
    fn new(product: &Product) -> Option<Self> {
        let Product {
            batch,
            rows,
            k,
            m,
            period,
            ..
        } = product;
        if *period != 0 && period < rows {
            return None;
        }
        let mut axes: Vec<_> = (0..batch.axes as usize)
            .map(|axis| [batch.dims[axis], batch.a[axis], batch.b[axis]].map(|x| x as usize))
            .collect();
        let size = *rows as usize * *m as usize;
        // The matrices of one call cannot repeat.
        let [count, a, b] = axes
            .pop_if(|[_, a, b]| *a != 0 && *b != 0)
            .unwrap_or([1, 0, 0]);
        let calls: usize = axes.iter().map(|&[dim, ..]| dim).product();
        // A call takes about as long as that kernel for this many products of
        // elements.
        let least = if calls == 1 { 1 << 13 } else { 1 << 22 };
        if size.saturating_mul(*k as usize) < least {
            return None;
        }
        let starts = (0..calls)
            .map(|call| {
                let mut starts = [
                    batch.a_start as usize,
                    batch.b_start as usize,
                    call * count * size,
                ];
                let mut rest = call;
                for &[dim, a, b] in axes.iter().rev() {
                    let position = rest % dim;
                    rest /= dim;
                    starts[0] += position * a;
                    starts[1] += position * b;
                }
                starts
            })
            .collect();
        Some(Self {
            starts,
            count,
            steps: [a, b, size],
        })
    }
}

impl Device {
    /// Encodes `product`, whose operands must be inside of the buffers.
    pub(super) fn product(
        &self,
        queue: &mut Queue,
        product: &Product,
        buffers: [&SharedBuffer; 3],
    ) -> Result<(), TensorError> {
        let Product {
            rows, k, m, batch, ..
        } = *product;
        let [rows, k, m, count] = [rows, k, m, batch.count].map(|size| size as usize);
        // A broadcast right operand would otherwise require a separate
        // MPS encoding for each transposed left matrix.
        if product.transpose[0] != 0
            && count > 1
            && rows >= 16
            && m >= 16
            && batch.b[..batch.axes as usize].contains(&0)
            && let Some([edge, wide, full]) = &self.transpose_product
        {
            let (pipeline, side) =
                if rows.is_multiple_of(32) && m.is_multiple_of(32) && k.is_multiple_of(8) {
                    (full, 32)
                } else if rows >= 32 && m >= 32 {
                    (wide, 32)
                } else {
                    (edge, 16)
                };
            let tiles = rows.div_ceil(side) * m.div_ceil(side) * count;
            self.groups(
                &*queue.encoder()?,
                pipeline,
                &buffers,
                product,
                tiles.div_ceil(8),
            );
            return Ok(());
        }
        // Device::step puts one complete SIMD group along each output row.
        let lanes = self.product_vector.threadExecutionWidth();
        if product.transpose[0] == 0 && m == 1 && k >= lanes && lanes <= 256 {
            self.step(
                &*queue.encoder()?,
                &self.product_vector,
                &buffers,
                product,
                [lanes, rows, count],
            );
            return Ok(());
        }
        // A row vector times a transposed weight matrix has the same
        // contiguous output layout as W x v. Swap batch offsets and strides
        // along with the operands, including broadcast axes.
        if rows == 1 && product.transpose[1] != 0 && k >= lanes && lanes <= 256 {
            let mut gemv = Product::new(product.m, product.k, 1, 0);
            gemv.accumulate = product.accumulate;
            gemv.batch = Strided {
                a_start: batch.b_start,
                b_start: batch.a_start,
                a: batch.b,
                b: batch.a,
                ..batch
            };
            self.step(
                &*queue.encoder()?,
                &self.product_vector,
                &[buffers[1], buffers[0], buffers[2]],
                &gemv,
                [lanes, m, count],
            );
            return Ok(());
        }
        // Outer products and short, batched vector-matrix products in
        // recurrent updates can stay on the current compute encoder.
        let simple = k == 1 || (count > 1 && rows == 1 && k <= 128 && m <= 128);
        if !simple && let Some(calls) = Calls::new(product) {
            // Metal Performance Shaders creates temporary objects.
            return autoreleasepool(|_| {
                let command = queue.command()?;
                let [left, right] = product.transpose.map(|t| t != 0);
                let shapes = [
                    if left { (k, rows) } else { (rows, k) },
                    if right { (m, k) } else { (k, m) },
                    (rows, m),
                ];
                // SAFETY: the device of this command, and sizes above 0.
                let kernel = unsafe {
                    MPSMatrixMultiplication::initWithDevice_transposeLeft_transposeRight_resultRows_resultColumns_interiorColumns_alpha_beta(
                        MPSMatrixMultiplication::alloc(),
                        &self.device, left, right, rows, m, k, 1., f64::from(product.accumulate),
                    )
                };
                let descriptors: [_; 3] = std::array::from_fn(|i| {
                    let (rows, columns) = shapes[i];
                    let bytes = (calls.steps[i].max(rows * columns)) * F32;
                    // SAFETY: dense rows and matrices of `Float32`.
                    unsafe {
                        MPSMatrixDescriptor::matrixDescriptorWithRows_columns_matrices_rowBytes_matrixBytes_dataType(
                        rows, columns, calls.count, columns * F32, bytes, MPSDataType::Float32,
                    )
                    }
                });
                for starts in &calls.starts {
                    let [a, b, out]: [Retained<MPSMatrix>; 3] = std::array::from_fn(|i| {
                        // SAFETY: the caller checked that the matrices are inside.
                        unsafe {
                            MPSMatrix::initWithBuffer_offset_descriptor(
                                MPSMatrix::alloc(),
                                buffers[i],
                                buffers[i].offset + starts[i] * F32,
                                &descriptors[i],
                            )
                        }
                    });
                    self.mps_products.set(self.mps_products.get() + 1);
                    // SAFETY: the shapes fit the kernel. The result is a separate
                    // allocation.
                    unsafe {
                        kernel.encodeToCommandBuffer_leftMatrix_rightMatrix_resultMatrix(
                            &command, &a, &b, &out,
                        );
                    }
                }
                Ok(())
            });
        }
        let encoder = queue.encoder()?;
        self.step(
            &encoder,
            &self.product_elements,
            &buffers,
            product,
            [m, rows, count],
        );
        Ok(())
    }
}

#[cfg(test)]
mod bench;
