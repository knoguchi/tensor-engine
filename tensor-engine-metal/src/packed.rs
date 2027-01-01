//! Optional second representation of uploaded Float32 matrices.
use super::{
    Device, GraphBuffer, Pipeline, SharedBuffer, error, ns_error, product::Product, queue::Queue,
};
use objc2_foundation::NSString;
use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLLibrary};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tensor_engine_core::{ErrorCode, TensorError};

pub(super) struct Cache {
    remaining: Arc<AtomicUsize>,
    pack: Pipeline,
    gemv: Pipeline,
    small: Pipeline,
    wide: Pipeline,
}
pub(super) struct Weight {
    remaining: Arc<AtomicUsize>,
    bytes: usize,
    data: SharedBuffer,
}
impl Drop for Weight {
    fn drop(&mut self) {
        self.remaining.fetch_add(self.bytes, Ordering::Relaxed);
    }
}

impl Device {
    /// Reserve a separate allowance for BF16 copies of graph uploads.
    /// Subtract this from the graph budget. Eligible products round only the uploaded
    /// left matrix to BF16. Activations keep their full precision.
    /// Results and accumulators are Float32. Cache misses that cannot fit
    /// fall back to ordinary products.
    pub fn with_bf16_cache(mut self, bytes: usize) -> Result<Self, TensorError> {
        if bytes < 16384 || self.packed_products.is_some() || self.transpose_product.is_none() {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "BF16 cache requires Apple7 SIMD matrix support and at least 16 KiB",
            ));
        }
        let library = self
            .device
            .newLibraryWithSource_options_error(
                &NSString::from_str(include_str!("../kernels/packed.metal")),
                None,
            )
            .map_err(|e| ns_error("compile BF16 kernels", &e))?;
        let pipeline = |name: &str| -> Result<Pipeline, TensorError> {
            let f = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| error(ErrorCode::Internal, "missing packed kernel"))?;
            let p = self
                .device
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| ns_error("build BF16 pipeline", &e))?;
            if p.threadExecutionWidth() != 32 || p.maxTotalThreadsPerThreadgroup() < 256 {
                return Err(error(
                    ErrorCode::InvalidBuffer,
                    "unsupported BF16 threadgroup",
                ));
            }
            Ok(p)
        };
        self.packed_products = Some(Cache {
            remaining: Arc::new(AtomicUsize::new(bytes)),
            pack: pipeline("pack_weights")?,
            gemv: pipeline("packed_vector")?,
            small: pipeline("packed_small")?,
            wide: pipeline("packed_wide")?,
        });
        Ok(self)
    }

    pub(super) fn graph_product(
        &self,
        q: &mut Queue,
        p: &Product,
        a: &GraphBuffer,
        b: &GraphBuffer,
        out: &GraphBuffer,
    ) -> Result<(), TensorError> {
        if let (Some(cache), Some(slot)) = (&self.packed_products, &a.packed)
            && a.pool.same_queue(&self.pool)
            && p.transpose[0] == 0
            && p.batch.count == 1
            && (p.period == 0 || p.period >= p.rows)
            && p.rows >= 32
            && p.rows.is_multiple_of(16)
            && p.k.is_multiple_of(128)
            && p.batch.a_start.is_multiple_of(4)
            && p.batch.b_start.is_multiple_of(4)
            && a.len.is_multiple_of(4)
            && a.len / 4 <= u32::MAX as usize
            && (p.m == 1 || p.m >= 16)
        {
            let bytes = a.len / 2;
            if slot.get().is_none() && cache.remaining.load(Ordering::Relaxed) >= bytes {
                let data = self.empty_buffer(bytes)?;
                self.step(
                    &*q.encoder()?,
                    &cache.pack,
                    &[&a.buffer, &data],
                    &0u32,
                    [a.len / 4, 1, 1],
                );
                cache.remaining.fetch_sub(bytes, Ordering::Relaxed);
                let _ = slot.set(Weight {
                    data,
                    bytes,
                    remaining: cache.remaining.clone(),
                });
            }
            if let Some(weight) = slot.get() {
                let args = [
                    p.batch.a_start,
                    p.batch.b_start,
                    p.rows.into(),
                    p.k.into(),
                    p.m.into(),
                    p.transpose[1].into(),
                ];
                let buffers = [&weight.data, &b.buffer, &out.buffer];
                let (pipe, groups) = if p.m == 1 {
                    (&cache.gemv, p.rows as usize)
                } else if p.rows.is_multiple_of(32) && p.m >= 32 {
                    (
                        &cache.wide,
                        (p.rows / 32) as usize * p.m.div_ceil(32) as usize,
                    )
                } else {
                    (
                        &cache.small,
                        (p.rows / 16) as usize * p.m.div_ceil(16) as usize,
                    )
                };
                self.groups(&*q.encoder()?, pipe, &buffers, &args, groups.div_ceil(8));
                return Ok(());
            }
        }
        self.product(q, p, [&a.buffer, &b.buffer, &out.buffer])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor_engine_core::{BufferView, DType, MutableBufferView, TensorDescriptor};
    use tensor_engine_runtime::Device as RuntimeDevice;

    #[test]
    fn packed_products_reuse_and_release_weights() -> Result<(), TensorError> {
        let gpu = Device::new()?;
        if gpu.transpose_product.is_none() {
            return Ok(());
        }
        let mut gpu = gpu.with_bf16_cache(16384)?;
        let weights: Vec<_> = (0..64 * 128)
            .map(|i| if i % 128 == i / 128 { 1.001f32 } else { 0. })
            .collect();
        let a = RuntimeDevice::upload(&mut gpu, BufferView::from_slice(&weights))?;
        let sibling = RuntimeDevice::upload(&mut gpu, BufferView::from_slice(&weights))?;
        for (m, transposed) in [(1, false), (32, false), (19, true), (17, false), (33, true)] {
            let x: Vec<_> = (0..128 * m).map(|i| (i % 29) as f32).collect();
            let b = RuntimeDevice::upload(&mut gpu, BufferView::from_slice(&x))?;
            let out = gpu.graph_buffer(64 * m * 4)?;
            let mut p = Product::new(64, 128, m as u32, 0);
            p.transpose[1] = transposed.into();
            let count = gpu.dispatch_count();
            gpu.queued(|d, q| d.graph_product(q, &p, &a, &b, &out))?;
            assert_eq!(gpu.dispatch_count() - count, if m == 1 { 2 } else { 1 });
            let mut y = vec![0f32; 64 * m];
            gpu.download_output(&out, &mut MutableBufferView::from_slice(&mut y))?;
            for i in 0..64 {
                for j in 0..m {
                    assert_eq!(
                        y[i * m + j],
                        x[if transposed { j * 128 + i } else { i * m + j }]
                    );
                }
            }
        }
        let b = RuntimeDevice::upload(&mut gpu, BufferView::from_slice(&[1f32; 128]))?;
        let out = gpu.graph_buffer(64 * 4)?;
        let p = Product::new(64, 128, 1, 0);
        let mut y = [0f32; 64];
        gpu.queued(|d, q| d.graph_product(q, &p, &sibling, &b, &out))?;
        gpu.download_output(&out, &mut MutableBufferView::from_slice(&mut y))?;
        assert_eq!(y, [1.001f32; 64]);
        drop(a);
        gpu.queued(|d, q| d.graph_product(q, &p, &sibling, &b, &out))?;
        gpu.download_output(&out, &mut MutableBufferView::from_slice(&mut y))?;
        assert_eq!(y, [1f32; 64]);

        // An in-place update must discard the old packed representation.
        // The update API takes Arc even on a single Metal command queue.
        #[allow(clippy::arc_with_non_send_sync)]
        let mut sibling = Arc::new(sibling);
        let update = tensor_engine_runtime::SliceUpdate::new(
            &TensorDescriptor::new(DType::Float32, [64, 128]),
            &TensorDescriptor::new(DType::Float32, [1, 128]),
            1,
            0,
            0,
        )?;
        assert!(gpu.enqueue_update(&mut sibling, &b, update, 0)?.is_none());
        gpu.queued(|d, q| d.graph_product(q, &p, &sibling, &b, &out))?;
        gpu.download_output(&out, &mut MutableBufferView::from_slice(&mut y))?;
        assert_eq!(y[0], 128.);
        assert_eq!(y[1], 1.001);
        Ok(())
    }
}
