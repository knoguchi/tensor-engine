//! Dense Q8_1 activations times Q8_0 weights. The public matrix API
//! owns packing. A graph that already has packed buffers can skip it.
use super::*;

/// Tensor Core kernels bound to a CUDA context, suitable for graph capture.
#[derive(Clone)]
pub struct Q81Gemm {
    small: CudaFunction,
    medium: CudaFunction,
    large: CudaFunction,
    tail: CudaFunction,
    split: CudaFunction,
    pack: CudaFunction,
}

impl Q81Gemm {
    pub(super) fn load(
        load: impl Fn(&str) -> Result<CudaFunction, TensorError>,
    ) -> Result<Self, TensorError> {
        Ok(Self {
            small: load("q81_dense_32x32")?,
            medium: load("q81_dense_32x64")?,
            large: load("q81_dense_64x128")?,
            tail: load("q81_matrix")?,
            split: load("split_q80")?,
            pack: load("quantize_q81")?,
        })
    }

    /// Select a launch for packed, contiguous operands. Arguments in order
    /// are X, W, F32 output, and M, K, N as u32. Each X row stores K codes
    /// then K/32 binary16 (scale, sum) pairs. W stores N columns of K codes
    /// followed by N × K/32 binary16 scales in the same order. The output
    /// is M × N row-major. Use separate, 16-byte aligned device allocations.
    pub fn select(&self, m: u32, k: u32, n: u32) -> Option<(&CudaFunction, LaunchConfig)> {
        if m == 0 || n == 0 || k == 0 || !k.is_multiple_of(32) || (k / 32).checked_mul(36).is_none()
        {
            return None;
        }
        let (kernel, rows, cols, warps) = if !k.is_multiple_of(128) || !n.is_multiple_of(32) {
            (&self.tail, 32, 32, 16)
        } else if m <= 128 || !n.is_multiple_of(64) {
            (&self.small, 32, 32, 8)
        } else if m <= 512 || !n.is_multiple_of(128) {
            (&self.medium, 32, 64, 8)
        } else {
            (&self.large, 64, 128, 8)
        };
        let z = m.div_ceil(rows);
        (z <= 65535).then_some((
            kernel,
            LaunchConfig {
                grid_dim: (n.div_ceil(cols), 1, z),
                block_dim: (32, warps, 1),
                shared_mem_bytes: 0,
            },
        ))
    }
}

impl Device {
    /// Packed Q8_1 × Q8_0 launch selection for custom graphs on this device.
    pub fn q81_gemm(&self) -> &Q81Gemm {
        &self.q81
    }

    /// Upload a constant Q8_0 matrix for repeated use with [Device::matmul].
    /// This opts into Q8_1 activation rounding (nearest, ties away from zero)
    /// and binary16 scales. Use [Device::upload] for the CPU rounding rules.
    /// Packing briefly requires a second allocation of the same size.
    pub fn upload_q81(&self, matrix: &TensorBatch<'_>) -> Result<DeviceMatrix, TensorError> {
        if matrix.descriptor.encoding != Encoding::Q8_0 {
            return Err(error(ErrorCode::UnsupportedDType, "expected Q8_0 weights"));
        }
        let mut result = self.upload(matrix)?;
        let Buffer::Q8(raw) = &result.buffer else {
            unreachable!()
        };
        let count = raw.len() / Q8_BLOCK_BYTES;
        if count == 0 {
            return Err(error(ErrorCode::ShapeMismatch, "empty Q8_0 matrix"));
        }
        let words = to_u32(count * 16)?;
        let blocks = words / 16;
        // SAFETY: split_q80 writes every code and scale before consumption.
        let mut packed = unsafe { self.stream.alloc::<u8>(raw.len()) }
            .map_err(|e| driver_error("allocate packed weights", &e))?;
        let mut launch = self.stream.launch_builder(&self.q81.split);
        launch.arg(raw).arg(&mut packed).arg(&blocks);
        // SAFETY: 16 threads split each validated 34-byte block.
        unsafe { launch.launch(LaunchConfig::for_num_elems(words)) }
            .map_err(|e| driver_error("split Q8_0 blocks", &e))?;
        result.buffer = Buffer::Q81(packed);
        Ok(result)
    }

    pub(super) fn pack_q81(
        &self,
        values: &[f32],
        count: u32,
        k: u32,
    ) -> Result<CudaSlice<u8>, TensorError> {
        let x = self.upload_values(values)?;
        self.pack_q81_device(&x, count, k, None)
    }

    pub(super) fn pack_q81_device(
        &self,
        x: &CudaSlice<f32>,
        count: u32,
        k: u32,
        spare: Option<CudaSlice<u8>>,
    ) -> Result<CudaSlice<u8>, TensorError> {
        debug_assert!(x.len() >= count as usize);
        let len = count as usize / 32 * 36;
        let mut packed = match spare.filter(|x| x.len() >= len) {
            Some(buffer) => buffer,
            // SAFETY: one warp initializes all 36 bytes per group before GEMM.
            None => unsafe { self.stream.alloc::<u8>(len) }
                .map_err(|e| driver_error("allocate Q8_1 rows", &e))?,
        };
        let mut pack = self.kernel_stream().launch_builder(&self.q81.pack);
        pack.arg(x).arg(&mut packed).arg(&count).arg(&k);
        // SAFETY: K is a multiple of 32 and the count covers whole warps.
        unsafe { pack.launch(LaunchConfig::for_num_elems(count)) }
            .map_err(|e| driver_error("quantize Q8_1", &e))?;
        Ok(packed)
    }

    pub(super) fn run_q81(
        &self,
        values: &[f32],
        weights: &CudaSlice<u8>,
        dims: Dims,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        if !Arc::ptr_eq(weights.stream(), &self.stream) {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "packed weights belong to another stream",
            ));
        }
        // Constant LHS batches repeat a complete matrix. Compute it once.
        let (m, k, n) = (dims.stored_rows, dims.n, dims.m);
        let (kernel, grid) = self.q81.select(m, k, n).ok_or_else(overflow)?;
        let count = m.checked_mul(k).ok_or_else(overflow)?;
        let packed = self.pack_q81(values, count, k)?;
        // SAFETY: the selected product writes all M × N values.
        let mut out = unsafe { self.stream.alloc::<f32>(m as usize * n as usize) }
            .map_err(|e| driver_error("allocate Q8_1 output", &e))?;
        let mut product = self.stream.launch_builder(kernel);
        product
            .arg(&packed)
            .arg(weights)
            .arg(&mut out)
            .arg(&m)
            .arg(&k)
            .arg(&n);
        // SAFETY: upload and matmul checked both shapes. The kernel masks
        // incomplete tiles and all three buffers are on this stream.
        unsafe { product.launch(grid) }.map_err(|e| driver_error("multiply Q8_1 by Q8_0", &e))?;
        let host = self
            .stream
            .clone_dtoh(&out)
            .map_err(|e| driver_error("download Q8_1 result", &e))?;
        // SAFETY: matmul checked the output length and each slot is written.
        for batch in unsafe { output.data.as_uninit_slice::<f32>()? }.chunks_exact_mut(host.len()) {
            for (dst, &v) in batch.iter_mut().zip(&host) {
                dst.write(v);
            }
        }
        Ok(())
    }
}
