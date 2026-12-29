//! One Q8_0 matrix per group, selected by a group ID for each output row.
use super::*;

const ASYNC_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/grouped.ptx"));

/// Shared route table and launch geometry for one or more products.
#[derive(Clone, Copy)]
pub struct GroupLayout {
    groups: u32,
    routes: u32,
    chunks: u32,
}

impl GroupLayout {
    /// One chunk covers up to 8192 IDs. Each group may need one partial tile.
    pub fn new(routes: u32, groups: u32) -> Option<Self> {
        let chunks = routes.div_ceil(8192);
        if chunks == 0 || chunks > 65535 || !(1..=65535 - 128).contains(&groups) {
            return None;
        }
        let tiles = chunks * (128 + groups);
        tiles.checked_mul(66)?.checked_add(routes)?;
        Some(Self {
            groups,
            routes,
            chunks,
        })
    }

    /// Total u32 words including the route IDs followed by Q81Tile descriptors.
    pub fn words(self) -> usize {
        (self.routes + self.chunks * (128 + self.groups) * 66) as usize
    }

    /// One block per group in each chunk.
    pub fn prepare(self) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (1, self.groups, self.chunks),
            block_dim: (32, 4, 1),
            shared_mem_bytes: 0,
        }
    }

    /// Grid for a 64 × 128 tile. Count both halves of a paired projection.
    pub fn tiles(self, cols: u32) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (cols.div_ceil(128), 128 + self.groups, self.chunks),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        }
    }
}

/// Kernels for callers that manage packed buffers and capture their own graphs.
#[derive(Clone)]
pub struct GroupedQ81 {
    routes: CudaFunction,
    sync: CudaFunction,
    pipelined: Option<CudaFunction>,
}

impl GroupedQ81 {
    pub(super) fn load(
        context: &Arc<CudaContext>,
        module: &Arc<cudarc::driver::CudaModule>,
    ) -> Result<Self, DriverError> {
        let pipelined = if context.compute_capability()?.0 >= 8 {
            Some(
                context
                    .load_module(Ptx::from_src(ASYNC_PTX))?
                    .load_function("q81_grouped")?,
            )
        } else {
            None
        };
        Ok(Self {
            routes: module.load_function("q81_routes")?,
            sync: module.load_function("q81_grouped")?,
            pipelined,
        })
    }

    /// Arguments are the writable route table and its u32 ID count.
    /// Every ID must be below the group count used for [GroupLayout].
    pub fn routes(&self) -> &CudaFunction {
        &self.routes
    }

    /// Small products cannot amortize the initial async copies and barrier.
    pub fn uses_pipeline(&self, routes: u32) -> bool {
        routes > 4096 && self.pipelined.is_some()
    }

    /// Arguments are packed X, packed W, prepared routes, F32 output, then
    /// four u32 values (route count, routes per input row, K, N). K and N
    /// must be positive multiples of 64. W contains all groups' column-major
    /// codes followed by all scales. X uses the [Q81Gemm] row layout.
    pub fn product(&self, routes: u32) -> &CudaFunction {
        if self.uses_pipeline(routes) {
            self.pipelined.as_ref().unwrap()
        } else {
            &self.sync
        }
    }
}

/// A packed bank of equal-sized K × N matrices resident on a device.
pub struct Q81Bank {
    matrix: DeviceMatrix,
    groups: u32,
    k: u32,
    n: u32,
}

impl Device {
    /// Grouped product kernels for custom CUDA graphs on this device.
    pub fn grouped_q81(&self) -> &GroupedQ81 {
        &self.grouped
    }

    /// Upload constant Q8_0 weights with shape `[groups, K, N]`. Each group
    /// is column-major, with the same blocks as [Device::upload_q81].
    pub fn upload_grouped_q81(&self, bank: &TensorBatch<'_>) -> Result<Q81Bank, TensorError> {
        let &[groups, k, n] = bank.descriptor.shape.as_slice() else {
            return Err(error(ErrorCode::UnsupportedRank, "expected [groups, K, N]"));
        };
        if !(1..=65535 - 128).contains(&groups)
            || k == 0
            || k / 32 > u32::MAX as usize / 36
            || n == 0
            || !k.is_multiple_of(64)
            || !n.is_multiple_of(64)
        {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "invalid group count or incomplete 64-wide tile",
            ));
        }
        let mut flat = bank.clone();
        flat.descriptor.shape = vec![k, groups.checked_mul(n).ok_or_else(overflow)?];
        Ok(Q81Bank {
            groups: to_u32(groups)?,
            k: to_u32(k)?,
            n: to_u32(n)?,
            matrix: self.upload_q81(&flat)?,
        })
    }

    /// For each ID i compute `X[i / repeats] × W[ids[i]]`. Input rows
    /// are contiguous, with K Float32 values each. IDs are in row order
    /// with the same positive number of selections per input. Returns
    /// `ids.len() × N` Float32 values in the original order.
    pub fn grouped_matmul_q81(
        &self,
        x: &[f32],
        bank: &Q81Bank,
        ids: &[u32],
    ) -> Result<Vec<f32>, TensorError> {
        let out = self.grouped_matmul_q81_device(x, bank, ids)?;
        self.stream
            .clone_dtoh(out.values())
            .map_err(|e| driver_error("download grouped output", &e))
    }

    /// Like [Device::grouped_matmul_q81], but leave the contiguous F32
    /// result on the graph stream. The shape is [ids.len(), N], or
    /// [input rows, selections per row, N] without a copy. Pass the
    /// buffer directly to [tensor_engine_runtime::Device::enqueue] on
    /// this device. Only read back the final result of the pipeline.
    pub fn grouped_matmul_q81_device(
        &self,
        x: &[f32],
        bank: &Q81Bank,
        ids: &[u32],
    ) -> Result<GraphBuffer, TensorError> {
        let Buffer::Q81(w) = &bank.matrix.buffer else {
            unreachable!()
        };
        if !Arc::ptr_eq(w.stream(), &self.stream) {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "grouped weights belong to another stream",
            ));
        }
        let count = to_u32(x.len())?;
        let pairs = to_u32(ids.len())?;
        let rows = count / bank.k;
        if rows == 0 || !count.is_multiple_of(bank.k) || pairs == 0 || !pairs.is_multiple_of(rows) {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "invalid grouped input or route count",
            ));
        }
        if ids.iter().any(|&id| id >= bank.groups) {
            return Err(error(
                ErrorCode::IndexOutOfRange,
                "group ID outside weight bank",
            ));
        }
        let layout = GroupLayout::new(pairs, bank.groups).ok_or_else(overflow)?;
        let len = pairs.checked_mul(bank.n).ok_or_else(overflow)?;
        let repeats = pairs / rows;
        let data = self.pack_q81(x, count, bank.k)?;
        let mut routes = self
            .stream
            .alloc_zeros::<u32>(layout.words())
            .map_err(|e| driver_error("allocate routes", &e))?;
        self.stream
            .memcpy_htod(ids, &mut routes.slice_mut(..ids.len()))
            .map_err(|e| driver_error("upload group IDs", &e))?;
        let mut prepare = self.stream.launch_builder(self.grouped.routes());
        prepare.arg(&mut routes).arg(&pairs);
        // SAFETY: checked IDs and storage for every chunk, including empty groups.
        unsafe { prepare.launch(layout.prepare()) }
            .map_err(|e| driver_error("prepare grouped product", &e))?;
        // SAFETY: each valid route writes a complete row before subsequent use.
        let mut out = unsafe { self.stream.alloc::<f32>(len as usize) }
            .map_err(|e| driver_error("allocate grouped output", &e))?;
        let mut product = self.stream.launch_builder(self.grouped.product(pairs));
        product
            .arg(&data)
            .arg(w)
            .arg(&routes)
            .arg(&mut out)
            .arg(&pairs)
            .arg(&repeats)
            .arg(&bank.k)
            .arg(&bank.n);
        // SAFETY: K and N are multiples of 64. Every route maps to a stored
        // input row and a validated group on this stream.
        unsafe { product.launch(layout.tiles(bank.n)) }
            .map_err(|e| driver_error("grouped GEMM", &e))?;
        Ok(GraphBuffer::from_values(out))
    }
}
