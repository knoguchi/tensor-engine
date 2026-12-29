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
    checked_ids: CudaFunction,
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
            checked_ids: module.load_function("q81_checked_ids")?,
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
        let count = to_u32(x.len())?;
        let pairs = to_u32(ids.len())?;
        let layout = self.grouped_layout(bank, count, pairs)?;
        if ids.iter().any(|&id| id >= bank.groups) {
            return Err(error(
                ErrorCode::IndexOutOfRange,
                "group ID outside weight bank",
            ));
        }
        let data = self.pack_q81(x, count, bank.k)?;
        let mut routes = self.route_buffer(layout)?;
        self.stream
            .memcpy_htod(ids, &mut routes.slice_mut(..ids.len()))
            .map_err(|e| driver_error("upload group IDs", &e))?;
        self.run_grouped(bank, layout, count, data, routes)
    }

    /// Queue a grouped product with contiguous F32 activations and UInt32
    /// IDs in graph buffers from this device. The layout and selection order
    /// match [Device::grouped_matmul_q81_device]. Both buffers remain reusable.
    ///
    /// IDs are checked on the GPU. Call [tensor_engine_runtime::Device::finish]
    /// before accepting results and discard them on error. Out-of-range IDs
    /// report [ErrorCode::IndexOutOfRange] at that boundary.
    pub fn enqueue_grouped_q81(
        &mut self,
        x: &GraphBuffer,
        bank: &Q81Bank,
        ids: &GraphBuffer,
    ) -> Result<GraphBuffer, TensorError> {
        self.enqueue_grouped_q81_chain(x, &[(bank, ids)])
    }

    /// Queue one or more grouped products without host transfers between stages.
    /// Each stage takes a bank and its own contiguous UInt32 ID buffer. Each
    /// selection produces one input row for the next stage, whose K must equal
    /// the previous N. Only the final F32 buffer is returned.
    ///
    /// Shapes and stream ownership are checked before launching any stage.
    /// As with [Device::enqueue_grouped_q81], check IDs at finish and discard
    /// the entire result if any stage reported an invalid ID.
    pub fn enqueue_grouped_q81_chain(
        &mut self,
        x: &GraphBuffer,
        stages: &[(&Q81Bank, &GraphBuffer)],
    ) -> Result<GraphBuffer, TensorError> {
        let words = |input: &GraphBuffer| {
            if !input.is_on(self) || !input.byte_len().is_multiple_of(4) {
                return Err(error(
                    ErrorCode::InvalidBuffer,
                    "expected whole words on the grouped product stream",
                ));
            }
            to_u32(input.byte_len() / 4)
        };
        let (&(first, ids), rest) = stages
            .split_first()
            .ok_or_else(|| error(ErrorCode::ShapeMismatch, "empty grouped product chain"))?;
        let first_layout = self.grouped_layout(first, words(x)?, words(ids)?)?;
        let mut previous = (first.n, first_layout.routes);
        let mut layouts = Vec::with_capacity(rest.len());
        for &(bank, indices) in rest {
            let (width, rows) = previous;
            if width != bank.k {
                return Err(error(
                    ErrorCode::ShapeMismatch,
                    "incompatible grouped product widths",
                ));
            }
            let pairs = words(indices)?;
            // The preceding layout already checked rows * width.
            layouts.push(self.grouped_layout(bank, rows * width, pairs)?);
            previous = (bank.n, pairs);
        }
        let mut result = self.enqueue_grouped_stage(x, first, ids, first_layout)?;
        for (&(bank, indices), layout) in rest.iter().zip(layouts) {
            result = self.enqueue_grouped_stage(&result, bank, indices, layout)?;
        }
        Ok(result)
    }

    /// Sum all final selections for each original input row on the graph stream.
    /// Returns contiguous F32 rows of the last bank's output width. If stages
    /// expand rows more than once, each sum includes all descendants in order.
    /// Check [tensor_engine_runtime::Device::finish] before accepting results.
    pub fn enqueue_grouped_q81_chain_sum(
        &mut self,
        x: &GraphBuffer,
        stages: &[(&Q81Bank, &GraphBuffer)],
    ) -> Result<GraphBuffer, TensorError> {
        let products = self.enqueue_grouped_q81_chain(x, stages)?;
        // The chain checks a nonempty stage list and whole rows. Each stage
        // expands every row by the same positive factor, preserving order.
        let rows = x.values().len() / stages[0].0.k as usize;
        let width = stages[stages.len() - 1].0.n;
        let count = rows * width as usize;
        let selections = products.values().len() / count;
        if selections == 1 {
            return Ok(products);
        }
        let mut sums = GraphBuffer::uninit(&self.stream, count * 4)?;
        self.launch_reduce_sum(
            &products,
            &mut sums,
            to_u32(count)?,
            to_u32(selections)?,
            width,
        )?;
        Ok(sums)
    }

    fn enqueue_grouped_stage(
        &mut self,
        x: &GraphBuffer,
        bank: &Q81Bank,
        ids: &GraphBuffer,
        layout: GroupLayout,
    ) -> Result<GraphBuffer, TensorError> {
        let count = (x.byte_len() / 4) as u32;
        let pairs = layout.routes;
        let data = self.pack_q81_device(x.values(), count, bank.k)?;
        let mut routes = self.route_buffer(layout)?;
        let mut copy = self.stream.launch_builder(&self.grouped.checked_ids);
        copy.arg(ids.values())
            .arg(&mut routes)
            .arg(&mut self.status)
            .arg(&pairs)
            .arg(&bank.groups);
        // SAFETY: each ID occupies one complete 32-bit word. The kernel writes
        // the first pairs words of routes and one sticky graph status word.
        unsafe { copy.launch(LaunchConfig::for_num_elems(pairs)) }
            .map_err(|e| driver_error("validate grouped IDs", &e))?;
        self.check_status = true;
        self.run_grouped(bank, layout, count, data, routes)
    }

    fn grouped_layout(
        &self,
        bank: &Q81Bank,
        count: u32,
        pairs: u32,
    ) -> Result<GroupLayout, TensorError> {
        let Buffer::Q81(w) = &bank.matrix.buffer else {
            unreachable!()
        };
        if !Arc::ptr_eq(w.stream(), &self.stream) {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "grouped weights belong to another stream",
            ));
        }
        let rows = count / bank.k;
        if rows == 0 || !count.is_multiple_of(bank.k) || pairs == 0 || !pairs.is_multiple_of(rows) {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "invalid grouped input or route count",
            ));
        }
        pairs.checked_mul(bank.n).ok_or_else(overflow)?;
        GroupLayout::new(pairs, bank.groups).ok_or_else(overflow)
    }

    fn route_buffer(&self, layout: GroupLayout) -> Result<CudaSlice<u32>, TensorError> {
        self.stream
            .alloc_zeros::<u32>(layout.words())
            .map_err(|e| driver_error("allocate routes", &e))
    }

    fn run_grouped(
        &self,
        bank: &Q81Bank,
        layout: GroupLayout,
        count: u32,
        data: CudaSlice<u8>,
        mut routes: CudaSlice<u32>,
    ) -> Result<GraphBuffer, TensorError> {
        let Buffer::Q81(w) = &bank.matrix.buffer else {
            unreachable!()
        };
        let pairs = layout.routes;
        let repeats = pairs / (count / bank.k);
        let len = pairs * bank.n;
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
