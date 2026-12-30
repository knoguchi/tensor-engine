//! One Q8_0 matrix per group, selected by a group ID for each output row.
use super::strided::Adders;
use super::*;

// The first size where fused sums won at all tested depths on black.
// Count original input rows, not the expanded route count.
fn fuse_sum(rows: usize) -> bool {
    rows >= 1024
}

#[test]
fn sum_boundary() {
    assert!(!fuse_sum(1023));
    assert!(fuse_sum(1024));
}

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
    pack_rows: CudaFunction,
    checked_ids: CudaFunction,
    routes: CudaFunction,
    sync: Products,
    pipelined: Option<Products>,
}

#[derive(Clone)]
struct Products {
    plain: CudaFunction,
    sum: CudaFunction,
    weighted: CudaFunction,
}

impl Products {
    fn load(module: &Arc<cudarc::driver::CudaModule>) -> Result<Self, DriverError> {
        Ok(Self {
            plain: module.load_function("q81_grouped")?,
            sum: module.load_function("q81_grouped_sum")?,
            weighted: module.load_function("q81_grouped_weighted_sum")?,
        })
    }
}

impl GroupedQ81 {
    pub(super) fn load(
        context: &Arc<CudaContext>,
        module: &Arc<cudarc::driver::CudaModule>,
    ) -> Result<Self, DriverError> {
        let pipelined = if context.compute_capability()?.0 >= 8 {
            Some(Products::load(
                &context.load_module(Ptx::from_src(ASYNC_PTX))?,
            )?)
        } else {
            None
        };
        Ok(Self {
            pack_rows: module.load_function("pack_grouped_rows")?,
            checked_ids: module.load_function("q81_checked_ids")?,
            routes: module.load_function("q81_routes")?,
            sync: Products::load(module)?,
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
        &self.products(routes).plain
    }

    /// Like [Self::product], with two additional arguments: selections per
    /// output row (u32, divides routes) and one F32 multiplier per route.
    /// Zero the F32 output (routes / selections × N) before launching.
    pub fn weighted_sum(&self, routes: u32) -> &CudaFunction {
        &self.products(routes).weighted
    }

    fn products(&self, routes: u32) -> &Products {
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

impl Q81Bank {
    /// The direct warmup for graph capture multiplies each selected row
    /// by one K × N matrix, including in the fused final stage.
    pub(super) fn warmup_macs(&self, pairs: usize) -> u128 {
        pairs as u128 * self.k as u128 * self.n as u128
    }
}

/// Reusable intermediate products and packed activations for grouped chains.
/// Scratch grows as needed. Borrowed outputs use an exact-size buffer.
/// Use one workspace per graph stream. Every call recomputes values and routes.
#[derive(Default)]
pub struct GroupedWorkspace {
    product: Option<GraphBuffer>,
    pub(super) output: Option<GraphBuffer>,
    routes: Option<CudaSlice<u32>>,
    packed: Option<CudaSlice<u8>>,
}

#[derive(Default, Clone, Copy)]
pub(super) struct ScratchSize {
    product: usize,
    packed: usize,
    routes: usize,
}

impl ScratchSize {
    pub(super) fn bytes(self) -> usize {
        self.product * 4 + self.packed + self.routes * 4
    }

    pub(super) fn include(&mut self, other: Self) {
        self.product = self.product.max(other.product);
        self.packed = self.packed.max(other.packed);
        self.routes = self.routes.max(other.routes);
    }
}

impl GroupedWorkspace {
    pub(super) fn scratch_size(&self) -> ScratchSize {
        ScratchSize {
            product: self.product.as_ref().map_or(0, |x| x.values().len()),
            packed: self.packed.as_ref().map_or(0, |x| x.len()),
            routes: self.routes.as_ref().map_or(0, |x| x.len()),
        }
    }

    /// Bytes held between calls, excluding CUDA allocator overhead.
    pub fn bytes(&self) -> usize {
        self.scratch_size().bytes() + self.output.as_ref().map_or(0, GraphBuffer::byte_len)
    }

    fn stream(&self) -> Option<&Arc<CudaStream>> {
        self.product
            .as_ref()
            .or(self.output.as_ref())
            .map(|x| x.values().stream())
            .or_else(|| self.routes.as_ref().map(|x| x.stream()))
            .or_else(|| self.packed.as_ref().map(|x| x.stream()))
    }
}

impl Drop for GroupedWorkspace {
    fn drop(&mut self) {
        if let Some(stream) = self.stream() {
            prepare_to_free(stream);
        }
    }
}

struct Target {
    selections: u32,
    spare: Option<GraphBuffer>,
}

enum Reduction {
    None,
    Ordered,
    Fused,
    Auto,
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
        self.prepare_grouped(layout, &mut routes)?;
        self.run_grouped(
            bank,
            layout,
            count,
            &data,
            &routes,
            Target {
                selections: 1,
                spare: None,
            },
        )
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
        self.grouped_chain(x, stages, Reduction::None, None, None)
    }

    fn grouped_chain(
        &mut self,
        x: &GraphBuffer,
        stages: &[(&Q81Bank, &GraphBuffer)],
        reduction: Reduction,
        mut workspace: Option<&mut GroupedWorkspace>,
        mut output: Option<GraphBuffer>,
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
        let count = words(x)?;
        let first_layout = self.grouped_layout(first, count, words(ids)?)?;
        let original_rows = count / first.k;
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
        if workspace
            .as_ref()
            .and_then(|w| w.stream())
            .is_some_and(|s| !Arc::ptr_eq(s, &self.stream))
            || output.as_ref().is_some_and(|out| !out.is_on(self))
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "grouped workspace belongs to another stream",
            ));
        }
        let selections = match reduction {
            Reduction::None => 1,
            _ => previous.1 / original_rows,
        };
        let ordered = selections > 1
            && match reduction {
                Reduction::Ordered => true,
                Reduction::Auto => !fuse_sum(original_rows as usize),
                _ => false,
            };
        let output_count = previous.1 / selections * previous.0;
        // Only the shared I/O cache sets a shorter logical output length.
        // Ordinary borrowed outputs still require an exact allocation.
        output = output.filter(|x| x.byte_len() == output_count as usize * 4);
        let spare = workspace.as_mut().and_then(|w| w.packed.take());
        let mut data = self.pack_q81_device(x.values(), count, first.k, spare)?;
        let spare = workspace.as_mut().and_then(|w| w.routes.take());
        let mut routes = self.checked_routes(ids, first_layout, spare)?;
        let mut current = (ids, first.groups);
        let mut count = count;
        let layouts = std::iter::once(first_layout).chain(layouts);
        for (i, (&(bank, indices), layout)) in stages.iter().zip(layouts).enumerate() {
            // Only identical ID buffers and group counts within this call
            // can share the contents of a prepared table.
            if !std::ptr::eq(current.0, indices) || current.1 != bank.groups {
                routes = self.checked_routes(indices, layout, Some(routes))?;
                current = (indices, bank.groups);
            }
            let last = i + 1 == stages.len();
            let target = if last && !ordered {
                Target {
                    selections,
                    spare: output.take(),
                }
            } else {
                Target {
                    selections: 1,
                    spare: workspace.as_mut().and_then(|w| w.product.take()),
                }
            };
            let result = self.run_grouped(bank, layout, count, &data, &routes, target)?;
            count = layout.routes * bank.n;
            if last {
                if let Some(w) = &mut workspace {
                    w.packed = Some(data);
                    w.routes = Some(routes);
                }
                if !ordered {
                    return Ok(result);
                }
                let mut sums = match output {
                    Some(buffer) => buffer,
                    None => GraphBuffer::uninit(&self.stream, output_count as usize * 4)?,
                };
                let adders = Adders::Thread;
                self.launch_reduce_sum(
                    &result,
                    &mut sums,
                    output_count,
                    selections,
                    bank.n,
                    adders,
                )?;
                if let Some(w) = workspace {
                    w.product = Some(result);
                }
                return Ok(sums);
            }
            // The next pack follows the GEMM on the same stream. It may
            // overwrite the old activation storage, even within one call.
            data = self.pack_grouped_rows(result.values(), count, bank.n, Some(data))?;
            if let Some(w) = &mut workspace {
                w.product = Some(result);
            }
        }
        unreachable!("validated nonempty chain")
    }

    /// Sum all final selections for each original input row on the graph stream.
    /// Returns contiguous F32 rows of the last bank's output width. If stages
    /// expand rows more than once, each sum includes all descendants. Below
    /// 1024 original rows use an ordered reduction. Larger batches use F32
    /// atomic additions, whose rounding may vary between launches.
    /// Check [tensor_engine_runtime::Device::finish] before accepting results.
    pub fn enqueue_grouped_q81_chain_sum(
        &mut self,
        x: &GraphBuffer,
        stages: &[(&Q81Bank, &GraphBuffer)],
    ) -> Result<GraphBuffer, TensorError> {
        self.grouped_chain(x, stages, Reduction::Auto, None, None)
    }

    /// Like [Device::enqueue_grouped_q81_chain_sum], retaining temporary
    /// storage across calls on this stream. Check finish for deferred ID errors.
    pub fn enqueue_grouped_q81_chain_sum_with_workspace(
        &mut self,
        x: &GraphBuffer,
        stages: &[(&Q81Bank, &GraphBuffer)],
        workspace: &mut GroupedWorkspace,
    ) -> Result<GraphBuffer, TensorError> {
        self.grouped_chain(x, stages, Reduction::Auto, Some(workspace), None)
    }

    /// Queue a summed chain and borrow its exact-size output from the workspace.
    /// After warmup, repeating the same shapes requires no device allocations.
    /// The borrow prevents overwriting a live result. Enqueue consumers on the
    /// same stream and check finish for deferred ID errors before accepting data.
    pub fn enqueue_grouped_q81_chain_sum_borrowed<'a>(
        &mut self,
        x: &GraphBuffer,
        stages: &[(&Q81Bank, &GraphBuffer)],
        workspace: &'a mut GroupedWorkspace,
    ) -> Result<&'a GraphBuffer, TensorError> {
        let output = workspace.output.take();
        let result = self.grouped_chain(x, stages, Reduction::Auto, Some(workspace), output)?;
        Ok(workspace.output.insert(result))
    }

    /// Force atomic sums to avoid the expanded final output even for short
    /// batches. Check finish for deferred ID errors before accepting results.
    pub fn enqueue_grouped_q81_chain_sum_fused(
        &mut self,
        x: &GraphBuffer,
        stages: &[(&Q81Bank, &GraphBuffer)],
    ) -> Result<GraphBuffer, TensorError> {
        self.grouped_chain(x, stages, Reduction::Fused, None, None)
    }

    /// Sum in selection order for reproducibility. This retains all final
    /// selections until the separate reduction kernel has consumed them.
    pub fn enqueue_grouped_q81_chain_sum_ordered(
        &mut self,
        x: &GraphBuffer,
        stages: &[(&Q81Bank, &GraphBuffer)],
    ) -> Result<GraphBuffer, TensorError> {
        self.grouped_chain(x, stages, Reduction::Ordered, None, None)
    }

    fn pack_grouped_rows(
        &self,
        x: &CudaSlice<f32>,
        count: u32,
        k: u32,
        spare: Option<CudaSlice<u8>>,
    ) -> Result<CudaSlice<u8>, TensorError> {
        let len = count as usize / 32 * 36;
        let mut packed = match spare.filter(|x| x.len() >= len) {
            Some(buffer) => buffer,
            // SAFETY: one eight-lane subgroup writes 36 bytes before consumption.
            None => unsafe { self.stream.alloc::<u8>(len) }
                .map_err(|e| driver_error("allocate grouped rows", &e))?,
        };
        let mut pack = self.kernel_stream().launch_builder(&self.grouped.pack_rows);
        pack.arg(x).arg(&mut packed).arg(&count).arg(&k);
        // SAFETY: intermediate products are aligned CUDA allocations with
        // count values. Each row has a positive multiple of 64 elements.
        unsafe { pack.launch(LaunchConfig::for_num_elems(count / 4)) }
            .map_err(|e| driver_error("pack grouped rows", &e))?;
        Ok(packed)
    }

    fn checked_routes(
        &mut self,
        ids: &GraphBuffer,
        layout: GroupLayout,
        spare: Option<CudaSlice<u32>>,
    ) -> Result<CudaSlice<u32>, TensorError> {
        let pairs = layout.routes;
        let mut routes = match spare.filter(|r| r.len() >= layout.words()) {
            Some(mut r) => {
                self.kernel_stream()
                    .memset_zeros(&mut r.slice_mut(..layout.words()))
                    .map_err(|e| driver_error("clear grouped routes", &e))?;
                r
            }
            None => self.route_buffer(layout)?,
        };
        let stream = self.kernel_stream().clone();
        let mut copy = stream.launch_builder(&self.grouped.checked_ids);
        copy.arg(ids.values())
            .arg(&mut routes)
            .arg(&mut self.status)
            .arg(&pairs)
            .arg(&layout.groups);
        // SAFETY: each ID occupies one complete 32-bit word. The kernel writes
        // the first pairs words of routes and one sticky graph status word.
        unsafe { copy.launch(LaunchConfig::for_num_elems(pairs)) }
            .map_err(|e| driver_error("validate grouped IDs", &e))?;
        self.check_status = true;
        self.prepare_grouped(layout, &mut routes)?;
        Ok(routes)
    }

    // A smaller ordered shape can need more product space than a fused one.
    pub(super) fn grouped_size(
        &self,
        stages: &[(&Q81Bank, usize)],
        elements: usize,
        lengths: &[usize],
    ) -> Result<(ScratchSize, usize), TensorError> {
        let mut product = 0;
        let mut packed = 0;
        let mut routes = 0;
        let mut count = to_u32(elements)?;
        let mut width = stages[0].0.k;
        let rows = count / width;
        for (i, &(bank, slot)) in stages.iter().enumerate() {
            if bank.k != width {
                return Err(error(
                    ErrorCode::ShapeMismatch,
                    "incompatible grouped product widths",
                ));
            }
            let pairs =
                to_u32(*lengths.get(slot).ok_or_else(|| {
                    error(ErrorCode::IndexOutOfRange, "missing grouped ID buffer")
                })?)?;
            let layout = self.grouped_layout(bank, count, pairs)?;
            routes = routes.max(layout.words());
            packed = packed.max(count as usize / 32 * 36);
            width = bank.n;
            count = pairs * width; // checked by grouped_layout
            if i + 1 < stages.len() || (pairs > rows && !fuse_sum(rows as usize)) {
                product = product.max(count as usize);
            }
        }

        let entry_bytes = lengths
            .iter()
            .try_fold(elements, |n, &len| n.checked_add(len))
            .and_then(|n| n.checked_add((rows * width) as usize))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(overflow)?;
        Ok((
            ScratchSize {
                product,
                packed,
                routes,
            },
            entry_bytes,
        ))
    }

    pub(super) fn grouped_scratch(
        &self,
        size: ScratchSize,
    ) -> Result<GroupedWorkspace, TensorError> {
        let ScratchSize {
            product,
            packed,
            routes,
        } = size;
        let mut scratch = GroupedWorkspace::default();
        if product > 0 {
            scratch.product = Some(GraphBuffer::uninit(&self.stream, product * 4)?);
        }
        if packed > 0 {
            // SAFETY: each pack kernel writes the complete active prefix
            // before its product consumes it. Spare capacity is never read.
            scratch.packed = Some(
                unsafe { self.stream.alloc::<u8>(packed) }
                    .map_err(|e| driver_error("reserve grouped activations", &e))?,
            );
        }
        if routes > 0 {
            // SAFETY: checked_routes clears the active range on every use.
            scratch.routes = Some(
                unsafe { self.stream.alloc::<u32>(routes) }
                    .map_err(|e| driver_error("reserve grouped routes", &e))?,
            );
        }
        Ok(scratch)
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

    fn prepare_grouped(
        &self,
        layout: GroupLayout,
        routes: &mut CudaSlice<u32>,
    ) -> Result<(), TensorError> {
        let pairs = layout.routes;
        let mut prepare = self.kernel_stream().launch_builder(self.grouped.routes());
        prepare.arg(routes).arg(&pairs);
        // SAFETY: checked IDs and storage for every chunk, including empty groups.
        unsafe { prepare.launch(layout.prepare()) }
            .map_err(|e| driver_error("prepare grouped product", &e))?;
        Ok(())
    }

    fn run_grouped(
        &self,
        bank: &Q81Bank,
        layout: GroupLayout,
        count: u32,
        data: &CudaSlice<u8>,
        routes: &CudaSlice<u32>,
        target: Target,
    ) -> Result<GraphBuffer, TensorError> {
        let Buffer::Q81(w) = &bank.matrix.buffer else {
            unreachable!()
        };
        let pairs = layout.routes;
        let repeats = pairs / (count / bank.k);
        let Target { selections, spare } = target;
        let len = (pairs / selections * bank.n) as usize;
        let mut out = match spare.filter(|x| x.values().len() >= len) {
            Some(buffer) => buffer,
            None => GraphBuffer::uninit(&self.stream, len * 4)?,
        };
        let kernel = if selections == 1 {
            self.grouped.product(pairs)
        } else {
            // A fused sum accumulates into the destination with atomic adds.
            self.kernel_stream()
                .memset_zeros(&mut out.values_mut().slice_mut(..len))
                .map_err(|e| driver_error("clear grouped sums", &e))?;
            &self.grouped.products(pairs).sum
        };
        let mut product = self.kernel_stream().launch_builder(kernel);
        product
            .arg(data)
            .arg(w)
            .arg(routes)
            .arg(out.values_mut())
            .arg(&pairs)
            .arg(&repeats)
            .arg(&bank.k)
            .arg(&bank.n);
        if selections > 1 {
            product.arg(&selections);
        }
        // SAFETY: K and N are multiples of 64. Every route maps to a stored
        // input row and a validated group on this stream.
        unsafe { product.launch(layout.tiles(bank.n)) }
            .map_err(|e| driver_error("grouped GEMM", &e))?;
        Ok(out)
    }
}

#[test]
#[ignore = "requires CUDA"]
fn grouped_pack_matches_scalar_bytes() {
    let gpu = Device::new().unwrap();
    for k in [64, 192, 512, 1024] {
        let count = 5 * k;
        let x: Vec<_> = (0..count)
            .map(|i| {
                if i < 32 {
                    0.0
                } else {
                    ((i * 37 % 263) as f32 - 131.) / 7.
                }
            })
            .collect();
        let x = gpu.stream.clone_htod(&x).unwrap();
        let scalar = gpu.pack_q81_device(&x, count, k, None).unwrap();
        let vector = gpu.pack_grouped_rows(&x, count, k, None).unwrap();
        assert_eq!(
            gpu.stream.clone_dtoh(&scalar).unwrap(),
            gpu.stream.clone_dtoh(&vector).unwrap()
        );
    }
}
