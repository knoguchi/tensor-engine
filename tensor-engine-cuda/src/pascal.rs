use super::{
    Arc, CudaFunction, CudaSlice, CudaStream, DType, Encoding, ErrorCode, LaunchConfig, Ptx,
    PushKernelArg, TensorError, driver_error, error, open_context,
};
use std::{cell::RefCell, collections::HashMap};
use tensor_engine_core::BufferView;
use tensor_engine_ir::{BinaryOp, Node, ResolvedGraph, ValueId};
use tensor_engine_runtime::strided::{self, Strided, ViewReduction};
use tensor_engine_runtime::{Device, DeviceOp, Fusion, Replacement};

/// Small, synchronous driver-only backend for SM 6.1 and newer.
/// Supports Float32 addition, rank-2 products with a shared right matrix,
/// slices, transposes and line reductions. Use strict backend planning to
/// reject unsupported operations.
pub struct PascalDevice {
    stream: Arc<CudaStream>,
    lines: CudaFunction,
    add: CudaFunction,
    matmul: CudaFunction,
    compact: CudaFunction,
    lookup: CudaFunction,
    selected: CudaFunction,
    window_positions: CudaFunction,
    pack: CudaFunction,
    scatter: CudaFunction,
    last: Option<&'static str>,
}

impl PascalDevice {
    pub fn new() -> Result<Self, TensorError> {
        Self::with_ordinal(0)
    }

    pub fn with_ordinal(ordinal: usize) -> Result<Self, TensorError> {
        let context = open_context(ordinal)?;
        let module = context
            .load_module(Ptx::from_src(include_str!("../kernels/pascal.ptx")))
            .map_err(|e| driver_error("load SM 6.1 kernels", &e))?;
        let kernel = |name| {
            module
                .load_function(name)
                .map_err(|e| driver_error(name, &e))
        };
        Ok(Self {
            stream: context.default_stream(),
            lines: kernel("pascal_lines")?,
            add: kernel("pascal_add")?,
            matmul: kernel("pascal_matmul")?,
            compact: kernel("pascal_compact")?,
            lookup: kernel("pascal_lookup")?,
            selected: kernel("pascal_cached_product")?,
            window_positions: kernel("pascal_window_positions")?,
            pack: kernel("pascal_pack_rows")?,
            scatter: kernel("pascal_scatter_rows")?,
            last: None,
        })
    }

    fn local(&self, buf: &CudaSlice<u8>, words: usize) -> bool {
        u32::try_from(words).is_ok()
            && words.checked_mul(4) == Some(buf.len())
            && Arc::ptr_eq(buf.stream(), &self.stream)
    }

    // Row and element addressing in these kernels both use u32.
    fn partition_width(&self, buf: &CudaSlice<u8>, rows: usize) -> Result<u32, TensorError> {
        let words = buf.len() / 4;
        if rows == 0 || words == 0 || !self.local(buf, words) || !words.is_multiple_of(rows) {
            return Err(invalid());
        }
        Ok((words / rows) as u32)
    }

    fn read_words(
        &self,
        src: &CudaSlice<u32>,
        start: usize,
        len: usize,
    ) -> Result<Vec<u32>, TensorError> {
        let mut out = vec![0; len];
        if len != 0 {
            self.stream
                .memcpy_dtoh(&src.slice(start..start + len), &mut out[..])
                .map_err(|e| driver_error("read Pascal metadata", &e))?;
            self.sync()?;
        }
        Ok(out)
    }

    /// Multiply `[rows,k]` vectors by a resident `[slots,k,n]` bank, using
    /// one resident UInt32 slot per row. Shape order is `[rows,slots,k,n]`.
    pub fn cached_product(
        &mut self,
        x: &CudaSlice<u8>,
        bank: &CudaSlice<u8>,
        ids: &CudaSlice<u8>,
        shape: [usize; 4],
    ) -> Result<CudaSlice<u8>, TensorError> {
        self.last = None;
        let [rows, slots, k, n] = shape;
        if shape.contains(&0)
            || !self.local(ids, rows)
            || !self.local(x, rows.saturating_mul(k))
            || !self.local(bank, slots.saturating_mul(k).saturating_mul(n))
        {
            return Err(invalid());
        }
        let count = u32::try_from(rows.saturating_mul(n)).map_err(|_| invalid())?;
        let (slots, k, n) = (slots as u32, k as u32, n as u32);
        let mut out = self.weight_bank(count as usize * 4)?;
        let mut status = self
            .stream
            .alloc_zeros::<u32>(1)
            .map_err(|e| driver_error("allocate Pascal status", &e))?;
        let mut launch = self.stream.launch_builder(&self.selected);
        launch
            .arg(x)
            .arg(bank)
            .arg(ids)
            .arg(&mut out)
            .arg(&mut status)
            .arg(&count)
            .arg(&slots)
            .arg(&k)
            .arg(&n);
        // SAFETY: all dimensions, u32 index products and buffers were checked.
        // The kernel checks each slot before accessing the matrix.
        unsafe {
            launch.launch(LaunchConfig {
                block_dim: (128, 1, 1),
                grid_dim: (count.div_ceil(128), 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_error("launch Pascal selected product", &e))?;
        if self.read_words(&status, 0, 1)?[0] != 0 {
            return Err(error(
                ErrorCode::IndexOutOfRange,
                "invalid Pascal bank slot",
            ));
        }
        self.last = Some("pascal_cached_product");
        Ok(out)
    }

    fn run_lines(
        &mut self,
        inputs: &[&CudaSlice<u8>],
        (space, len, stride): (Strided, u32, u32),
    ) -> Result<CudaSlice<u8>, TensorError> {
        let &[input] = inputs else {
            return Err(invalid());
        };
        const { assert!(strided::AXES == 8) };
        if space.count == 0 || len == 0 {
            return Err(invalid());
        }
        // Limit every element address to the range of this allocation,
        // including the trailing terms of the last reduction line.
        let mut last = u32::try_from(space.a_start).map_err(|_| invalid())?;
        for axis in 0..space.axes as usize {
            last = (space.dims[axis] - 1)
                .checked_mul(space.a[axis])
                .and_then(|n| last.checked_add(n))
                .ok_or_else(invalid)?;
        }
        last = (len - 1)
            .checked_mul(stride)
            .and_then(|n| last.checked_add(n))
            .ok_or_else(invalid)?;
        if !self.local(input, input.len() / 4) || last as usize >= input.len() / 4 {
            return Err(invalid());
        }
        let start = space.a_start as u32;
        // SAFETY: each in-range thread writes its entire four-byte result.
        let mut output = unsafe { self.stream.alloc::<u8>(space.count as usize * 4) }
            .map_err(|e| driver_error("allocate Pascal line output", &e))?;
        let mut launch = self.stream.launch_builder(&self.lines);
        launch
            .arg(input)
            .arg(&mut output)
            .arg(&space.count)
            .arg(&space.axes)
            .arg(&space.dims)
            .arg(&space.a)
            .arg(&start)
            .arg(&space.op)
            .arg(&len)
            .arg(&stride);
        // SAFETY: bounds and stream checked above. Both arrays are passed
        // by value, with the eight u32 entries expected by pascal_lines.
        unsafe { launch.launch(lanes(space.count)) }
            .map_err(|e| driver_error("pascal_lines", &e))?;
        self.sync()?;
        self.last = Some(if space.op == strided::COPY {
            "pascal_view_copy"
        } else {
            "pascal_reduce"
        });
        Ok(output)
    }

    fn sync(&self) -> Result<(), TensorError> {
        self.stream
            .synchronize()
            .map_err(|e| driver_error("wait for Pascal device", &e))
    }
}

/// Fuses fixed Float32 slices and transposes into reductions. Bind one
/// instance to each resolved graph, as value IDs are local to that graph.
#[derive(Default)]
pub struct PascalExpressions {
    programs: RefCell<HashMap<ValueId, ViewReduction>>,
}

impl Fusion<PascalDevice> for PascalExpressions {
    fn select(&self, graph: &ResolvedGraph<'_>, id: ValueId) -> Option<Replacement> {
        self.select_batch(graph, id, 1)
    }

    fn select_batch(
        &self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
    ) -> Option<Replacement> {
        let (spec, plan) = ViewReduction::select(graph, id, rows)?;
        self.programs.borrow_mut().insert(id, plan);
        Some(spec)
    }

    fn compute(
        &self,
        device: &mut PascalDevice,
        op: &DeviceOp<'_>,
        inputs: &[&CudaSlice<u8>],
    ) -> Result<CudaSlice<u8>, TensorError> {
        let call = self
            .programs
            .borrow()
            .get(&op.id)
            .and_then(|plan| plan.call(op))
            .ok_or_else(invalid)?;
        device.run_lines(inputs, call)
    }
}

fn lines(op: &DeviceOp<'_>) -> Option<(Strided, u32, u32)> {
    if !matches!(op.node, Node::Slice { .. } | Node::Transpose { .. }) {
        return ViewReduction::dense(op);
    }
    if op.output.plain() != Some(DType::Float32) {
        return None;
    }
    match strided::Call::select(op)? {
        strided::Call::Map(space, None) if space.op == strided::COPY => Some((space, 1, 0)),
        _ => None,
    }
}

struct Call {
    bytes: [usize; 2],
    count: u32,
    matrix: Option<(u32, u32)>,
}

fn plan(op: &DeviceOp<'_>) -> Option<Call> {
    let [a, b] = op.operands else { return None };
    if op.rows == 0
        || a.offset != 0
        || b.offset != 0
        || a.is_converted
        || b.is_converted
        || (op.rows > 1 && a.is_constant)
    {
        return None;
    }
    let mut bytes = [0; 3];
    for (len, (desc, rows)) in bytes.iter_mut().zip([
        (a.descriptor, op.rows),
        (b.descriptor, if b.is_constant { 1 } else { op.rows }),
        (op.output, op.rows),
    ]) {
        if desc.dtype != DType::Float32 || desc.encoding != Encoding::Plain {
            return None;
        }
        *len = desc.byte_size(rows).ok()?;
        if *len == 0 || *len / 4 > u32::MAX as usize {
            return None;
        }
    }
    let x = a.descriptor.shape.as_slice();
    let y = b.descriptor.shape.as_slice();
    let z = op.output.shape.as_slice();
    let matrix = match op.node {
        Node::Binary {
            op: BinaryOp::Add, ..
        } if x == z && y == z && bytes[0] == bytes[1] => None,
        Node::MatMul { .. } if b.is_constant || op.rows == 1 => {
            let ([m, k], [l, n]) = (x, y) else {
                return None;
            };
            if k != l || z != [*m, *n] {
                return None;
            }
            Some((*k as u32, *n as u32))
        }
        _ => return None,
    };
    Some(Call {
        bytes: [bytes[0], bytes[1]],
        count: (bytes[2] / 4) as u32,
        matrix,
    })
}

fn invalid() -> TensorError {
    error(
        ErrorCode::InvalidBuffer,
        "unsupported Pascal operation or mismatched CUDA buffer",
    )
}

fn lanes(count: u32) -> LaunchConfig {
    LaunchConfig {
        block_dim: (128, 1, 1),
        grid_dim: (count.div_ceil(128), 1, 1),
        shared_mem_bytes: 0,
    }
}

const ONE_GROUP: LaunchConfig = LaunchConfig {
    grid_dim: (1, 1, 1),
    block_dim: (128, 1, 1),
    shared_mem_bytes: 0,
};
impl Device for PascalDevice {
    type Buffer = CudaSlice<u8>;

    fn weight_bank(&mut self, bytes: usize) -> Result<Self::Buffer, TensorError> {
        if bytes == 0 {
            return Err(invalid());
        }
        self.stream
            .alloc_zeros::<u8>(bytes)
            .map_err(|e| driver_error("allocate Pascal bank", &e))
    }
    fn write_blocks(
        &mut self,
        bank: &mut Self::Buffer,
        offset: usize,
        src: BufferView<'_>,
    ) -> Result<(), TensorError> {
        let data = src.as_slice::<u8>()?;
        let end = offset.checked_add(data.len()).ok_or_else(invalid)?;
        if !Arc::ptr_eq(bank.stream(), &self.stream) || end > bank.len() {
            return Err(invalid());
        }
        if !data.is_empty() {
            self.stream
                .memcpy_htod(data, &mut bank.slice_mut(offset..end))
                .map_err(|e| driver_error("write Pascal bank", &e))?;
            self.sync()?;
        }
        Ok(())
    }

    fn compact_indices(
        &mut self,
        ids: &Self::Buffer,
        count: usize,
        blocks: usize,
    ) -> Result<(Vec<u32>, Self::Buffer), TensorError> {
        if count == 0 || blocks == 0 || !self.local(ids, count) {
            return Err(invalid());
        }
        let n = count as u32;
        let limit = u32::try_from(blocks).map_err(|_| invalid())?;
        let cap = count.min(blocks);
        let mut list = self
            .stream
            .alloc_zeros::<u32>(cap + 1)
            .map_err(|e| driver_error("allocate Pascal distinct IDs", &e))?;
        let mut ranks = self.weight_bank(count * 4)?;
        let mut launch = self.stream.launch_builder(&self.compact);
        launch
            .arg(ids)
            .arg(&mut list)
            .arg(&mut ranks)
            .arg(&n)
            .arg(&limit);
        // SAFETY: all arrays are on this stream. The distinct valid IDs
        // fit in min(count,blocks), and there is one rank per input.
        unsafe { launch.launch(ONE_GROUP) }.map_err(|e| driver_error("compact Pascal IDs", &e))?;
        let total = self.read_words(&list, 0, 1)?[0] as usize;
        if total == 0 {
            return Err(error(
                ErrorCode::IndexOutOfRange,
                "Pascal weight index outside bank",
            ));
        }
        if total > cap {
            return Err(invalid());
        }
        Ok((self.read_words(&list, 1, total)?, ranks))
    }

    fn selection_bytes(&self, buffer: &Self::Buffer) -> Option<usize> {
        Arc::ptr_eq(buffer.stream(), &self.stream).then_some(buffer.len())
    }

    fn pack_rows(
        &mut self,
        features: &Self::Buffer,
        ranks: &Self::Buffer,
        rows: usize,
        window: std::ops::Range<u32>,
    ) -> Result<(usize, Self::Buffer, Self::Buffer, Self::Buffer), TensorError> {
        let width = self.partition_width(features, rows)?;
        if !self.local(ranks, rows) || window.is_empty() {
            return Err(invalid());
        }
        let n = rows as u32;
        let mut selected = self.weight_bank(rows * 4)?;
        let mut count = self
            .stream
            .alloc_zeros::<u32>(1)
            .map_err(|e| driver_error("allocate Pascal row count", &e))?;
        let mut find = self.stream.launch_builder(&self.window_positions);
        find.arg(ranks)
            .arg(&mut selected)
            .arg(&mut count)
            .arg(&n)
            .arg(&window.start)
            .arg(&window.end);
        // SAFETY: one rank per row. At most one unique ticket per lane,
        // so the selected positions fit in the rows-word scratch buffer.
        unsafe { find.launch(lanes(n)) }
            .map_err(|e| driver_error("select Pascal rank window", &e))?;
        let size = self.read_words(&count, 0, 1)?[0];
        if size == 0 || size > n {
            return Err(invalid());
        }
        let words = size * width;
        let mut packed = self.weight_bank(words as usize * 4)?;
        let mut local_ranks = self.weight_bank(size as usize * 4)?;
        let mut positions = self.weight_bank(size as usize * 4)?;
        let mut pack = self.stream.launch_builder(&self.pack);
        pack.arg(features)
            .arg(ranks)
            .arg(&selected)
            .arg(&mut packed)
            .arg(&mut local_ranks)
            .arg(&mut positions)
            .arg(&window.start)
            .arg(&words)
            .arg(&width);
        // SAFETY: selected was filled by the completed pass above. The
        // prefix is in range and size*width cannot exceed the input extent.
        unsafe { pack.launch(lanes(words)) }.map_err(|e| driver_error("pack Pascal rows", &e))?;
        self.sync()?;
        Ok((size as usize, packed, local_ranks, positions))
    }

    fn scatter_rows(
        &mut self,
        output: &mut Self::Buffer,
        positions: &Self::Buffer,
        values: &Self::Buffer,
        count: usize,
    ) -> Result<(), TensorError> {
        let width = self.partition_width(values, count)?;
        let rows = output.len() / 4 / width as usize;
        if count > rows
            || !self.local(positions, count)
            || self.partition_width(output, rows)? != width
        {
            return Err(invalid());
        }
        let rows = rows as u32;
        let words = (values.len() / 4) as u32;
        let mut scatter = self.stream.launch_builder(&self.scatter);
        scatter
            .arg(output)
            .arg(positions)
            .arg(values)
            .arg(&rows)
            .arg(&words)
            .arg(&width);
        // SAFETY: lengths and stream identity checked above. The kernel
        // also guards the destination row before computing a word offset.
        unsafe { scatter.launch(lanes(words)) }
            .map_err(|e| driver_error("scatter Pascal rows", &e))?;
        self.sync()
    }

    fn lookup_blocks(
        &mut self,
        ids: &Self::Buffer,
        count: usize,
        blocks: usize,
        slots: &[u32],
        hand: usize,
    ) -> Result<(Vec<(u32, u32)>, usize, Self::Buffer), TensorError> {
        if count == 0 || blocks == 0 || hand >= slots.len() || !self.local(ids, count) {
            return Err(invalid());
        }
        let n = count as u32;
        let limit = u32::try_from(blocks).map_err(|_| invalid())?;
        let cap = u32::try_from(slots.len()).map_err(|_| invalid())?;
        let hand = hand as u32;
        let keys = self
            .stream
            .clone_htod(slots)
            .map_err(|e| driver_error("upload Pascal slot keys", &e))?;
        let mut used = self
            .stream
            .alloc_zeros::<u32>(slots.len())
            .map_err(|e| driver_error("allocate Pascal slot flags", &e))?;
        let mut report = self
            .stream
            .alloc_zeros::<u32>(2 + 2 * slots.len())
            .map_err(|e| driver_error("allocate Pascal miss list", &e))?;
        let mut ranks = self.weight_bank(count * 4)?;
        let mut launch = self.stream.launch_builder(&self.lookup);
        launch
            .arg(ids)
            .arg(&keys)
            .arg(&mut used)
            .arg(&mut report)
            .arg(&mut ranks)
            .arg(&n)
            .arg(&limit)
            .arg(&cap)
            .arg(&hand);
        // SAFETY: one flag per physical slot, one rank per request. The
        // serial pass stops before assigning more than cap distinct slots.
        unsafe { launch.launch(ONE_GROUP) }
            .map_err(|e| driver_error("lookup Pascal blocks", &e))?;
        let header = self.read_words(&report, 0, 2)?;
        let (total, misses) = (header[0] as usize, header[1] as usize);
        if total == 0 {
            return Err(if misses == 0 {
                error(
                    ErrorCode::IndexOutOfRange,
                    "Pascal weight index outside bank",
                )
            } else {
                error(ErrorCode::ResourceExhausted, "Pascal weight bank full")
            });
        }
        if misses > total || total > slots.len().min(count) {
            return Err(invalid());
        }
        let list = self.read_words(&report, 2, 2 * misses)?;
        let pairs = list
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| (p[0], p[1]))
            .collect();
        Ok((pairs, total, ranks))
    }
    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        lines(op).map(|_| 0).or_else(|| plan(op).map(|_| 0))
    }
    fn last_kernel(&self) -> Option<&'static str> {
        self.last
    }

    fn upload(&mut self, data: BufferView<'_>) -> Result<Self::Buffer, TensorError> {
        let out = self
            .stream
            .clone_htod(data.as_slice::<u8>()?)
            .map_err(|e| driver_error("upload Pascal input", &e))?;
        self.sync()?;
        Ok(out)
    }
    fn download(&mut self, buffer: &Self::Buffer, data: &mut [u8]) -> Result<(), TensorError> {
        if !Arc::ptr_eq(buffer.stream(), &self.stream) || buffer.len() != data.len() {
            return Err(invalid());
        }
        self.stream
            .memcpy_dtoh(buffer, data)
            .map_err(|e| driver_error("download Pascal output", &e))?;
        self.sync()
    }
    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError> {
        self.last = None;
        if let Some(call) = lines(op) {
            return self.run_lines(inputs, call);
        }
        let call = plan(op).ok_or_else(invalid)?;
        let &[a, b] = inputs else {
            return Err(invalid());
        };
        if [a.len(), b.len()] != call.bytes
            || inputs
                .iter()
                .any(|input| !Arc::ptr_eq(input.stream(), &self.stream))
        {
            return Err(invalid());
        }
        let (kernel, name) = if call.matrix.is_some() {
            (&self.matmul, "pascal_matmul")
        } else {
            (&self.add, "pascal_add")
        };
        let config = LaunchConfig {
            block_dim: (128, 1, 1),
            grid_dim: (call.count.div_ceil(128), 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: each in-range thread writes its entire four-byte result.
        let mut output = unsafe { self.stream.alloc::<u8>(call.count as usize * 4) }
            .map_err(|e| driver_error("allocate Pascal output", &e))?;
        let mut launch = self.stream.launch_builder(kernel);
        launch.arg(a).arg(b).arg(&mut output).arg(&call.count);
        if let Some((k, n)) = &call.matrix {
            launch.arg(k).arg(n);
        }
        // SAFETY: plan checked dense indexing, dimensions and the parameter
        // layout. All buffers are on this stream and live through completion.
        unsafe { launch.launch(config) }.map_err(|e| driver_error(name, &e))?;
        self.sync()?;
        self.last = Some(name);
        Ok(output)
    }
}
