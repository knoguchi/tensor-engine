//! Capture compatible runs as a chain of CUDA kernel nodes. Explicit nodes
//! allow rebinding without recapturing or holding the last run's tensors.
use super::{Device, GraphBuffer, driver_error};
use cudarc::driver::{CudaFunction, CudaStream, DevicePtr, sys};
use std::{collections::VecDeque, ffi::c_void, ptr::null_mut, sync::Arc};
use tensor_engine_core::TensorError;
use tensor_engine_runtime::{
    DeviceOp, RegionStats,
    dense::Kernel,
    expression::{Expression, LEAVES},
};

#[derive(Default)]
pub(super) struct Regions {
    pub stats: RegionStats,
    pub bindings: BindingStats,
    pending: Batch,
    cache: VecDeque<Entry>,
}

/// Per-device parameter reuse. Counts refer to kernel nodes, not graphs.
#[derive(Clone, Copy, Debug, Default)]
pub struct BindingStats {
    /// Existing argument blocks consumed again on a replay.
    pub reused: u64,
    /// Of those, nodes for which at least one argument changed.
    pub updated: u64,
}

#[derive(Default)]
struct Batch {
    entry: Entry,
    steps: usize,
    used: usize,
    compatible: bool,
    dirty: bool,
    // Only the in-flight batch owns buffers. Cached commands carry address
    // values for comparison, never allocation ownership.
    pins: Vec<Arc<GraphBuffer>>,
}

#[derive(Default)]
struct Entry {
    key: (u64, usize),
    shapes: Vec<(usize, usize, Vec<usize>)>,
    commands: Vec<Command>,
    executable: Option<Executable>,
}

impl Batch {
    fn bind(
        &mut self,
        function: &CudaFunction,
        blocks: u32,
        create: impl FnOnce() -> Args,
    ) -> &mut Command {
        let i = self.used;
        self.used += 1;
        let commands = &mut self.entry.commands;
        if commands.get(i).is_none_or(|c| {
            c.blocks != blocks || c.function.cu_function() != function.cu_function()
        }) {
            self.compatible = false;
            let cmd = Command {
                function: function.clone(),
                blocks,
                args: create(),
                dirty: true,
            };
            if i == commands.len() {
                commands.push(cmd);
            } else {
                commands[i] = cmd;
            }
        }
        &mut commands[i]
    }
}

struct Command {
    function: CudaFunction,
    blocks: u32,
    args: Args,
    dirty: bool,
}

#[derive(PartialEq)]
enum Args {
    Dense([u64; 3], [u32; 7]),
    Expression(
        Box<Expression>,
        Option<u32>,
        Option<([u64; LEAVES], u64)>,
        Option<(u64, u32)>,
    ),
}

impl Command {
    // Driver calls copy the pointed-to values synchronously. The pointer
    // list lives on the stack and never points into a previous submission.
    fn params(&mut self) -> [*mut c_void; 10] {
        fn ptr<T>(x: &mut T) -> *mut c_void {
            std::ptr::from_mut(x).cast()
        }
        let mut args = [null_mut(); 10];
        match &mut self.args {
            Args::Dense(p, d) => {
                for (arg, src) in args
                    .iter_mut()
                    .zip(p.iter_mut().map(ptr).chain(d.iter_mut().map(ptr)))
                {
                    *arg = src;
                }
            }
            Args::Expression(e, op, stencil, parts) => {
                let mut dest = args.iter_mut();
                *dest.next().unwrap() = ptr(&mut **e);
                if let Some(code) = op {
                    *dest.next().unwrap() = ptr(code);
                }
                if let Some((indices, status)) = stencil {
                    *dest.next().unwrap() = ptr(indices);
                    *dest.next().unwrap() = ptr(status);
                }
                if let Some((sums, n)) = parts {
                    *dest.next().unwrap() = ptr(sums);
                    *dest.next().unwrap() = ptr(n);
                }
            }
        }
        args
    }
}

struct Executable {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    nodes: Vec<sys::CUgraphNode>,
    stream: Arc<CudaStream>,
}
// SAFETY: private handles are accessed only with exclusive device access
// after binding their owning CUDA context. They are never exposed.
unsafe impl Send for Executable {}
// SAFETY: shared references expose no operations on the handles.
unsafe impl Sync for Executable {}

impl Drop for Executable {
    fn drop(&mut self) {
        let ctx = self.stream.context();
        if ctx.bind_to_thread().is_err() {
            return;
        }
        // SAFETY: destroy only initialized handles, exactly once. CUDA
        // delays reclamation of an executable until its launches finish.
        unsafe {
            if !self.exec.is_null() {
                ctx.record_err(sys::cuGraphExecDestroy(self.exec).result());
            }
            if !self.graph.is_null() {
                ctx.record_err(sys::cuGraphDestroy(self.graph).result());
            }
        }
    }
}

fn checked(result: sys::CUresult) -> Result<(), TensorError> {
    result
        .result()
        .map_err(|e| driver_error("resident CUDA graph", &e))
}
impl Executable {
    fn new(stream: &Arc<CudaStream>) -> Result<Self, TensorError> {
        let mut x = Self {
            graph: null_mut(),
            exec: null_mut(),
            nodes: vec![],
            stream: stream.clone(),
        };
        // SAFETY: unique output and current stream context.
        checked(unsafe { sys::cuGraphCreate(&mut x.graph, 0) })?;
        Ok(x)
    }
    fn launch(
        &mut self,
        commands: &mut [Command],
        dirty: bool,
        bindings: &mut BindingStats,
    ) -> Result<(), TensorError> {
        let building = self.exec.is_null();
        if !building {
            bindings.reused += commands.len() as u64;
            // Binding already compared all addresses and scalar parameters.
            // Skip the second walk entirely when nothing needs patching.
            if !dirty {
                debug_assert!(commands.iter().all(|c| !c.dirty));
                return self.enqueue();
            }
        }
        for (i, c) in commands.iter_mut().enumerate() {
            if !building {
                if !c.dirty {
                    continue;
                }
                bindings.updated += 1;
            }
            c.dirty = false;
            let mut args = c.params();
            // SAFETY: the optional CUDA kernel/library fields must be null.
            let mut p: sys::CUDA_KERNEL_NODE_PARAMS = unsafe { std::mem::zeroed() };
            p.func = c.function.cu_function();
            p.gridDimX = c.blocks;
            p.gridDimY = 1;
            p.gridDimZ = 1;
            p.blockDimX = 256;
            p.blockDimY = 1;
            p.blockDimZ = 1;
            p.kernelParams = args.as_mut_ptr();
            // SAFETY: each command has the exact signature of the selected
            // kernel. CUDA copies parameters before return. Build a chain in
            // submission order, or rebind changed nodes before launching.
            unsafe {
                if building {
                    let mut node = null_mut();
                    let prev = self
                        .nodes
                        .last()
                        .map(std::slice::from_ref)
                        .unwrap_or_default();
                    checked(sys::cuGraphAddKernelNode_v2(
                        &mut node,
                        self.graph,
                        prev.as_ptr(),
                        prev.len(),
                        &p,
                    ))?;
                    self.nodes.push(node);
                } else {
                    checked(sys::cuGraphExecKernelNodeSetParams_v2(
                        self.exec,
                        self.nodes[i],
                        &p,
                    ))?;
                }
            }
        }
        // SAFETY: all bindings are held by Batch and use this stream.
        unsafe {
            if building {
                checked(sys::cuGraphInstantiateWithFlags(
                    &mut self.exec,
                    self.graph,
                    0,
                ))?;
            }
        }
        self.enqueue()
    }
    fn enqueue(&self) -> Result<(), TensorError> {
        // SAFETY: launch only after instantiation and successful updates.
        // The batch pins all current arguments on this stream.
        checked(unsafe { sys::cuGraphLaunch(self.exec, self.stream.cu_stream()) })
    }
}

fn direct(stream: &Arc<CudaStream>, commands: &mut [Command]) -> Result<(), TensorError> {
    for c in commands {
        let mut args = c.params();
        // SAFETY: same typed arguments and stream as the executable.
        unsafe {
            cudarc::driver::result::launch_kernel(
                c.function.cu_function(),
                (c.blocks, 1, 1),
                (256, 1, 1),
                0,
                stream.cu_stream(),
                &mut args,
            )
        }
        .map_err(|e| driver_error("warm region", &e))?;
    }
    Ok(())
}

fn same_expression(a: &Expression, b: &Expression) -> bool {
    // Float equality alone conflates negative and positive zero.
    a == b
        && a.step
            .iter()
            .zip(&b.step)
            .take(a.steps as usize)
            .all(|(x, y)| x.constant.to_bits() == y.constant.to_bits())
}

impl Regions {
    pub fn forget(&mut self, graph: u64) {
        self.cache.retain(|entry| {
            if entry.key.0 != graph {
                return true;
            }
            self.stats.invalidations += u64::from(entry.executable.is_some());
            false
        });
    }

    fn start(&mut self, graph: u64, id: usize) {
        if self.pending.steps != 0 {
            return;
        }
        let key = (graph, id);
        if let Some(i) = self.cache.iter().rposition(|e| e.key == key) {
            self.pending.entry = self.cache.remove(i).unwrap();
            self.pending.compatible = true;
        } else {
            self.pending.entry.key = key;
        }
    }

    pub fn discard(&mut self) {
        // Never cache a partly patched argument block on a failed run.
        self.stats.invalidations += u64::from(self.pending.entry.executable.is_some());
        self.pending = Batch::default();
    }

    pub fn flush(&mut self, stream: &Arc<CudaStream>) -> Result<(), TensorError> {
        if self.pending.used == 0 {
            return Ok(());
        }
        stream
            .context()
            .bind_to_thread()
            .map_err(|e| driver_error("bind region", &e))?;
        let Batch {
            mut entry,
            used,
            steps,
            compatible,
            dirty,
            mut pins,
        } = std::mem::take(&mut self.pending);
        let matches = compatible && entry.commands.len() == used && entry.shapes.len() == steps;
        if !matches && entry.executable.take().is_some() {
            self.stats.invalidations += 1;
        }
        entry.commands.truncate(used);
        entry.shapes.truncate(steps);
        if matches && used > 1 {
            let capture = entry.executable.is_none();
            if capture {
                entry.executable = Some(Executable::new(stream)?);
            }
            entry.executable.as_mut().unwrap().launch(
                &mut entry.commands,
                dirty,
                &mut self.bindings,
            )?;
            if capture {
                self.stats.captures += 1;
            } else {
                self.stats.replays += 1;
            }
        } else {
            direct(stream, &mut entry.commands)?;
        }
        // Release only after enqueue. The stream orders all subsequent writes.
        pins.clear();
        self.pending.pins = pins;
        if used > 1 {
            if self.cache.len() >= 256
                && self
                    .cache
                    .pop_front()
                    .is_some_and(|e| e.executable.is_some())
            {
                self.stats.invalidations += 1;
            }
            self.cache.push_back(entry);
        }
        Ok(())
    }

    pub fn pin(
        &mut self,
        graph: u64,
        op: &DeviceOp<'_>,
        inputs: &[Arc<GraphBuffer>],
        out: GraphBuffer,
    ) -> Arc<GraphBuffer> {
        let batch = &mut self.pending;
        debug_assert_eq!(batch.entry.key.0, graph);
        let shapes = &mut batch.entry.shapes;
        let i = batch.steps;
        batch.steps += 1;
        if shapes.get(i).is_none_or(|(id, rows, dims)| {
            *id != op.id.index() || *rows != op.rows || *dims != op.output.shape
        }) {
            batch.compatible = false;
            let shape = (op.id.index(), op.rows, op.output.shape.to_vec());
            if i == shapes.len() {
                shapes.push(shape);
            } else {
                shapes[i] = shape;
            }
        }
        let output = Arc::new(out);
        batch.pins.extend_from_slice(inputs);
        batch.pins.push(output.clone());
        output
    }
    // A one-row map has no runtime-dependent strides. Validate the
    // unbound expression before reusing its chosen kernel and register
    // program, then patch just the argument addresses. Never infer a
    // binding from the order of the previous inputs (aliases can change).
    pub fn reuse_map(
        &mut self,
        functions: [&CudaFunction; 3],
        source: &Expression,
        output: u64,
        input: impl Fn(usize) -> u64,
    ) -> bool {
        let batch = &mut self.pending;
        let Some(cmd) = batch.entry.commands.get_mut(batch.used) else {
            return false;
        };
        if !functions
            .iter()
            .any(|f| f.cu_function() == cmd.function.cu_function())
        {
            return false;
        }
        let Args::Expression(old, _, None, None) = &mut cmd.args else {
            return false;
        };
        let mut template = **old;
        template.out = 0;
        for leaf in &mut template.leaf[..template.leaves as usize] {
            leaf.data = 0;
        }
        if !same_expression(&template, source) {
            return false;
        }
        cmd.dirty |= old.out != output;
        old.out = output;
        for (i, leaf) in old.leaf[..old.leaves as usize].iter_mut().enumerate() {
            let addr = input(i);
            cmd.dirty |= leaf.data != addr;
            leaf.data = addr;
        }
        batch.dirty |= cmd.dirty;
        batch.used += 1;
        true
    }

    pub fn expression(
        &mut self,
        function: &CudaFunction,
        blocks: u32,
        e: Expression,
        op: Option<u32>,
        stencil: Option<([u64; LEAVES], u64)>,
        parts: Option<(u64, u32)>,
    ) {
        let cmd = self.pending.bind(function, blocks, || {
            Args::Expression(Box::new(e), op, stencil, parts)
        });
        let Args::Expression(old, code, lookup, sums) = &mut cmd.args else {
            unreachable!()
        };
        if !same_expression(old, &e) {
            **old = e;
            cmd.dirty = true;
        }
        if (*code, *lookup, *sums) != (op, stencil, parts) {
            (*code, *lookup, *sums) = (op, stencil, parts);
            cmd.dirty = true;
        }
        let dirty = cmd.dirty;
        self.pending.dirty |= dirty;
    }
}

impl Device {
    /// Group adjacent compatible launches inside DeviceSession. Capture on
    /// the second compatible submission and replay from the third onwards.
    pub fn enable_region_replay(&mut self) {
        self.regions.get_or_insert_with(Default::default);
        if let Some(pool) = &self.graph_pool {
            pool.prefer_stable_order();
        }
    }
    /// Enable automatic regions before moving this device into a pipeline.
    pub fn with_region_replay(mut self) -> Self {
        self.enable_region_replay();
        self
    }

    /// Inspect actual argument reuse independently of structural plan hits.
    pub fn binding_stats(&self) -> BindingStats {
        self.regions
            .as_ref()
            .map(|r| r.bindings)
            .unwrap_or_default()
    }

    pub(super) fn region_output(
        &mut self,
        graph: u64,
        op: &DeviceOp<'_>,
    ) -> Result<GraphBuffer, TensorError> {
        self.regions.as_mut().unwrap().start(graph, op.id.index());
        if let Some(pool) = &self.graph_pool {
            pool.allocate(&self.stream, op.output.byte_size(op.rows)?)
        } else {
            self.graph_output(op)
        }
    }

    pub(super) fn stage_dense(
        &mut self,
        graph: u64,
        op: &DeviceOp<'_>,
        inputs: &[Arc<GraphBuffer>],
    ) -> Result<Option<Arc<GraphBuffer>>, TensorError> {
        if self.regions.is_none()
            || inputs.iter().any(|b| !b.is_on(self))
            || !matches!(super::graph::select(op), Some(Kernel::Elementwise { .. }))
        {
            return Ok(None);
        }
        let Kernel::Elementwise {
            op: code,
            width,
            lhs,
            rhs,
        } = Kernel::bind(op, inputs.iter().map(|b| b.byte_len()))?
        else {
            return Ok(None);
        };
        let count = (op.output.byte_size(op.rows)? / 4) as u32;
        let out = self.region_output(graph, op)?;
        let address = |b: &GraphBuffer| b.values().device_ptr(&self.stream).0;
        let p = [
            address(&inputs[0]),
            address(inputs.get(1).unwrap_or(&inputs[0])),
            address(&out),
        ];
        let regions = self.regions.as_mut().unwrap();
        let d = [
            count,
            code as u32,
            width,
            lhs.width,
            lhs.stride,
            rhs.width,
            rhs.stride,
        ];
        let cmd = regions
            .pending
            .bind(&self.elementwise, count.div_ceil(256), || Args::Dense(p, d));
        if cmd.args != Args::Dense(p, d) {
            cmd.args = Args::Dense(p, d);
            cmd.dirty = true;
        }
        let dirty = cmd.dirty;
        regions.pending.dirty |= dirty;
        Ok(Some(regions.pin(graph, op, inputs, out)))
    }
}

impl Drop for Regions {
    fn drop(&mut self) {
        if std::env::var_os("TE_CUDA_BINDING_STATS").is_some() {
            eprintln!(
                "cuda_bindings reused={} updated={}",
                self.bindings.reused, self.bindings.updated
            );
        }
    }
}
