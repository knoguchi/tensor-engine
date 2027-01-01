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
    pending: Batch,
    cache: VecDeque<Entry>,
}

#[derive(Default)]
struct Batch {
    key: (u64, usize),
    shapes: Vec<(usize, usize, Vec<usize>)>,
    commands: Vec<Command>,
    // Own every argument until the ordered launch, including intermediates
    // that logical placement retires while assembling the region.
    pins: Vec<Arc<GraphBuffer>>,
}

struct Entry {
    key: (u64, usize),
    shapes: Vec<(usize, usize, Vec<usize>)>,
    topology: Vec<(usize, u32)>,
    executable: Option<Executable>,
}

struct Command {
    function: CudaFunction,
    blocks: u32,
    args: Args,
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
    fn same_parameters(&self, old: &Self) -> bool {
        if self.args != old.args {
            return false;
        }
        // Float equality alone would conflate negative and positive zero.
        if let (Args::Expression(a, ..), Args::Expression(b, ..)) = (&self.args, &old.args) {
            return a
                .step
                .iter()
                .zip(&b.step)
                .all(|(x, y)| x.constant.to_bits() == y.constant.to_bits());
        }
        true
    }
    fn params(&mut self) -> Vec<*mut c_void> {
        fn ptr<T>(x: &mut T) -> *mut c_void {
            std::ptr::from_mut(x).cast()
        }
        match &mut self.args {
            Args::Dense(p, d) => p.iter_mut().map(ptr).chain(d.iter_mut().map(ptr)).collect(),
            Args::Expression(e, op, stencil, parts) => {
                let mut v = vec![ptr(&mut **e)];
                if let Some(code) = op {
                    v.push(ptr(code));
                }
                if let Some((indices, status)) = stencil {
                    v.extend([ptr(indices), ptr(status)]);
                }
                if let Some((sums, n)) = parts {
                    v.extend([ptr(sums), ptr(n)]);
                }
                v
            }
        }
    }
}

struct Executable {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    nodes: Vec<sys::CUgraphNode>,
    // A snapshot of parameter values, never dereferenced as pointers.
    last: Vec<Command>,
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
            last: vec![],
            stream: stream.clone(),
        };
        // SAFETY: unique output and current stream context.
        checked(unsafe { sys::cuGraphCreate(&mut x.graph, 0) })?;
        Ok(x)
    }
    fn launch(&mut self, commands: &mut Vec<Command>) -> Result<(), TensorError> {
        let building = self.exec.is_null();
        for (i, c) in commands.iter_mut().enumerate() {
            if !building && c.same_parameters(&self.last[i]) {
                continue;
            }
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
            checked(sys::cuGraphLaunch(self.exec, self.stream.cu_stream()))?;
            self.last = std::mem::take(commands);
            Ok(())
        }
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

    pub fn discard(&mut self) {
        self.pending = Batch::default();
    }
    pub fn flush(&mut self, stream: &Arc<CudaStream>) -> Result<(), TensorError> {
        if self.pending.commands.is_empty() {
            return Ok(());
        }
        stream
            .context()
            .bind_to_thread()
            .map_err(|e| driver_error("bind region", &e))?;
        let mut batch = std::mem::take(&mut self.pending);
        // Replacing one kernel launch with one graph launch cannot reduce
        // the launch count. Do not instantiate such a graph.
        if batch.commands.len() == 1 {
            return direct(stream, &mut batch.commands);
        }
        let topology: Vec<_> = batch
            .commands
            .iter()
            .map(|c| (c.function.cu_function() as usize, c.blocks))
            .collect();
        let previous = self
            .cache
            .iter()
            .rposition(|e| e.key == batch.key)
            .and_then(|i| self.cache.remove(i));
        let matches = previous
            .as_ref()
            .is_some_and(|e| e.shapes == batch.shapes && e.topology == topology);
        let mut entry = if matches {
            previous.unwrap()
        } else {
            if previous.is_some_and(|e| e.executable.is_some()) {
                self.stats.invalidations += 1;
            }
            Entry {
                key: batch.key,
                shapes: batch.shapes,
                topology,
                executable: None,
            }
        };
        if matches {
            let capture = entry.executable.is_none();
            if capture {
                entry.executable = Some(Executable::new(stream)?);
            }
            entry
                .executable
                .as_mut()
                .unwrap()
                .launch(&mut batch.commands)?;
            if capture {
                self.stats.captures += 1;
            } else {
                self.stats.replays += 1;
            }
        } else {
            direct(stream, &mut batch.commands)?;
        }
        if self.cache.len() >= 256
            && self
                .cache
                .pop_front()
                .is_some_and(|e| e.executable.is_some())
        {
            self.stats.invalidations += 1;
        }
        self.cache.push_back(entry);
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
        if batch.shapes.is_empty() {
            batch.key = (graph, op.id.index());
        }
        batch
            .shapes
            .push((op.id.index(), op.rows, op.output.shape.to_vec()));
        let output = Arc::new(out);
        batch.pins.extend_from_slice(inputs);
        batch.pins.push(output.clone());
        output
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
        self.pending.commands.push(Command {
            function: function.clone(),
            blocks,
            args: Args::Expression(Box::new(e), op, stencil, parts),
        });
    }
}

impl Device {
    /// Group adjacent compatible launches inside DeviceSession. Capture on
    /// the second compatible submission and replay from the third onwards.
    pub fn enable_region_replay(&mut self) {
        self.regions.get_or_insert_with(Default::default);
    }
    /// Enable automatic regions before moving this device into a pipeline.
    pub fn with_region_replay(mut self) -> Self {
        self.enable_region_replay();
        self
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
        let out = self.graph_output(op)?;
        let address = |b: &GraphBuffer| b.values().device_ptr(&self.stream).0;
        let p = [
            address(&inputs[0]),
            address(inputs.get(1).unwrap_or(&inputs[0])),
            address(&out),
        ];
        let regions = self.regions.as_mut().unwrap();
        regions.pending.commands.push(Command {
            function: self.elementwise.clone(),
            blocks: count.div_ceil(256),
            args: Args::Dense(
                p,
                [
                    count,
                    code as u32,
                    width,
                    lhs.width,
                    lhs.stride,
                    rhs.width,
                    rhs.stride,
                ],
            ),
        });
        Ok(Some(regions.pin(graph, op, inputs, out)))
    }
}
