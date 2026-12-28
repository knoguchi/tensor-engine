//! One fixed-buffer CUDA Graph per stable KV allocation. Capture never
//! modifies the runtime cache and only borrows fully resident weights.
use super::super::Cache;
use super::{Device, Granite, GraphBuffer, Kernels, error};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, DriverError, LaunchConfig,
    PushKernelArg, sys,
};
use std::{collections::HashMap, sync::Arc};
use tensor_engine_core::TensorError;
use tensor_engine_runtime::{Device as Backend, DeviceSession};

struct Captured {
    graph: CudaGraph,
    budget: usize,
    capacity: usize,
    input: CudaSlice<u32>,
    output: CudaSlice<f32>,
    // Keep all intermediate addresses alive through graph destruction.
    _scratch: Vec<CudaSlice<f32>>,
}

pub(in crate::granite) struct Decoder<'a, D: Backend> {
    captured: Option<Captured>,
    model: &'a Granite,
    kernels: Kernels<'a>,
    gemv: CudaFunction,
    stream: Arc<CudaStream>,
    buffer: fn(&D::Buffer) -> &GraphBuffer,
    pub profiling: bool,
    pub counts: (usize, usize),
}

impl<'a> Decoder<'a, Device> {
    pub fn new(model: &'a Granite, device: &Device, kernels: &Kernels<'a>) -> Option<Self> {
        let stream = device.graph_stream();
        // Capture on a private nonblocking stream. A blocking stream would
        // also restrict legacy-stream launches in unrelated sessions.
        if !stream.cu_stream().is_null() || stream.context().is_in_multi_stream_mode() {
            return None;
        }
        let context = CudaContext::new(stream.context().ordinal()).ok()?;
        if context.cu_ctx() != stream.context().cu_ctx() {
            return None;
        }
        // SAFETY: this wrapper of the primary context only owns one stream.
        // All ordinary session calls and graph launches complete before the
        // other stream can access weights or KV. No event waits are captured.
        unsafe { context.disable_event_tracking() };
        Some(Self {
            captured: None,
            model,
            kernels: kernels.clone(),
            gemv: device.gemv_kernel().clone(),
            stream: context.new_stream().ok()?,
            buffer: |b| b,
            profiling: false,
            counts: (0, 0),
        })
    }
}

impl<D: Backend> Decoder<'_, D> {
    pub fn invalidate(&mut self) {
        self.captured = None;
    }

    pub fn ready(&self, budget: usize, position: usize) -> bool {
        self.captured
            .as_ref()
            .is_some_and(|c| c.budget == budget && position < c.capacity)
    }

    pub fn launch(&mut self, id: u32, cache: &mut Cache) -> Result<u32, TensorError> {
        let c = self.captured.as_mut().expect("capture before launch");
        let input = [id, cache.tokens as u32];
        let mut result = [0f32];
        let run = self
            .stream
            .memcpy_htod(&input[..], &mut c.input)
            .and_then(|_| c.graph.launch())
            .and_then(|_| self.stream.memcpy_dtoh(&c.output, &mut result[..]));
        let finish = self.stream.synchronize();
        if let Err(e) = run.and(finish) {
            self.invalidate();
            return Err(error(e));
        }
        cache.tokens += 1;
        self.counts.1 += 1;
        Ok(result[0].to_bits())
    }

    pub fn capture(
        &mut self,
        session: &DeviceSession<'_, D>,
        budget: usize,
        reserved: usize,
    ) -> Result<bool, TensorError> {
        let model = &self.model.model;
        let weights = std::mem::size_of_val(model.data.as_slice());
        if self.profiling || session.cached_bytes() != weights {
            return Ok(false);
        }
        let kv = &self.kernels.kv;
        let e = model.size("embedding");
        let stride = kv.width * kv.kv_heads;
        let used = model.size("experts_used");
        let vocab = self.model.vocab;
        if !e.is_multiple_of(64) || e > i32::MAX as usize || vocab > u32::MAX as usize {
            return Ok(false);
        }
        let mut bank = HashMap::new();
        let mut hidden = 0;
        for (slot, w) in model.weights.iter().enumerate() {
            let Some(buffer) = session.cached_input(slot) else {
                return Ok(false);
            };
            bank.insert(w.name.as_str(), (self.buffer)(buffer).values());
            if w.name.ends_with(".ffn_gate_exps.weight") {
                let [experts, _, h] = w.shape[..] else {
                    return Ok(false);
                };
                if experts > 32 || !h.is_multiple_of(64) || h > u32::MAX as usize {
                    return Ok(false);
                }
                hidden = hidden.max(h);
            }
        }
        // Fixed working set, reused by all layers. Include token, position
        // and prediction in addition to the scratch arrays.
        let sizes = [
            e,
            e,
            e,
            stride,
            stride,
            e,
            e,
            e,
            32,
            used,
            used,
            used * hidden,
            used * e,
            vocab,
            kv.width + 1,
        ];
        if (sizes.iter().sum::<usize>() + 3) * 4 > (budget - reserved).saturating_sub(weights) {
            return Ok(false);
        }
        let stream = &self.stream;
        let input = stream.alloc_zeros::<u32>(2).map_err(error)?;
        let mut output = stream.alloc_zeros::<f32>(1).map_err(error)?;
        let mut scratch = sizes
            .into_iter()
            .map(|n| stream.alloc_zeros::<f32>(n))
            .collect::<Result<Vec<_>, _>>()
            .map_err(error)?;
        let mut state = kv.state.borrow_mut();
        let capacity = state.capacity;
        let data = state.data.as_mut().expect("resident cache");
        stream.synchronize().map_err(error)?;
        if stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .is_err()
        {
            return Ok(false);
        }
        // Always leave capture mode before propagating a submission error.
        let recorded = self.record(&bank, data, capacity, &input, &mut output, &mut scratch);
        let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
        recorded.map_err(error)?;
        let Some(graph) = graph.map_err(error)? else {
            return Ok(false);
        };
        self.captured = Some(Captured {
            graph,
            budget,
            capacity,
            input,
            output,
            _scratch: scratch,
        });
        self.counts.0 += 1;
        Ok(true)
    }

    fn record(
        &self,
        weights: &HashMap<&str, &CudaSlice<f32>>,
        data: &mut CudaSlice<f32>,
        capacity: usize,
        input: &CudaSlice<u32>,
        output: &mut CudaSlice<f32>,
        scratch: &mut [CudaSlice<f32>],
    ) -> Result<(), DriverError> {
        let [
            x,
            norm,
            q,
            k,
            v,
            mixed,
            proj,
            residual,
            router,
            ids,
            shares,
            hidden,
            down,
            logits,
            table,
        ] = scratch
        else {
            unreachable!()
        };
        let f = &self.kernels;
        let kv = &f.kv;
        let m = &self.model.model;
        let e = m.size("embedding") as u32;
        let vocab = self.model.vocab as u32;
        let used = m.size("experts_used") as u32;
        let width = kv.width as u32;
        let half = width / 2;
        let heads = kv.heads as u32;
        let groups = kv.kv_heads as u32;
        let stride = groups * width;
        let pairs = stride / 2;
        let plane = capacity * stride as usize;
        let plane_arg = plane as u64;
        let epsilon = m.parameter("rms_epsilon") as f32;
        let scale = m.parameter("residual_scale") as f32;
        let factor = m.parameter("embedding_scale") as f32;
        let embedding = weights["token_embd.weight"];
        let block = |x, y, threads, warps| LaunchConfig {
            grid_dim: (x, y, 1),
            block_dim: (threads, warps, 1),
            shared_mem_bytes: 0,
        };
        let flat = |n: u32| block(n.div_ceil(256), 1, 256, 1);
        // SAFETY: Model::validate checks each matrix and router shape.
        // capture checks tile divisibility and allocates full-width scratch.
        // The caller bounds the token and position before every launch.
        // All pointers remain pinned until invalidate, before any placement
        // change. No operation outside this stream uses them during replay.
        macro_rules! launch {
            ($fun:expr,$cfg:expr,$($arg:expr),+) => {{
                let mut l = self.stream.launch_builder(&$fun);
                $(l.arg($arg);)+
                let cfg = $cfg;
                // SAFETY: argument sizes and lifetimes follow the invariants above.
                unsafe { l.launch(cfg) }?;
            }};
        }
        macro_rules! gemv {
            ($a:ident,$b:expr,$out:ident,$k:expr,$n:expr) => {
                launch!(
                    self.gemv,
                    block($n.div_ceil(32), 1, 32, 8),
                    &*$a,
                    $b,
                    &mut *$out,
                    &$k,
                    &$n
                )
            };
        }
        launch!(
            f.embed,
            flat(e),
            embedding,
            input,
            &mut *x,
            &e,
            &e,
            &vocab,
            &factor
        );
        launch!(
            f.rotary,
            flat(half),
            input,
            &mut *table,
            &0u32,
            &half,
            &half,
            &kv.base
        );
        for layer in 0..m.size("layers") {
            let w = |kind: &str| weights[format!("blk.{layer}.{kind}.weight").as_str()];
            launch!(
                f.rms,
                flat(1),
                &*x,
                w("attn_norm"),
                &mut *norm,
                &e,
                &epsilon
            );
            gemv!(norm, w("attn_q"), q, e, e);
            gemv!(norm, w("attn_k"), k, e, stride);
            gemv!(norm, w("attn_v"), v, e, stride);
            let offset = layer * 2 * plane;
            let mut cache = data.slice_mut(offset..offset + 2 * plane);
            launch!(
                f.append,
                flat(pairs),
                &*k,
                &*v,
                &*table,
                &mut cache,
                &pairs,
                &stride,
                &width,
                &plane_arg
            );
            let cache = cache.as_view();
            launch!(
                f.attention,
                block(heads, 1, 256, 1),
                &*q,
                &*table,
                &cache,
                &mut *mixed,
                &heads,
                &groups,
                &width,
                &plane_arg,
                &kv.scale
            );
            gemv!(mixed, w("attn_output"), proj, e, e);
            launch!(f.residual, flat(e), &*x, &*proj, &mut *residual, &e, &scale);
            launch!(
                f.rms,
                flat(1),
                &*residual,
                w("ffn_norm"),
                &mut *norm,
                &e,
                &epsilon
            );
            let experts = (w("ffn_gate_inp").len() / e as usize) as u32;
            let h = (w("ffn_gate_exps").len() / experts as usize / e as usize) as u32;
            gemv!(norm, w("ffn_gate_inp"), router, e, experts);
            launch!(
                f.route_topk,
                block(1, 1, 32, 1),
                &*router,
                &mut *ids,
                &experts,
                &used
            );
            launch!(
                f.route_weights,
                block(1, 1, 32, 1),
                &*router,
                &*ids,
                &mut *shares,
                &experts,
                &used
            );
            launch!(
                f.gate_up,
                block(h / 32, used, 32, 8),
                &*norm,
                w("ffn_gate_exps"),
                w("ffn_up_exps"),
                &*ids,
                &mut *hidden,
                &experts,
                &e,
                &h
            );
            launch!(
                f.selected,
                block(e / 32, used, 32, 8),
                &*hidden,
                w("ffn_down_exps"),
                &*ids,
                &mut *down,
                &experts,
                &1u32,
                &h,
                &e
            );
            launch!(
                f.expert_residual,
                flat(e),
                &*residual,
                &*down,
                &*shares,
                &mut *x,
                &e,
                &e,
                &used,
                &scale
            );
        }
        launch!(
            f.rms,
            flat(1),
            &*x,
            weights["output_norm.weight"],
            &mut *norm,
            &e,
            &epsilon
        );
        gemv!(norm, embedding, logits, e, vocab);
        launch!(f.token_top1, block(1, 1, 1024, 1), &*logits, output, &vocab);
        Ok(())
    }
}
