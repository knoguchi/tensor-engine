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

#[cfg(feature = "hybrid-trace")]
#[path = "hybrid_trace.rs"]
mod hybrid_trace;
#[path = "q8.rs"]
mod q8;
use q8::Q8Ops;
pub use q8::{
    BatchToken, ContinuousBatch, ExpertRankStats, ExternalExperts, GraniteQ8, KvPagePool,
    KvPageStats, PreparedQ8, Q8Session,
};

// One contiguous range of packed rows. Captured single-sequence launches
// read the position from the input instead of baking it into the graph.
struct Segment<'a> {
    data: &'a mut CudaSlice<f32>,
    rows: u32,
    position: Option<u32>,
}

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
        self.capture_bank(&bank, budget, &sizes, None)
    }

    fn capture_bank<T: cudarc::driver::DeviceRepr>(
        &mut self,
        bank: &HashMap<&str, &CudaSlice<T>>,
        budget: usize,
        sizes: &[usize],
        q8: Option<&Q8Ops>,
    ) -> Result<bool, TensorError> {
        let kv = &self.kernels.kv;
        let stream = &self.stream;
        let input = stream.alloc_zeros::<u32>(2).map_err(error)?;
        let mut output = stream.alloc_zeros::<f32>(1).map_err(error)?;
        let mut scratch = sizes
            .iter()
            .copied()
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
        let recorded = self.record(
            bank,
            &mut [Segment {
                data,
                rows: 1,
                position: None,
            }],
            &input,
            &mut output,
            &mut scratch,
            q8,
        );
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

    fn record<T: cudarc::driver::DeviceRepr>(
        &self,
        weights: &HashMap<&str, &CudaSlice<T>>,
        segments: &mut [Segment<'_>],
        input: &CudaSlice<u32>,
        output: &mut CudaSlice<f32>,
        scratch: &mut [CudaSlice<f32>],
        q8: Option<&Q8Ops>,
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
            extra @ ..,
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
        let rows = segments.iter().map(|s| s.rows).sum::<u32>();
        let outputs = segments.len() as u32;
        let count = rows * e;

        let paged = q8.is_some_and(|ops| ops.paged);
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
        let tile = |x, y, z| LaunchConfig {
            grid_dim: (x, y, z),
            block_dim: (32, 4, 1),
            shared_mem_bytes: 0,
        };
        let quantized = q8.and_then(|ops| ops.quantize.as_ref());
        let (extra, packed) = extra.split_at_mut(extra.len() - usize::from(quantized.is_some()));
        // Reuse one packed activation across projections with identical inputs.
        macro_rules! activation {
            ($dst:ident,$src:ident,$count:expr,$width:expr) => {
                let $dst = if let Some(ops) = quantized {
                    let len = $count;
                    launch!(ops.pack, flat(len), &*$src, &mut packed[0], &len, &$width);
                    &packed[0]
                } else {
                    &*$src
                };
            };
        }
        macro_rules! normalize {
            ($dst:ident,$src:expr,$weight:expr,$rows:expr) => {
                let cfg = block($rows, 1, 256, 1);
                let $dst = if let Some(ops) = quantized {
                    launch!(
                        ops.rms,
                        cfg,
                        $src,
                        $weight,
                        &mut *norm,
                        &e,
                        &epsilon,
                        &mut packed[0]
                    );
                    &packed[0]
                } else {
                    launch!(f.rms, cfg, $src, $weight, &mut *norm, &e, &epsilon);
                    &*norm
                };
            };
        }
        let warps = if quantized.is_none() { 8 } else { 4 };
        macro_rules! gemv {
            ($batch:expr,$a:ident,$b:expr,$out:ident,$k:expr,$n:expr) => {
                if let Some(ops) = q8 {
                    if $batch == 1 {
                        launch!(
                            ops.vector,
                            block($n.div_ceil(warps), 1, 32, warps),
                            &*$a,
                            $b,
                            &mut *$out,
                            &$k,
                            &$n
                        );
                    } else if let Some(q81) = quantized {
                        let (kernel, cfg) = q81
                            .dense
                            .select($batch, $k, $n)
                            .expect("validated Q8_1 dimensions and row grid");
                        launch!(*kernel, cfg, &*$a, $b, &mut *$out, &$batch, &$k, &$n);
                    } else {
                        launch!(
                            ops.matrix,
                            tile($n.div_ceil(32), 1, rows.div_ceil(32)),
                            &*$a,
                            $b,
                            &0u64,
                            &mut *$out,
                            &rows,
                            &1u32,
                            &$k,
                            &$n
                        );
                    }
                } else {
                    launch!(
                        self.gemv,
                        block($n.div_ceil(32), 1, 32, 8),
                        &*$a,
                        $b,
                        &mut *$out,
                        &$k,
                        &$n
                    );
                }
            };
        }
        launch!(
            f.embed,
            flat(count),
            embedding,
            input,
            &mut *x,
            &count,
            &e,
            &vocab,
            &factor
        );
        let mut cursor = 0;
        for segment in &*segments {
            let angles = segment.rows * half;
            let end = cursor + 1 + 2 * angles as usize;
            let mut rope = table.slice_mut(cursor..end);
            if let Some(position) = segment.position {
                launch!(
                    f.rotary,
                    flat(angles),
                    &0u64,
                    &mut rope,
                    &position,
                    &angles,
                    &half,
                    &kv.base
                );
            } else {
                launch!(
                    f.rotary,
                    flat(angles),
                    input,
                    &mut rope,
                    &0u32,
                    &angles,
                    &half,
                    &kv.base
                );
            }
            cursor = end;
        }
        for layer in 0..m.size("layers") {
            let w = |kind: &str| weights[format!("blk.{layer}.{kind}.weight").as_str()];
            normalize!(attn, &*x, w("attn_norm"), rows);
            #[cfg(feature = "hybrid-trace")]
            let trace = q8.and_then(|o| o.trace.as_ref()).map(|t| (t, t.next()));
            #[cfg(feature = "hybrid-trace")]
            if let Some((t, job)) = trace
                && t.output.is_some()
            {
                t.save(
                    &self.stream,
                    job,
                    "attn",
                    attn,
                    (rows * e / 32 * 9) as usize,
                )?;
            }
            if let Some(ops) = quantized.filter(|_| rows == 1) {
                // Both widths are multiples of 64, so every warp has a column.
                launch!(
                    ops.qkv,
                    block((e + 2 * stride) / warps, 1, 32, warps),
                    attn,
                    w("attn_q"),
                    w("attn_k"),
                    w("attn_v"),
                    &mut *q,
                    &mut *k,
                    &mut *v,
                    &e,
                    &stride
                );
            } else {
                gemv!(rows, attn, w("attn_q"), q, e, e);
                gemv!(rows, attn, w("attn_k"), k, e, stride);
                gemv!(rows, attn, w("attn_v"), v, e, stride);
            }
            // Only attention is sequence-local. All projections and expert
            // dispatch operate on the full packed row set.
            let mut first = 0;
            for (index, segment) in segments.iter_mut().enumerate() {
                let rows = segment.rows;
                let end = first + rows;
                let data = &mut *segment.data;
                let pairs = rows * stride / 2;
                let keys = k.slice((first * stride) as usize..(end * stride) as usize);
                let values = v.slice((first * stride) as usize..(end * stride) as usize);
                let queries = q.slice((first * e) as usize..(end * e) as usize);
                let mut result = mixed.slice_mut((first * e) as usize..(end * e) as usize);
                let rope = table
                    .slice(index + (first * width) as usize..index + 1 + (end * width) as usize);
                first = end;
                let plane = if paged {
                    data.len() / 2
                } else {
                    data.len() / (2 * m.size("layers"))
                };
                let capacity = if paged {
                    plane * q8::PAGE_TOKENS
                } else {
                    plane / stride as usize
                };
                let records = logits.len() / (kv.heads * (kv.width + 2));
                let parts = capacity.div_ceil(16).min(32).min(records) as u32;
                let offset = if paged { 0 } else { layer * 2 * plane };
                let plane_arg = if paged {
                    (1u64 << 63) | layer as u64
                } else {
                    plane as u64
                };
                let mut cache = data.slice_mut(offset..offset + 2 * plane);
                launch!(
                    f.append,
                    flat(pairs),
                    &keys,
                    &values,
                    &rope,
                    &mut cache,
                    &pairs,
                    &stride,
                    &width,
                    &plane_arg
                );
                let cache = cache.as_view();
                if rows == 1 && width >= 32 && 256 % width == 0 && parts >= 4 {
                    // Reuse the idle vocabulary buffer until the final projection.
                    launch!(
                        f.split,
                        block(heads, parts, 256, 1),
                        &queries,
                        &rope,
                        &cache,
                        &mut *logits,
                        &groups,
                        &width,
                        &plane_arg,
                        &kv.scale
                    );
                    launch!(
                        f.merge,
                        block(heads, 1, width, 1),
                        &*logits,
                        &mut result,
                        &width,
                        &parts
                    );
                } else {
                    let (kernel, cfg, size) = f.attention_launch(rows, heads, width);
                    launch!(
                        *kernel,
                        cfg,
                        &queries,
                        &rope,
                        &cache,
                        &mut result,
                        &heads,
                        &groups,
                        &size,
                        &plane_arg,
                        &kv.scale
                    );
                }
            }
            activation!(context, mixed, count, e);
            gemv!(rows, context, w("attn_output"), proj, e, e);
            launch!(
                f.residual,
                flat(count),
                &*x,
                &*proj,
                &mut *residual,
                &count,
                &scale
            );
            // After the final KV append only the last token reaches the
            // vocabulary projection. Its FFN can use the single-row path.
            let rows = if outputs == 1 && layer + 1 == m.size("layers") {
                1
            } else {
                rows
            };
            let offset = (count - rows * e) as usize;
            let count = rows * e;
            let residual = residual.slice(offset..);
            normalize!(ffn, &residual, w("ffn_norm"), rows);
            let (experts, h) = if let Some(ops) = q8 {
                ops.dims[layer]
            } else {
                let experts = (w("ffn_gate_inp").len() / e as usize) as u32;
                let h = (w("ffn_gate_exps").len() / experts as usize / e as usize) as u32;
                (experts, h)
            };
            // The previous projection consumed mixed. Reuse that storage
            // when it fits all 32 rows of 32 partial sums.
            if let Some(ops) = q8.filter(|_| rows == 1 && e >= 1024) {
                launch!(
                    ops.router_partial,
                    block(32, 1, 32, 8),
                    &*norm,
                    w("ffn_gate_inp"),
                    &mut *mixed,
                    &e,
                    &experts
                );
                launch!(
                    ops.router_select,
                    block(1, 1, 32, experts),
                    &*mixed,
                    &mut *ids,
                    &mut *shares,
                    &experts,
                    &used
                );
            } else {
                if let Some(ops) = q8 {
                    launch!(
                        ops.router,
                        block(rows, 1, 32, 8),
                        &*norm,
                        w("ffn_gate_inp"),
                        &mut *router,
                        &e,
                        &experts
                    );
                } else {
                    gemv!(rows, norm, w("ffn_gate_inp"), router, e, experts);
                }
                launch!(
                    f.route_topk,
                    block(rows, 1, 32, 1),
                    &*router,
                    &mut *ids,
                    &experts,
                    &used
                );
                launch!(
                    f.route_weights,
                    block(rows, 1, 32, 1),
                    &*router,
                    &*ids,
                    &mut *shares,
                    &experts,
                    &used
                );
            }

            #[cfg(feature = "hybrid-trace")]
            if let Some((t, job)) = trace {
                if let Some((jobs, _)) = &t.replace
                    && jobs.contains(&job)
                {
                    t.verify(&self.stream, job, ids, ffn, rows)?;
                }
                if t.output.is_some() {
                    t.save(&self.stream, job, "ffn", ffn, (rows * e / 32 * 9) as usize)?;
                    t.save(&self.stream, job, "ids", ids, (rows * used) as usize)?;
                    t.save(&self.stream, job, "shares", shares, (rows * used) as usize)?;
                }
            }
            if let Some(parallel) = q8.and_then(|ops| ops.parallel.as_ref()) {
                // Only eager ordered Q8_1 batches can own distributed weights.
                parallel.borrow_mut().dispatch(
                    &self.stream,
                    layer,
                    rows,
                    ffn,
                    ids,
                    (hidden, down),
                )?;
            } else if rows > 1 {
                let ops = q8.expect("multi-row Q8");
                let routes = rows * used;
                if let Some(q) = quantized {
                    let layout = tensor_engine_cuda::GroupLayout::new(routes, experts)
                        .expect("validated Q8 route table");
                    let glu = if q.grouped.uses_pipeline(routes) {
                        q.pipelined_glu.as_ref().expect("SM80 fused module")
                    } else {
                        &q.glu
                    };
                    launch!(*q.grouped.routes(), layout.prepare(), &mut *ids, &routes);
                    // The normalized input still occupies packed[0]. Write
                    // Q8_1 GLU blocks into hidden until Down consumes them.
                    launch!(
                        *glu,
                        layout.tiles(h * 2),
                        ffn,
                        w("ffn_gate_exps"),
                        w("ffn_up_exps"),
                        &*ids,
                        &mut *hidden,
                        &routes,
                        &used,
                        &e,
                        &h
                    );
                    #[cfg(feature = "hybrid-trace")]
                    if let Some((t, job)) = trace
                        && t.output.is_some()
                        && (job == 0 || job == 48)
                    {
                        // Reconstruct the two accumulators before the fused
                        // SwiGLU epilogue using the same grouped MMQ loop.
                        for (name, key) in [("gate", "ffn_gate_exps"), ("up", "ffn_up_exps")] {
                            let mut result =
                                self.stream.alloc_zeros::<f32>((routes * h) as usize)?;
                            launch!(
                                *q.grouped.product(routes),
                                layout.tiles(h),
                                ffn,
                                w(key),
                                &*ids,
                                &mut result,
                                &routes,
                                &used,
                                &e,
                                &h
                            );
                            t.save(&self.stream, job, name, &result, (routes * h) as usize)?;
                        }
                        t.save(
                            &self.stream,
                            job,
                            "packed",
                            hidden,
                            (routes * h / 32 * 9) as usize,
                        )?;
                    }
                    if q.down.fuse(rows as usize) {
                        // Fuse the weighted route sum into Down. Each row of
                        // down now accumulates all choices for a single token.
                        self.stream.memset_zeros(&mut *down)?;
                        launch!(
                            *q.grouped.weighted_sum(routes),
                            layout.tiles(e),
                            &*hidden,
                            w("ffn_down_exps"),
                            &*ids,
                            &mut *down,
                            &routes,
                            &1u32,
                            &h,
                            &e,
                            &used,
                            &*shares
                        );
                        launch!(
                            f.residual,
                            flat(count),
                            &residual,
                            &*down,
                            &mut *x,
                            &count,
                            &scale
                        );
                        continue;
                    }
                    launch!(
                        *q.grouped.product(routes),
                        layout.tiles(e),
                        &*hidden,
                        w("ffn_down_exps"),
                        &*ids,
                        &mut *down,
                        &routes,
                        &1u32,
                        &h,
                        &e
                    );
                } else {
                    let cfg = |cols| tile(cols / 64 * 4, experts, routes.div_ceil(1024));
                    let gate = &mut *hidden;
                    let [up, activated] = extra else {
                        unreachable!()
                    };
                    for (name, out) in [("ffn_gate_exps", &mut *gate), ("ffn_up_exps", &mut *up)] {
                        launch!(
                            ops.matrix,
                            cfg(h),
                            ffn,
                            w(name),
                            &*ids,
                            out,
                            &routes,
                            &used,
                            &e,
                            &h
                        );
                    }
                    let len = routes * h;
                    launch!(f.silu, flat(len), &*gate, &*up, &mut *activated, &len);
                    launch!(
                        ops.matrix,
                        cfg(e),
                        &*activated,
                        w("ffn_down_exps"),
                        &*ids,
                        &mut *down,
                        &routes,
                        &1u32,
                        &h,
                        &e
                    );
                }
            } else {
                let columns = if q8.is_some() { warps } else { 32 };
                launch!(
                    f.gate_up,
                    block(h / columns, used, 32, warps),
                    ffn,
                    w("ffn_gate_exps"),
                    w("ffn_up_exps"),
                    &*ids,
                    &mut *hidden,
                    &experts,
                    &e,
                    &h
                );
                activation!(activated, hidden, used * h, h);
                launch!(
                    f.selected,
                    block(e / columns, used, 32, warps),
                    activated,
                    w("ffn_down_exps"),
                    &*ids,
                    &mut *down,
                    &experts,
                    &1u32,
                    &h,
                    &e
                );
            }
            #[cfg(feature = "hybrid-trace")]
            if let Some((t, job)) = trace {
                if let Some((jobs, _)) = &t.replace
                    && jobs.contains(&job)
                {
                    t.inject(&self.stream, job, down)?;
                }
                if t.output.is_some() {
                    t.save(&self.stream, job, "down", down, (count * used) as usize)?;
                }
            }
            let mut result = x.slice_mut(offset..);
            launch!(
                f.expert_residual,
                flat(count),
                &residual,
                &*down,
                &*shares,
                &mut result,
                &count,
                &e,
                &used,
                &scale
            );
            #[cfg(feature = "hybrid-trace")]
            if let Some((t, job)) = trace
                && t.output.is_some()
            {
                t.save(&self.stream, job, "residual", x, offset + count as usize)?;
            }
        }
        // Gather only the final hidden state of each request for sampling.
        let last = if outputs == 1 {
            x.slice((count - e) as usize..)
        } else {
            let mut end = 0;
            for (i, segment) in segments.iter().enumerate() {
                let width = e as usize;
                end += segment.rows as usize * width;
                self.stream.memcpy_dtod(
                    &x.slice(end - width..end),
                    &mut mixed.slice_mut(i * width..(i + 1) * width),
                )?;
            }
            mixed.slice(..(outputs * e) as usize)
        };
        normalize!(last_norm, &last, weights["output_norm.weight"], outputs);
        gemv!(outputs, last_norm, embedding, logits, e, vocab);
        #[cfg(feature = "hybrid-trace")]
        if let Some(t) = q8.and_then(|o| o.trace.as_ref())
            && t.output.is_some()
        {
            t.save(
                &self.stream,
                t.last(),
                "logits",
                logits,
                (outputs * vocab) as usize,
            )?;
        }
        launch!(
            f.token_top1,
            block(outputs, 1, 1024, 1),
            &*logits,
            output,
            &vocab
        );
        Ok(())
    }
}
