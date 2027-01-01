//! Resident Granite MoE. One synchronous submission per continuous batch.
use crate::weights::Model;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{
    collections::HashMap,
    io::{Error, Read, Result},
    ptr::NonNull,
};

type Handle<T> = Retained<ProtocolObject<T>>;
type Buffer = Handle<dyn MTLBuffer>;
const PAGE: usize = 16;
const MAX_PARTS: usize = 64;

#[derive(Default, Clone)]
struct Sequence {
    pages: Vec<u32>,
    len: usize,
}

/// Logical shared-memory traffic and live Metal buffer sizes in bytes.
#[derive(Default, Clone, Copy, Debug)]
pub struct MetalStats {
    pub weight_bytes: usize,
    pub buffer_bytes: usize,
    pub input_bytes: usize,
    pub output_bytes: usize,
    pub dispatches: usize,
    pub live_pages: usize,
}

/// Packed Q8_0 model with a fixed KV pool shared by independent request IDs.
pub struct MetalGranite {
    queue: Handle<dyn MTLCommandQueue>,
    kernels: HashMap<&'static str, Handle<dyn MTLComputePipelineState>>,
    weights: HashMap<String, Buffer>,
    model: Model,
    vocab: usize,
    hidden: usize,
    capacity: usize,
    pages: usize,
    free: Vec<u32>,
    sequences: HashMap<u64, Sequence>,
    stats: MetalStats,
    allocations: usize,
    kv: Buffer,
    meta: Buffer,
    x: Buffer,
    norm: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    mixed: Buffer,
    partials: Buffer,
    ids: Buffer,
    order: Buffer,
    tiles: Buffer,
    prob: Buffer,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
    scores: Buffer,
    out: Buffer,
}

fn count(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |a, b| a.checked_mul(*b))
        .filter(|&n| n > 0 && n <= u32::MAX as usize)
        .ok_or_else(|| Error::other("invalid Metal dimensions"))
}

// Rounding up the 32 separate route counts can cost at most 31 extra tiles.
// The GPU checks the actual count, avoiding a host readback.
fn tile_bound(routes: usize) -> usize {
    routes.div_ceil(64) + 31
}

fn threads(name: &str) -> usize {
    match name {
        "expert_tiles" | "tiled_mm" | "expert_glu" | "dense_qkv" | "dense_residual" => 128,
        "route" => 256,
        _ => 32,
    }
}

impl MetalGranite {
    /// Read export.py --q8. Reserve 16 tokens per page and scratch for
    /// at most capacity tokens across all requests in a single batch.
    pub fn read(
        metadata: &str,
        mut reader: impl Read,
        pages: usize,
        capacity: usize,
    ) -> Result<Self> {
        let (model, _) = Model::parse(
            metadata
                .strip_prefix("granite-q8_0-v1\n")
                .ok_or_else(|| Error::other("expected packed Granite"))?,
        )?;
        let e = model.size("embedding");
        let layers = model.size("layers");
        let used = model.size("experts_used");
        let kv_width = model.size("kv_heads") * 64;
        let shape = |name: &str| &model.weights.iter().find(|w| w.name == name).unwrap().shape;
        let vocab = shape("token_embd.weight")[1];
        let hidden = shape("blk.0.ffn_gate_exps.weight")[2];
        if e != model.size("heads") * 64
            || !hidden.is_multiple_of(32)
            || (0..layers)
                .any(|i| shape(&format!("blk.{i}.ffn_gate_exps.weight")) != &[32, e, hidden])
        {
            return Err(Error::other(
                "Metal requires 64-wide heads, 32 experts and aligned hidden width",
            ));
        }
        let pool = count(&[layers, pages, PAGE, 2, kv_width])?;
        let tokens = count(&[capacity, e])?;
        let routes = count(&[capacity, used])?;
        let activations = count(&[routes, hidden])?;
        let device =
            MTLCreateSystemDefaultDevice().ok_or_else(|| Error::other("no Metal device"))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| Error::other("no Metal queue"))?;
        let options = MTLCompileOptions::new();
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let lib = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(include_str!("../kernels/granite.metal")),
                Some(&options),
            )
            .map_err(|e| Error::other(e.to_string()))?;
        let mut kernels = HashMap::new();
        for name in [
            "embed",
            "expert_tiles",
            "tiled_mm",
            "expert_glu",
            "rms",
            "product",
            "rotate_store",
            "dense_qkv",
            "dense_residual",
            "attend",
            "merge_attention",
            "flash_prefill",
            "route",
            "glu",
            "residual",
            "greedy",
        ] {
            let f = lib
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| Error::other(name))?;
            let pipeline = device
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| Error::other(e.to_string()))?;
            if pipeline.threadExecutionWidth() != 32 {
                return Err(Error::other("requires 32-lane SIMD"));
            }
            if pipeline.maxTotalThreadsPerThreadgroup() < threads(name) {
                return Err(Error::other("insufficient Metal threadgroup capacity"));
            }
            kernels.insert(name, pipeline);
        }
        let mut bytes = 0;
        let mut allocations = 0;
        let mut alloc = |n| {
            let b = device
                .newBufferWithLength_options(n, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| Error::other("Metal allocation failed"))?;
            bytes += b.length();
            allocations += 1;
            Ok::<_, Error>(b)
        };
        let mut weights = HashMap::new();
        let mut stats = MetalStats::default();
        for w in &model.weights {
            let n = count(&w.shape)?;
            let size = if w.shape.len() > 1 && !w.name.ends_with(".ffn_gate_inp.weight") {
                if !n.is_multiple_of(32) {
                    return Err(Error::other("unaligned Q8 tensor"));
                }
                n + n / 16
            } else {
                4 * n
            };
            let b = alloc(size)?;
            // SAFETY: newly allocated, zero-initialized shared storage, not yet submitted.
            reader.read_exact(unsafe {
                std::slice::from_raw_parts_mut(b.contents().cast::<u8>().as_ptr(), size)
            })?;
            stats.weight_bytes += size;
            weights.insert(w.name.clone(), b);
        }
        let mut floats = |n| alloc(n * 4);
        let mut result = Self {
            kv: floats(pool)?,
            meta: floats(4 * capacity + pages)?,
            x: floats(tokens)?,
            norm: floats(tokens)?,
            q: floats(tokens)?,
            k: floats(kv_width)?,
            v: floats(kv_width)?,
            mixed: floats(tokens)?,
            partials: floats(count(&[model.size("heads"), pages.min(MAX_PARTS), 66])?)?,
            ids: floats(routes)?,
            order: floats(routes)?,
            tiles: floats(4 * tile_bound(routes))?,
            prob: floats(routes)?,
            gate: floats(activations)?,
            up: floats(used * hidden)?,
            down: floats(count(&[routes, e])?)?,
            scores: floats(count(&[capacity.min(pages), vocab])?)?,
            out: floats(capacity)?,
            queue,
            kernels,
            weights,
            model,
            vocab,
            hidden,
            capacity,
            pages,
            free: (0..pages as u32).rev().collect(),
            sequences: HashMap::new(),
            stats,
            allocations,
        };
        result.stats.buffer_bytes = bytes;
        Ok(result)
    }

    /// Shared Metal buffers allocated for this model, including KV and scratch.
    /// All are created at load time and remain live until the model is dropped.
    pub fn buffer_allocations(&self) -> usize {
        self.allocations
    }

    pub fn stats(&self) -> MetalStats {
        self.stats
    }

    /// Release a request between submissions. The next batch may reuse its pages.
    pub fn cancel(&mut self, id: u64) -> bool {
        if let Some(s) = self.sequences.remove(&id) {
            self.free.extend(s.pages);
            self.stats.live_pages = self.pages - self.free.len();
            true
        } else {
            false
        }
    }

    /// Append one or more tokens per request. Return greedy next IDs in input order.
    /// Invalid batches and failed submissions leave all committed prefixes intact.
    pub fn batch(&mut self, requests: &[(u64, &[u32])]) -> Result<Vec<u32>> {
        let rows = requests
            .iter()
            .try_fold(0usize, |n, r| n.checked_add(r.1.len()))
            .filter(|&n| n > 0 && n <= self.capacity)
            .ok_or_else(|| Error::other("invalid batch size"))?;
        let mut pending = HashMap::new();
        let mut remaining = self.free.len();
        let mut meta = vec![0u32; 3 * rows + requests.len()];
        let mut row = 0;
        for (i, &(id, tokens)) in requests.iter().enumerate() {
            if tokens.is_empty()
                || pending.contains_key(&id)
                || tokens.iter().any(|&t| t as usize >= self.vocab)
            {
                return Err(Error::other("invalid tokens or duplicate request"));
            }
            let mut s = self.sequences.get(&id).cloned().unwrap_or_default();
            while s.pages.len() < (s.len + tokens.len()).div_ceil(PAGE) {
                remaining = remaining
                    .checked_sub(1)
                    .ok_or_else(|| Error::other("KV pool exhausted"))?;
                s.pages.push(self.free[remaining]);
            }
            let offset = meta.len() as u32;
            for &token in tokens {
                meta[3 * row..3 * row + 3].copy_from_slice(&[token, s.len as u32, offset]);
                row += 1;
                s.len += 1;
            }
            meta[3 * rows + i] = (row - 1) as u32;
            meta.extend_from_slice(&s.pages);
            pending.insert(id, s);
        }
        // SAFETY: at most four words per row plus the disjoint page lists.
        // Previous work completed before this exclusive borrow.
        unsafe {
            self.meta
                .contents()
                .cast::<u32>()
                .as_ptr()
                .copy_from_nonoverlapping(meta.as_ptr(), meta.len())
        };
        let launches =
            objc2::rc::autoreleasepool(|_| self.run(rows, requests.len(), meta[1] as usize + 1))?;
        // SAFETY: the completed greedy kernel wrote one ID per request.
        let result = unsafe {
            std::slice::from_raw_parts(self.out.contents().cast::<u32>().as_ptr(), requests.len())
        }
        .to_vec();
        self.free.truncate(remaining);
        self.sequences.extend(pending);
        self.stats.live_pages = self.pages - remaining;
        self.stats.dispatches += launches;
        self.stats.input_bytes += meta.len() * 4;
        self.stats.output_bytes += result.len() * 4;
        Ok(result)
    }

    fn run(&self, rows: usize, batch: usize, first_len: usize) -> Result<usize> {
        let cmd = self
            .queue
            .commandBuffer()
            .ok_or_else(|| Error::other("no command buffer"))?;
        let enc = cmd
            .computeCommandEncoder()
            .ok_or_else(|| Error::other("no compute encoder"))?;
        let mut launches = 0;
        let mut dispatch = |name: &str, groups: usize, buffers: &[&Buffer], params: &[usize]| {
            enc.setComputePipelineState(&self.kernels[name]);
            for (i, b) in buffers.iter().enumerate() {
                // SAFETY: bindings match granite.metal and are retained through completion.
                unsafe { enc.setBuffer_offset_atIndex(Some(b), 0, i) };
            }
            let mut words = [0u32; 6];
            for (dst, &v) in words.iter_mut().zip(params) {
                *dst = v as u32;
            }
            // SAFETY: Metal copies the constant parameter array at encoding time.
            unsafe {
                enc.setBytes_length_atIndex(NonNull::from(&words).cast(), size_of_val(&words), 8)
            };
            let size = |width| MTLSize {
                width,
                height: 1,
                depth: 1,
            };
            enc.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(threads(name)));
            launches += 1;
        };
        let m = &self.model;
        let bits = |key| (m.parameter(key) as f32).to_bits() as usize;
        let e = m.size("embedding");
        let heads = m.size("heads");
        let kv = m.size("kv_heads");
        let used = m.size("experts_used");
        let h = self.hidden;
        let eps = bits("rms_epsilon");
        let scale = bits("residual_scale");
        let embedding = &self.weights["token_embd.weight"];
        dispatch(
            "embed",
            rows * e / 32,
            &[embedding, &self.meta, &self.x],
            &[e, e * self.vocab, bits("embedding_scale")],
        );
        for layer in 0..m.size("layers") {
            let w = |key: &str| &self.weights[&format!("blk.{layer}.{key}.weight")];
            dispatch(
                "rms",
                rows,
                &[&self.x, w("attn_norm"), &self.norm, &self.meta],
                &[e, eps, 0],
            );
            let base = layer * self.pages * PAGE;
            // Future steps need every key and value. Only the last query
            // contributes to the final logits of a single request.
            let first = if batch == 1 && layer + 1 == m.size("layers") {
                rows - 1
            } else {
                0
            };
            let query_blocks = (rows - first).div_ceil(64) * heads;
            if rows > 1 {
                dispatch(
                    "dense_qkv",
                    query_blocks + rows.div_ceil(64) * 2 * kv,
                    &[
                        &self.norm,
                        w("attn_q"),
                        w("attn_k"),
                        w("attn_v"),
                        &self.q,
                        &self.kv,
                        &self.meta,
                    ],
                    &[e, rows, kv, base, bits("rope_base"), first],
                );
            } else {
                for (key, n, y) in [
                    ("attn_q", e, &self.q),
                    ("attn_k", kv * 64, &self.k),
                    ("attn_v", kv * 64, &self.v),
                ] {
                    dispatch(
                        "product",
                        n,
                        &[&self.norm, w(key), y, &self.ids],
                        &[e, n, e * n, 0, 1],
                    );
                }
                dispatch(
                    "rotate_store",
                    heads,
                    &[&self.q, &self.k, &self.v, &self.kv, &self.meta],
                    &[heads, kv, base, bits("rope_base")],
                );
            }
            // Rows in one Flash Attention tile must share a page table.
            let flash = batch == 1 && rows > 1;
            let parts = if rows == 1 {
                first_len.div_ceil(PAGE).min(MAX_PARTS)
            } else {
                1
            };
            dispatch(
                if flash { "flash_prefill" } else { "attend" },
                if flash {
                    (rows - first).div_ceil(8) * heads
                } else {
                    rows * heads * parts
                },
                &[
                    &self.q,
                    &self.kv,
                    &self.meta,
                    if parts > 1 {
                        &self.partials
                    } else {
                        &self.mixed
                    },
                ],
                &[
                    heads,
                    kv,
                    base,
                    bits("attention_scale"),
                    if flash { rows } else { parts },
                    first,
                ],
            );
            if parts > 1 {
                dispatch(
                    "merge_attention",
                    heads,
                    &[&self.partials, &self.mixed],
                    &[parts],
                );
            }
            if rows > 1 {
                dispatch(
                    "dense_residual",
                    query_blocks,
                    &[&self.mixed, w("attn_output"), &self.x],
                    &[e, rows, kv, 0, scale, first],
                );
            } else {
                dispatch(
                    "product",
                    e,
                    &[&self.mixed, w("attn_output"), &self.q, &self.ids],
                    &[e, e, e * e, 0, 1],
                );
                dispatch(
                    "residual",
                    e / 32,
                    &[&self.x, &self.q, &self.prob, &self.meta],
                    &[e, 1, scale, 0],
                );
            }
            // The last KV writes are complete. No later layer consumes
            // the other FFN rows, so route just the requested logits.
            let last = layer + 1 == m.size("layers") && batch < rows;
            let gather = if last { rows } else { 0 };
            let rows = if last { batch } else { rows };
            dispatch(
                "rms",
                rows,
                &[&self.x, w("ffn_norm"), &self.norm, &self.meta],
                &[e, eps, gather],
            );
            dispatch(
                "route",
                rows,
                &[&self.norm, w("ffn_gate_inp"), &self.ids, &self.prob],
                &[e, used],
            );
            let routes = rows * used;
            let grouped = rows > 1;
            if grouped {
                dispatch(
                    "expert_tiles",
                    1,
                    &[&self.ids, &self.order, &self.tiles],
                    &[routes],
                );
                dispatch(
                    "expert_glu",
                    tile_bound(routes) * (h / 32),
                    &[
                        &self.norm,
                        w("ffn_gate_exps"),
                        &self.gate,
                        &self.order,
                        &self.tiles,
                        w("ffn_up_exps"),
                    ],
                    &[e, h, 32 * e * h, 1, used],
                );
                dispatch(
                    "tiled_mm",
                    tile_bound(routes) * e.div_ceil(64),
                    &[
                        &self.gate,
                        w("ffn_down_exps"),
                        &self.down,
                        &self.order,
                        &self.tiles,
                    ],
                    &[h, e, 32 * e * h, 2, used],
                );
            } else {
                for (key, y) in [("ffn_gate_exps", &self.gate), ("ffn_up_exps", &self.up)] {
                    dispatch(
                        "product",
                        routes * h,
                        &[&self.norm, w(key), y, &self.ids],
                        &[e, h, 32 * e * h, 1, used],
                    );
                }
                dispatch("glu", routes * h / 32, &[&self.gate, &self.up], &[]);
                dispatch(
                    "product",
                    routes * e,
                    &[&self.gate, w("ffn_down_exps"), &self.down, &self.ids],
                    &[h, e, 32 * e * h, 2, used],
                );
            }
            dispatch(
                "residual",
                rows * e / 32,
                &[&self.x, &self.down, &self.prob, &self.meta],
                &[e, used, scale, 1, gather],
            );
        }
        dispatch(
            "rms",
            batch,
            &[
                &self.x,
                &self.weights["output_norm.weight"],
                &self.norm,
                &self.meta,
            ],
            &[e, eps, rows],
        );
        dispatch(
            "product",
            batch * self.vocab,
            &[&self.norm, embedding, &self.scores, &self.ids],
            &[e, self.vocab, e * self.vocab, 0, 1],
        );
        dispatch("greedy", batch, &[&self.scores, &self.out], &[self.vocab]);
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        if cmd.status() != MTLCommandBufferStatus::Completed {
            return Err(Error::other(format!("Metal failed: {:?}", cmd.error())));
        }
        Ok(launches)
    }
}

#[cfg(test)]
mod tests;
