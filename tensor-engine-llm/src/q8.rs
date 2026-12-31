//! Fully resident CUDA path for the Granite Q8_0 export.
use super::*;
use crate::weights::Model;
use std::io::Read;
use tensor_engine_core::ErrorCode;
use tensor_engine_cuda::{GroupLayout, GroupedQ81};

#[path = "batch.rs"]
mod batch;
#[path = "prepared.rs"]
mod prepared;
pub use prepared::PreparedQ8;
#[path = "parallel.rs"]
mod parallel;
pub use parallel::{ExpertRankStats, ExternalExperts};
#[path = "pages.rs"]
mod pages;
pub use batch::{BatchToken, ContinuousBatch};
pub(in crate::granite) use pages::PAGE_TOKENS;
pub use pages::{KvPagePool, KvPageStats};

const EXPERT_SM80: &str = include_str!(concat!(env!("OUT_DIR"), "/expert_sm80.ptx"));

/// A packed host model. Floating-point routers and normalization weights
/// retain their original precision.
pub struct GraniteQ8 {
    granite: Granite,
    bank: Vec<Vec<u8>>,
    bytes: usize,
    dims: Vec<(u32, u32)>,
}

#[derive(Clone, Copy)]
pub(super) enum Down {
    Auto,
    Ordered,
    Fused,
}

impl Down {
    // Use the same decision for scratch allocation and launch. Single-row
    // decode and the final layer always use selected matrix products.
    pub(super) fn fuse(self, rows: usize) -> bool {
        match self {
            Self::Auto => rows >= 2048,
            Self::Ordered => false,
            Self::Fused => rows > 1,
        }
    }
}

#[test]
fn down_boundary() {
    assert!(!Down::Auto.fuse(1));
    assert!(!Down::Auto.fuse(2047));
    assert!(Down::Auto.fuse(2048));
    assert!(!Down::Fused.fuse(1));
    assert!(Down::Fused.fuse(2));
    assert!(!Down::Ordered.fuse(4096));
}

pub(super) struct ActivationKernels {
    pub down: Down,
    pub pack: CudaFunction,
    pub rms: CudaFunction,
    pub dense: tensor_engine_cuda::Q81Gemm,
    pub grouped: GroupedQ81,
    pub glu: CudaFunction,
    pub pipelined_glu: Option<CudaFunction>,
    pub qkv: CudaFunction,
}

pub(super) struct Q8Ops {
    #[cfg(feature = "hybrid-trace")]
    pub trace: Option<super::hybrid_trace::Trace>,
    pub parallel: Option<std::cell::RefCell<parallel::Parallel>>,
    pub paged: bool,
    pub quantize: Option<ActivationKernels>,
    pub vector: CudaFunction,
    pub matrix: CudaFunction,
    pub router: CudaFunction,
    pub router_partial: CudaFunction,
    pub router_select: CudaFunction,
    pub dims: Vec<(u32, u32)>,
}

/// A single CUDA sequence. The graph is destroyed before its weight bank.
pub struct Q8Session<'a> {
    peak: usize,
    decode_work: usize,
    decoder: Decoder<'a, Device>,
    pages: Option<pages::Pages>,
    bank: HashMap<&'a str, CudaSlice<u8>>,
    ops: Q8Ops,
    cache: Cache,
    budget: usize,
    bytes: usize,
}

fn exhausted() -> TensorError {
    TensorError::new(
        ErrorCode::ResourceExhausted,
        "Q8 weights, KV and workspace must fit on device",
    )
}

impl GraniteQ8 {
    /// Read the versioned metadata and byte stream from export.py --q8.
    pub fn read(metadata: &str, mut reader: impl Read) -> Result<Self, Box<dyn std::error::Error>> {
        let (model, _) = Model::parse(
            metadata
                .strip_prefix("granite-q8_0-v1\n")
                .ok_or("expected Granite Q8_0 metadata")?,
        )?;
        let e = model.size("embedding");
        let width = e / model.size("heads");
        if e > i32::MAX as usize / 3
            || !e.is_multiple_of(64)
            || width > 256
            || !(width * model.size("kv_heads")).is_multiple_of(64)
        {
            return Err("unsupported Q8 attention dimensions".into());
        }
        let mut dims = Vec::new();
        for layer in 0..model.size("layers") {
            let name = format!("blk.{layer}.ffn_gate_exps.weight");
            let shape = &model.weights.iter().find(|w| w.name == name).unwrap().shape;
            if shape[0] > 32 || !shape[2].is_multiple_of(64) || shape[2] > i32::MAX as usize {
                return Err("unsupported Q8 expert dimensions".into());
            }
            dims.push((shape[0] as u32, shape[2] as u32));
        }
        let granite = Granite::build(model)?;
        if granite.vocab > i32::MAX as usize {
            return Err("unsupported vocabulary".into());
        }
        let mut bank = Vec::new();
        let mut bytes = 0usize;
        for w in &granite.model.weights {
            let elements = w.shape.iter().product::<usize>();
            let n = if w.shape.len() > 1 && !w.name.ends_with(".ffn_gate_inp.weight") {
                if !elements.is_multiple_of(32) {
                    return Err("partial Q8 block".into());
                }
                (elements / 32).checked_mul(34)
            } else {
                elements.checked_mul(4)
            }
            .ok_or("weight size overflow")?;
            bytes = bytes.checked_add(n).ok_or("model size overflow")?;
            let mut data = Vec::new();
            reader.by_ref().take(n as u64).read_to_end(&mut data)?;
            if data.len() != n {
                return Err(format!("truncated {}", w.name).into());
            }
            bank.push(data);
        }
        Ok(Self {
            granite,
            bank,
            bytes,
            dims,
        })
    }

    /// Upload all weights once. The byte budget also covers KV and scratch.
    pub fn cuda_session(
        &self,
        device: &Device,
        budget: usize,
    ) -> Result<Q8Session<'_>, TensorError> {
        self.session(device, budget, None, None)
    }

    /// Quantize matrix inputs to Q8_1 for integer Tensor Core and DP4A products.
    /// Prefill with at least 2048 rows uses atomic Down sums. For a fixed
    /// addition order use [Self::cuda_session_q81_ordered_down].
    pub fn cuda_session_q81(
        &self,
        device: &Device,
        budget: usize,
    ) -> Result<Q8Session<'_>, TensorError> {
        self.session(device, budget, Some(Down::Auto), None)
    }

    /// Always reduce experts in selection order, independent of batch size.
    pub fn cuda_session_q81_ordered_down(
        &self,
        device: &Device,
        budget: usize,
    ) -> Result<Q8Session<'_>, TensorError> {
        self.session(device, budget, Some(Down::Ordered), None)
    }

    /// Q8_1 with atomic weighted prefill sums. Saves Down scratch, but
    /// floating-point addition order and token predictions may vary.
    pub fn cuda_session_q81_fused_down(
        &self,
        device: &Device,
        budget: usize,
    ) -> Result<Q8Session<'_>, TensorError> {
        self.session(device, budget, Some(Down::Fused), None)
    }

    fn session(
        &self,
        device: &Device,
        budget: usize,
        down: Option<Down>,
        parallel: Option<parallel::Parallel>,
    ) -> Result<Q8Session<'_>, TensorError> {
        let q81 = down.is_some();
        let bytes = parallel.as_ref().map_or(self.bytes, |p| p.primary_bytes);
        if budget < bytes {
            return Err(exhausted());
        }
        let kernels = Kernels::new(&self.granite, device)?;
        let mut decoder = Decoder::new(&self.granite, device, &kernels).ok_or_else(|| {
            TensorError::new(ErrorCode::Internal, "CUDA graph stream unavailable")
        })?;
        let stream = &decoder.stream;
        let module = stream
            .context()
            .load_module(cudarc::nvrtc::Ptx::from_src(super::super::PTX))
            .map_err(error)?;
        let kernel = |name: &str| module.load_function(name).map_err(error);
        let product =
            |suffix: &str| kernel(&format!("{}_{suffix}", if q81 { "q81" } else { "q8" }));
        decoder.kernels.embed = kernel("q8_embed")?;
        decoder.kernels.gate_up = product("gate_up")?;
        decoder.kernels.selected = product("selected")?;
        let ops = Q8Ops {
            #[cfg(feature = "hybrid-trace")]
            trace: None,
            parallel: parallel.map(std::cell::RefCell::new),
            paged: false,
            quantize: if let Some(down) = down {
                let pipelined_glu = if stream.context().compute_capability().map_err(error)?.0 >= 8
                {
                    let experts = stream
                        .context()
                        .load_module(cudarc::nvrtc::Ptx::from_src(EXPERT_SM80))
                        .map_err(error)?;
                    Some(experts.load_function("q81_expert_glu").map_err(error)?)
                } else {
                    None
                };
                Some(ActivationKernels {
                    down,
                    pack: kernel("quantize_q81")?,
                    rms: kernel("rms_q81")?,
                    dense: device.q81_gemm().clone(),
                    grouped: device.grouped_q81().clone(),
                    glu: kernel("q81_expert_glu")?,
                    pipelined_glu,
                    qkv: kernel("q81_qkv")?,
                })
            } else {
                None
            },
            vector: product("vector")?,
            matrix: kernel("q8_matrix")?,
            router: kernel("router_product")?,
            router_partial: kernel("router_partial")?,
            router_select: kernel("router_select")?,
            dims: self.dims.clone(),
        };
        let mut bank = HashMap::new();
        for (w, data) in self.granite.model.weights.iter().zip(&self.bank) {
            if ops.parallel.is_some() && parallel::expert(&w.name) {
                continue;
            }
            bank.insert(
                w.name.as_str(),
                stream.clone_htod(data.as_slice()).map_err(error)?,
            );
        }
        stream.synchronize().map_err(error)?;
        Ok(Q8Session {
            pages: None,
            peak: bytes,
            decode_work: 0,
            decoder,
            ops,
            bank,
            cache: Cache::default(),
            budget,
            bytes,
        })
    }
}

impl Q8Session<'_> {
    /// Clear sequence state while retaining the uploaded model.
    pub fn reset(&mut self) {
        self.decoder.invalidate();
        self.decoder.kernels.kv.reset();
        if let Some(p) = &mut self.pages {
            p.release();
        }
        self.peak = self.bytes;
        self.cache = Cache::default();
    }
    /// Resident model bytes, excluding KV and scratch.
    pub fn cached_bytes(&self) -> usize {
        self.bytes
    }
    /// Cumulative captures and launches.
    pub fn graph_counts(&self) -> (usize, usize) {
        self.decoder.counts
    }

    fn sizes(&self, t: usize, outputs: usize) -> Result<Vec<usize>, TensorError> {
        let d = &self.decoder;
        let m = &d.model.model;
        let e = m.size("embedding");
        let kv = &d.kernels.kv;
        let stride = kv.width * kv.kv_heads;
        let used = m.size("experts_used");
        let h = self.ops.dims.iter().map(|v| v.1 as usize).max().unwrap();
        if t.div_ceil(32) > 65535
            || (t * used).div_ceil(1024) > 65535
            || t * used * h.max(e) > i32::MAX as usize
            || outputs * d.model.vocab > i32::MAX as usize
        {
            return Err(exhausted());
        }
        let id_words = if t > 1 && self.ops.quantize.is_some() {
            GroupLayout::new(
                (t * used) as u32,
                self.ops.dims.iter().map(|d| d.0).max().unwrap(),
            )
            .ok_or_else(exhausted)?
            .words()
        } else {
            t * used
        };
        // Fused prefill writes packed GLU directly. The last layer still
        // needs one full F32 token's worth of selected expert outputs.
        let hidden = if self.ops.parallel.is_some() {
            // Collect per-rank Down outputs before restoring selection order.
            t * used * e
        } else if self.ops.quantize.is_some() {
            (t * used * h / 32 * 9).max(used * h)
        } else {
            t * used * h
        };
        let mut sizes = vec![
            t * e,
            t * e,
            t * e,
            t * stride,
            t * stride,
            t * e,
            t * e,
            t * e,
            t * 32,
            id_words,
            t * used,
            hidden,
            // Fused Down needs one accumulator per token. The last
            // single-token layer still needs separate expert rows.
            if self.ops.quantize.as_ref().is_some_and(|q| q.down.fuse(t)) {
                t.max(used) * e
            } else {
                t * used * e
            },
            outputs * d.model.vocab,
            t * kv.width + outputs,
        ];
        if t > 1 && self.ops.quantize.is_none() {
            // Only the FP16 path materializes separate up and GLU buffers.
            sizes.extend([t * used * h; 2]);
        }
        if self.ops.quantize.is_some() {
            // One shared scratch bank, nine 32-bit words per block of 32 inputs.
            sizes.push((t * e).max(used * h) / 32 * 9);
        }
        Ok(sizes)
    }

    /// Append a prompt or decode token and return the last row's prediction.
    pub fn step(&mut self, tokens: &[u32]) -> Result<u32, TensorError> {
        let t = tokens.len();
        if t == 0
            || tokens
                .iter()
                .any(|&id| id as usize >= self.decoder.model.vocab)
        {
            return Err(TensorError::new(
                ErrorCode::IndexOutOfRange,
                "expected valid token IDs",
            ));
        }
        let d = &mut self.decoder;
        if t == 1 && d.ready(self.budget, self.cache.tokens) {
            if let Some(p) = &mut self.pages {
                p.ensure(
                    self.cache.tokens + 1,
                    self.budget - self.bytes - self.decode_work,
                    &mut d.kernels.kv.state.borrow_mut(),
                )?;
                self.peak = self
                    .peak
                    .max(self.bytes + self.decode_work + p.bytes() + d.kernels.kv.bytes());
            }
            return d.launch(tokens[0], &mut self.cache);
        }
        d.invalidate();
        let sizes = self.sizes(t, 1)?;
        let d = &mut self.decoder;
        let kv = &d.kernels.kv;
        let stride = kv.width * kv.kv_heads;
        let m = &d.model.model;
        if self.cache.tokens + t > i32::MAX as usize {
            return Err(exhausted());
        }
        let work = (sizes.iter().sum::<usize>() + t + 2) * 4;
        let available = self.budget - self.bytes;
        if available.saturating_sub(work) / (8 * m.size("layers") * stride) < self.cache.tokens + t
        {
            return Err(exhausted());
        }
        if let Some(p) = &mut self.pages {
            p.ensure(
                self.cache.tokens + t,
                available - work,
                &mut kv.state.borrow_mut(),
            )?;
            self.peak = self.peak.max(self.bytes + work + kv.bytes() + p.bytes());
        } else {
            let old = kv.bytes();
            kv.reserve(&mut self.cache, t, available, 0, work, || {})?;
            let new = kv.bytes();
            let overlap = if old != new && old <= available - new {
                old
            } else {
                0
            };
            self.peak = self.peak.max(self.bytes + new + work.max(overlap));
        }
        self.decode_work = work;
        let bank = self.bank.iter().map(|(&name, v)| (name, v)).collect();
        if t == 1 {
            if !d.capture_bank(&bank, self.budget, &sizes, Some(&self.ops))? {
                return Err(TensorError::new(
                    ErrorCode::Internal,
                    "Q8 decode capture failed",
                ));
            }
            return d.launch(tokens[0], &mut self.cache);
        }
        let stream = &d.stream;
        let mut ids = tokens.to_vec();
        ids.push(self.cache.tokens as u32);
        let input = stream.clone_htod(&ids).map_err(error)?;
        let mut output = stream.alloc_zeros(1).map_err(error)?;
        let mut scratch = sizes
            .into_iter()
            .map(|n| stream.alloc_zeros(n))
            .collect::<Result<Vec<_>, _>>()
            .map_err(error)?;
        let mut state = kv.state.borrow_mut();
        let mut result = [0f32];
        let run = d
            .record(
                &bank,
                &mut [Segment {
                    data: state.data.as_mut().expect("reserved KV"),
                    rows: t as u32,
                    position: None,
                }],
                &input,
                &mut output,
                &mut scratch,
                Some(&self.ops),
            )
            .and_then(|_| stream.memcpy_dtoh(&output, &mut result[..]));
        let finish = stream.synchronize();
        run.and(finish).map_err(error)?;
        self.cache.tokens += t;
        Ok(result[0].to_bits())
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU"]
fn grouped_q8_matches_each_dot_across_route_chunks() {
    let device = Device::new().unwrap();
    let stream = device.graph_stream();
    let module = stream
        .context()
        .load_module(cudarc::nvrtc::Ptx::from_src(super::super::PTX))
        .unwrap();

    let mut products = vec![(false, module.clone()), (true, module.clone())];
    if stream.context().compute_capability().unwrap().0 >= 8 {
        products.push((
            true,
            stream
                .context()
                .load_module(cudarc::nvrtc::Ptx::from_src(EXPERT_SM80))
                .unwrap(),
        ));
    }

    for (pairs, k, n) in [
        (1026usize, 128usize, 128usize),
        (70, 64, 64),
        (130, 192, 192),
        (386, 320, 64),
        (70, 512, 192),
        (70, 1024, 128),
        (8194, 64, 64),
        // Three chunks, a partial final chunk and a full Down pipeline.
        (16386, 192, 64),
    ] {
        let experts = 3usize;
        let layout = GroupLayout::new(pairs as u32, experts as u32).unwrap();
        let ids: Vec<_> = (0..pairs).map(|i| (i % 2 + i / 10) % experts).collect();
        let mut words: Vec<_> = ids.iter().map(|&i| i as u32).collect();
        // Poison tail slots to catch stale descriptors after a partial chunk.
        words.resize(layout.words(), u32::MAX);
        let mut routes = stream.clone_htod(&words).unwrap();
        let prepare = device.grouped_q81().routes();
        let len = pairs as u32;
        let mut prepare_call = stream.launch_builder(prepare);
        prepare_call.arg(&mut routes).arg(&len);
        // SAFETY: one block per expert per 8192-route chunk, including
        // descriptor storage for inactive experts and a partial last chunk.
        unsafe { prepare_call.launch(layout.prepare()) }.unwrap();
        let size = experts * n * k;
        let mut packed: Vec<_> = (0..size).map(|i| (i * 37 + i / 13) as u8).collect();
        for i in 0..size / 32 {
            packed.extend(if i % 3 == 0 { 0xbc00u16 } else { 0x3800u16 }.to_le_bytes());
        }
        let bank = stream.clone_htod(&packed).unwrap();
        for &(integer, ref experts_module) in &products {
            let product = if integer {
                device.grouped_q81().product(len).clone()
            } else {
                experts_module.load_function("q8_matrix").unwrap()
            };
            for divisor in [1usize, 2] {
                let data: Vec<_> = (0..pairs / divisor * k)
                    .map(|i| {
                        if integer && i % 32 == 0 {
                            127.
                        } else {
                            (i % 7) as f32 - 3.
                        }
                    })
                    .collect();
                let input = stream.clone_htod(&data).unwrap();
                let x = if integer {
                    let pack = module.load_function("quantize_q81").unwrap();
                    let mut x = stream.alloc_zeros::<f32>(data.len() / 32 * 9).unwrap();
                    let len = data.len() as u32;
                    let width = k as u32;
                    let mut call = stream.launch_builder(&pack);
                    call.arg(&input).arg(&mut x).arg(&len).arg(&width);
                    // SAFETY: full blocks with 36 bytes per 32 values. Each maximum
                    // is 127 so scale one preserves every integer input exactly.
                    unsafe {
                        call.launch(LaunchConfig {
                            grid_dim: (len.div_ceil(256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .unwrap();
                    x
                } else {
                    input
                };
                let mut out = stream.alloc_zeros::<f32>(pairs * n).unwrap();
                let args = [pairs, divisor, k, n].map(|v| v as u32);
                let mut call = stream.launch_builder(&product);
                call.arg(&x)
                    .arg(&bank)
                    .arg(&routes)
                    .arg(&mut out)
                    .arg(&args[0])
                    .arg(&args[1])
                    .arg(&args[2])
                    .arg(&args[3]);
                // SAFETY: complete 64-column tiles, three experts, padded final chunk.
                // Both divisors divide pairs and all IDs are within the packed bank.
                unsafe {
                    call.launch(if integer {
                        layout.tiles(n as u32)
                    } else {
                        LaunchConfig {
                            grid_dim: (
                                n as u32 / 64 * 4,
                                experts as u32,
                                pairs.div_ceil(1024) as u32,
                            ),
                            block_dim: (32, 4, 1),
                            shared_mem_bytes: 0,
                        }
                    })
                }
                .unwrap();
                if integer {
                    // Exercise weighted accumulation across group and chunk
                    // boundaries. Two terms and binary scales give an exact oracle.
                    let shares: Vec<_> = (0..pairs)
                        .map(|i| if i % 2 == 0 { 0.5f32 } else { -0.25 })
                        .collect();
                    let weights = stream.clone_htod(&shares).unwrap();
                    let mut reduced = stream.alloc_zeros::<f32>(pairs / 2 * n).unwrap();
                    let mut launch = stream.launch_builder(device.grouped_q81().weighted_sum(len));
                    launch.arg(&x).arg(&bank).arg(&routes).arg(&mut reduced);
                    for arg in &args {
                        launch.arg(arg);
                    }
                    launch.arg(&2u32).arg(&weights);
                    // SAFETY: all pair counts are even and output is zeroed
                    // for exactly half as many rows as the plain product.
                    unsafe { launch.launch(layout.tiles(n as u32)) }.unwrap();
                    let plain = stream.clone_dtoh(&out).unwrap();
                    for (i, value) in stream.clone_dtoh(&reduced).unwrap().into_iter().enumerate() {
                        let j = i / n * 2 * n + i % n;
                        assert_eq!(value, plain[j] * 0.5 - plain[j + n] * 0.25);
                    }

                    // Different banks catch swapped outputs and indexing errors.
                    let mut negative = packed.clone();
                    for sign in negative[size..].iter_mut().skip(1).step_by(2) {
                        *sign ^= 0x80;
                    }
                    let up = stream.clone_htod(&negative).unwrap();
                    let fused = experts_module.load_function("q81_expert_glu").unwrap();
                    let mut actual = stream.alloc_zeros::<u8>(pairs * n / 32 * 36).unwrap();
                    let mut call = stream.launch_builder(&fused);
                    call.arg(&x)
                        .arg(&bank)
                        .arg(&up)
                        .arg(&routes)
                        .arg(&mut actual);
                    for arg in &args {
                        call.arg(arg);
                    }
                    // SAFETY: every tile packs 64 columns of complete Q8_1 blocks.
                    unsafe { call.launch(layout.tiles(2 * n as u32)) }.unwrap();
                    let opposite: Vec<_> = stream
                        .clone_dtoh(&out)
                        .unwrap()
                        .iter()
                        .map(|v| -v)
                        .collect();
                    let other = stream.clone_htod(&opposite).unwrap();
                    let mut expected = stream.alloc_zeros::<u8>(actual.len()).unwrap();
                    let reference = module.load_function("swiglu_q81").unwrap();
                    let count = (pairs * n) as u32;
                    // SAFETY: out and its negation are complete reference projections.
                    unsafe {
                        stream
                            .launch_builder(&reference)
                            .arg(&out)
                            .arg(&other)
                            .arg(&mut expected)
                            .arg(&count)
                            .arg(&args[3])
                            .launch(LaunchConfig {
                                grid_dim: (count.div_ceil(256), 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                    }
                    .unwrap();
                    let got = stream.clone_dtoh(&actual).unwrap();
                    let want = stream.clone_dtoh(&expected).unwrap();
                    assert_eq!(
                        got.iter().zip(want).position(|(a, b)| *a != b),
                        None,
                        "first differing packed byte at K={k}, N={n}, pairs={pairs}"
                    );
                }
                for (i, y) in stream.clone_dtoh(&out).unwrap().into_iter().enumerate() {
                    let row = i / n;
                    let start = (ids[row] * n + i % n) * k;
                    let expected: f32 = (0..k)
                        .map(|j| {
                            let scale = if ((start + j) / 32).is_multiple_of(3) {
                                -1.
                            } else {
                                0.5
                            };
                            data[row / divisor * k + j] * packed[start + j] as i8 as f32 * scale
                        })
                        .sum();
                    assert_eq!(y, expected, "pair {row}, column {}", i % n);
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU"]
fn dense_q8_fractional_inputs_match_f32_within_half_rounding_error() {
    let device = Device::new().unwrap();
    let stream = device.graph_stream();
    let module = stream
        .context()
        .load_module(cudarc::nvrtc::Ptx::from_src(super::super::PTX))
        .unwrap();
    let product = module.load_function("q8_matrix").unwrap();
    const M: usize = 37;
    const K: usize = 128;
    const N: usize = 64;
    let data: Vec<_> = (0..M * K)
        .map(|i| ((i * 71 % 197) as f32 - 98.) / 37.)
        .collect();
    let mut packed: Vec<_> = (0..K * N).map(|i| (i * 17 + i / 19) as u8).collect();
    for i in 0..K * N / 32 {
        packed.extend(if i % 3 == 0 { 0x3800u16 } else { 0xb400u16 }.to_le_bytes());
    }
    let x = stream.clone_htod(&data).unwrap();
    let bank = stream.clone_htod(&packed).unwrap();
    let mut out = stream.alloc_zeros::<f32>(M * N).unwrap();
    let mut call = stream.launch_builder(&product);
    call.arg(&x)
        .arg(&bank)
        .arg(&0u64)
        .arg(&mut out)
        .arg(&(M as u32))
        .arg(&1u32)
        .arg(&(K as u32))
        .arg(&(N as u32));
    // SAFETY: null route pointer selects dense 32x32 tiles over M rows,
    // K is block aligned and N is a multiple of 64.
    unsafe {
        call.launch(LaunchConfig {
            grid_dim: (2, 1, 2),
            block_dim: (32, 4, 1),
            shared_mem_bytes: 0,
        })
    }
    .unwrap();
    let mut squared = 0.;
    let mut norm = 0.;
    for (i, y) in stream.clone_dtoh(&out).unwrap().into_iter().enumerate() {
        let mut reference = 0.;
        let mut magnitude = 0.;
        for j in 0..K {
            let p = i % N * K + j;
            let scale = if (p / 32).is_multiple_of(3) {
                0.5
            } else {
                -0.25
            };
            let v = data[i / N * K + j] as f64 * packed[p] as i8 as f64 * scale;
            reference += v;
            magnitude += v.abs();
        }
        let delta = y as f64 - reference;
        assert!(delta.abs() <= 0.00051 * magnitude, "output {i}");
        squared += delta * delta;
        norm += reference * reference;
    }
    assert!((squared / norm).sqrt() < 0.0005);
}

#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU"]
fn q81_codes_scales_sums_and_integer_products() {
    let device = Device::new().unwrap();
    let stream = device.graph_stream();
    let module = stream
        .context()
        .load_module(cudarc::nvrtc::Ptx::from_src(super::super::PTX))
        .unwrap();
    let pack = module.load_function("quantize_q81").unwrap();
    let vector = module.load_function("q81_vector").unwrap();
    let dense = device.q81_gemm();
    for (m, k, n) in [
        (35usize, 64usize, 64usize),
        (35, 256, 64),
        (128, 1024, 128),
        (129, 128, 192),
        (512, 1024, 64),
        (513, 256, 256),
        (577, 128, 192),
        (641, 1024, 128),
    ] {
        let mut data = vec![0f32; m * k];
        let mut codes = vec![0i8; m * k];
        for (i, x) in data.iter_mut().enumerate() {
            if i / k != 1 {
                *x = match i % 32 {
                    0 => 63.5,
                    1 => -0.25,
                    2 => 0.25,
                    _ => ((i * 17 + i / k) % 21) as f32 - 10.,
                };
                codes[i] = (2. * *x).round() as i8;
            }
        }
        let input = stream.clone_htod(&data).unwrap();
        let stride = k / 32 * 36;
        let mut packed = stream.alloc_zeros::<u8>(m * stride).unwrap();
        let count = (m * k) as u32;
        let width = k as u32;
        let mut call = stream.launch_builder(&pack);
        call.arg(&input).arg(&mut packed).arg(&count).arg(&width);
        // SAFETY: full warps cover 32 elements each with 36 bytes of output.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (count.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .unwrap();
        let bytes = stream.clone_dtoh(&packed).unwrap();
        for (r, row) in bytes.chunks_exact(stride).enumerate() {
            for i in 0..k {
                assert_eq!(row[i] as i8, codes[r * k + i]);
            }
            for (j, ds) in row[k..].as_chunks::<4>().0.iter().enumerate() {
                assert_eq!(
                    u16::from_le_bytes([ds[0], ds[1]]),
                    if r == 1 { 0 } else { 0x3800 }
                );
                let start = r * k + j * 32;
                let sum = codes[start..start + 32]
                    .iter()
                    .map(|&v| v as i32)
                    .sum::<i32>();
                // Each nonzero block sums to a positive, exactly representable half.
                let bits = (sum as f32 * 0.5).to_bits();
                let expected = if sum == 0 {
                    0
                } else {
                    ((bits >> 13) - ((127 - 15) << 10)) as u16
                };
                assert_eq!(u16::from_le_bytes([ds[2], ds[3]]), expected);
            }
        }
        let mut bank: Vec<_> = (0..k * n).map(|i| (i * 23 + i / 11) as u8).collect();
        for i in 0..k * n / 32 {
            bank.extend(if i % 3 == 0 { 0x3800u16 } else { 0xbc00u16 }.to_le_bytes());
        }
        let weights = stream.clone_htod(&bank).unwrap();
        let mut out = stream.alloc_zeros::<f32>(m * n).unwrap();
        let (rows, cols) = (m as u32, n as u32);
        let (kernel, cfg) = dense.select(rows, width, cols).unwrap();
        let mut call = stream.launch_builder(kernel);
        call.arg(&packed)
            .arg(&weights)
            .arg(&mut out)
            .arg(&rows)
            .arg(&width)
            .arg(&cols);
        // SAFETY: full activation and weight blocks, and M × N output.
        unsafe { call.launch(cfg) }.unwrap();
        let result = stream.clone_dtoh(&out).unwrap();
        for (i, &v) in result.iter().enumerate() {
            let expected: f32 = (0..k)
                .map(|j| {
                    let sw = if ((i % n * k + j) / 32).is_multiple_of(3) {
                        0.5
                    } else {
                        -1.
                    };
                    codes[i / n * k + j] as f32 * 0.5 * bank[i % n * k + j] as i8 as f32 * sw
                })
                .sum();
            assert_eq!(v, expected);
        }
        let mut out = stream.alloc_zeros::<f32>(n).unwrap();
        let mut call = stream.launch_builder(&vector);
        call.arg(&packed)
            .arg(&weights)
            .arg(&mut out)
            .arg(&width)
            .arg(&cols);
        // SAFETY: one warp per column computes the first row only.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (cols / 4, 1, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            })
        }
        .unwrap();
        assert_eq!(&stream.clone_dtoh(&out).unwrap()[..n], &result[..n]);
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU"]
fn swiglu_q81_matches_separate_kernels_byte_for_byte() {
    let device = Device::new().unwrap();
    let stream = device.graph_stream();
    let module = stream
        .context()
        .load_module(cudarc::nvrtc::Ptx::from_src(super::super::PTX))
        .unwrap();
    let silu = module.load_function("silu_mul").unwrap();
    let pack = module.load_function("quantize_q81").unwrap();
    let fused = module.load_function("swiglu_q81").unwrap();
    for (rows, width) in [(1u32, 32u32), (7, 96), (35, 512), (128, 1024)] {
        let count = rows * width;
        let gate: Vec<_> = (0..count).map(|i| (i % 53) as f32 / 3. - 8.).collect();
        let up: Vec<_> = (0..count)
            .map(|i| {
                if i / 32 == 1 {
                    0.
                } else {
                    (i % 37) as f32 - 19.
                }
            })
            .collect();
        let a = stream.clone_htod(&gate).unwrap();
        let b = stream.clone_htod(&up).unwrap();
        let mut tmp = stream.alloc_zeros::<f32>(count as usize).unwrap();
        let mut expected = stream.alloc_zeros::<u8>(count as usize / 32 * 36).unwrap();
        let mut actual = stream.alloc_zeros::<u8>(expected.len()).unwrap();
        let cfg = LaunchConfig {
            grid_dim: (count.div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: contiguous full warps, with 36 bytes per block and
        // disjoint source and destination allocations on a single stream.
        unsafe {
            stream
                .launch_builder(&silu)
                .arg(&a)
                .arg(&b)
                .arg(&mut tmp)
                .arg(&count)
                .launch(cfg)
                .unwrap();
            stream
                .launch_builder(&pack)
                .arg(&tmp)
                .arg(&mut expected)
                .arg(&count)
                .arg(&width)
                .launch(cfg)
                .unwrap();
            stream
                .launch_builder(&fused)
                .arg(&a)
                .arg(&b)
                .arg(&mut actual)
                .arg(&count)
                .arg(&width)
                .launch(cfg)
                .unwrap();
        }
        let expected = stream.clone_dtoh(&expected).unwrap();
        let actual = stream.clone_dtoh(&actual).unwrap();
        assert!(actual == expected, "shape {rows} x {width}");
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires a CUDA GPU"]
fn split_router_matches_original_ids_and_weights() {
    let device = Device::new().unwrap();
    let stream = device.graph_stream();
    let module = stream
        .context()
        .load_module(cudarc::nvrtc::Ptx::from_src(super::super::PTX))
        .unwrap();
    let load = |name| module.load_function(name).unwrap();
    let product = load("router_product");
    let topk = load("route_topk");
    let weights = load("route_weights");
    let partial = load("router_partial");
    let select = load("router_select");
    let cfg = |blocks, warps| LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (32, warps, 1),
        shared_mem_bytes: 0,
    };
    for (k, n, used) in [
        (1024u32, 1u32, 1u32),
        (1088, 7, 3),
        (1536, 13, 5),
        (2048, 13, 5),
        (1024, 32, 8),
        (1024, 32, 32),
    ] {
        let x: Vec<_> = (0..k).map(|i| (i as f32 * 0.31).sin()).collect();
        let x = stream.clone_htod(&x).unwrap();
        for case in 0..3 {
            let w: Vec<_> = (0..k * n)
                .map(|i| match case {
                    0 => (i as f32 * 0.07).cos() * 0.13,
                    1 => 0.0, // all experts tie
                    _ if i % n == 0 => f32::NAN,
                    _ => 1.0,
                })
                .collect();
            let w = stream.clone_htod(&w).unwrap();
            let run = |split| {
                let mut scratch = stream.alloc_zeros::<f32>(1024).unwrap();
                let mut ids = stream.alloc_zeros::<u32>(used as usize).unwrap();
                let mut shares = stream.alloc_zeros::<f32>(used as usize).unwrap();
                // SAFETY: k is tiled, used <= n <= 32. The split stage
                // writes a 32 by 32 matrix and select uses n warps.
                unsafe {
                    if split {
                        stream
                            .launch_builder(&partial)
                            .arg(&x)
                            .arg(&w)
                            .arg(&mut scratch)
                            .arg(&k)
                            .arg(&n)
                            .launch(cfg(32, 8))
                            .unwrap();
                        stream
                            .launch_builder(&select)
                            .arg(&scratch)
                            .arg(&mut ids)
                            .arg(&mut shares)
                            .arg(&n)
                            .arg(&used)
                            .launch(cfg(1, n))
                            .unwrap();
                    } else {
                        stream
                            .launch_builder(&product)
                            .arg(&x)
                            .arg(&w)
                            .arg(&mut scratch)
                            .arg(&k)
                            .arg(&n)
                            .launch(cfg(1, 8))
                            .unwrap();
                        stream
                            .launch_builder(&topk)
                            .arg(&scratch)
                            .arg(&mut ids)
                            .arg(&n)
                            .arg(&used)
                            .launch(cfg(1, 1))
                            .unwrap();
                        stream
                            .launch_builder(&weights)
                            .arg(&scratch)
                            .arg(&ids)
                            .arg(&mut shares)
                            .arg(&n)
                            .arg(&used)
                            .launch(cfg(1, 1))
                            .unwrap();
                    }
                }
                (
                    stream.clone_dtoh(&ids).unwrap(),
                    stream.clone_dtoh(&shares).unwrap(),
                )
            };
            let (ids, shares) = run(false);
            let (actual, probs) = run(true);
            assert_eq!(actual, ids);
            for (a, b) in probs.into_iter().zip(shares) {
                assert!((a - b).abs() <= 2e-6 || (a.is_nan() && b.is_nan()));
            }
        }
    }
}
