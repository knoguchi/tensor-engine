//! Fully resident CUDA path for the Granite Q8_0 export.
use super::*;
use crate::weights::Model;
use std::io::Read;
use tensor_engine_core::ErrorCode;

/// A packed host model. Floating-point routers and normalization weights
/// retain their original precision.
pub struct GraniteQ8 {
    granite: Granite,
    bank: Vec<Vec<u8>>,
    bytes: usize,
    dims: Vec<(u32, u32)>,
}

pub(super) struct Q8Ops {
    pub vector: CudaFunction,
    pub matrix: CudaFunction,
    pub router: CudaFunction,
    pub dims: Vec<(u32, u32)>,
}

/// A single CUDA sequence. The graph is destroyed before its weight bank.
pub struct Q8Session<'a> {
    decoder: Decoder<'a, Device>,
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
        if !e.is_multiple_of(64)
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
        if budget < self.bytes {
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
        decoder.kernels.embed = kernel("q8_embed")?;
        decoder.kernels.gate_up = kernel("q8_gate_up")?;
        decoder.kernels.selected = kernel("q8_selected")?;
        let ops = Q8Ops {
            vector: kernel("q8_vector")?,
            matrix: kernel("q8_matrix")?,
            router: kernel("router_product")?,
            dims: self.dims.clone(),
        };
        let mut bank = HashMap::new();
        for (w, data) in self.granite.model.weights.iter().zip(&self.bank) {
            bank.insert(
                w.name.as_str(),
                stream.clone_htod(data.as_slice()).map_err(error)?,
            );
        }
        stream.synchronize().map_err(error)?;
        Ok(Q8Session {
            decoder,
            ops,
            bank,
            cache: Cache::default(),
            budget,
            bytes: self.bytes,
        })
    }
}

impl Q8Session<'_> {
    /// Clear sequence state while retaining the uploaded model.
    pub fn reset(&mut self) {
        self.decoder.invalidate();
        self.decoder.kernels.kv.reset();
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

    /// Append a prompt or decode token and return the last row's prediction.
    pub fn step(&mut self, tokens: &[u32]) -> Result<u32, TensorError> {
        let d = &mut self.decoder;
        let t = tokens.len();
        if t == 0 || tokens.iter().any(|&id| id as usize >= d.model.vocab) {
            return Err(TensorError::new(
                ErrorCode::IndexOutOfRange,
                "expected valid token IDs",
            ));
        }
        if t == 1 && d.ready(self.budget, self.cache.tokens) {
            return d.launch(tokens[0], &mut self.cache);
        }
        d.invalidate();
        let m = &d.model.model;
        let e = m.size("embedding");
        let kv = &d.kernels.kv;
        let stride = kv.width * kv.kv_heads;
        let used = m.size("experts_used");
        let h = self.ops.dims.iter().map(|v| v.1 as usize).max().unwrap();
        if t.div_ceil(32) > 65535
            || (t * used).div_ceil(1024) > 65535
            || t * used * h.max(e) > i32::MAX as usize
            || self.cache.tokens + t > i32::MAX as usize
        {
            return Err(exhausted());
        }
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
            t * used,
            t * used,
            t * used * h,
            t * used * e,
            d.model.vocab,
            t * kv.width + 1,
        ];
        if t > 1 {
            sizes.extend([t * used * h; 2]);
        }
        let work = (sizes.iter().sum::<usize>() + t + 2) * 4;
        let available = self.budget - self.bytes;
        if available.saturating_sub(work) / (8 * m.size("layers") * stride) < self.cache.tokens + t
        {
            return Err(exhausted());
        }
        kv.reserve(&mut self.cache, t, available, 0, work, || {})?;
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
                state.data.as_mut().expect("reserved KV"),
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
