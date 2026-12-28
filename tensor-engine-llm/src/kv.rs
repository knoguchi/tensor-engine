//! The session and its synchronous CUDA replacements share one private cache.
use super::cuda::error;
use super::{Cache, Model};
use cudarc::driver::{CudaSlice, CudaStream};
use std::{cell::RefCell, rc::Rc, sync::Arc};
use tensor_engine_core::{ErrorCode, TensorError};

#[derive(Clone)]
pub(super) struct Kv {
    pub heads: usize,
    pub kv_heads: usize,
    pub width: usize,
    pub scale: f32,
    pub base: f64,
    layers: usize,
    stream: Arc<CudaStream>,
    pub state: Rc<RefCell<Storage>>,
}

#[derive(Default)]
pub(super) struct Storage {
    // [layer, key/value, capacity, kv_heads, width]
    pub data: Option<CudaSlice<f32>>,
    pub table: Option<CudaSlice<f32>>,
    pub capacity: usize,
    pub old: usize,
    pub written: usize,
}

impl Kv {
    pub fn new(model: &Model, stream: Arc<CudaStream>) -> Self {
        let heads = model.size("heads");
        Self {
            heads,
            kv_heads: model.size("kv_heads"),
            width: model.size("embedding") / heads,
            layers: model.size("layers"),
            base: model.parameter("rope_base"),
            scale: model.parameter("attention_scale") as f32,
            stream,
            state: Default::default(),
        }
    }

    pub fn table_bytes(&self, tokens: usize) -> usize {
        (1 + self.width * tokens) * 4
    }

    pub fn bytes(&self) -> usize {
        self.state.borrow().data.as_ref().map_or(0, |v| v.len() * 4)
    }

    pub fn reset(&self) {
        *self.state.borrow_mut() = Storage::default();
    }

    // The graph returns only the prediction on this path. Never commit a
    // token if a replacement was declined or a layer failed to append.
    pub fn verify(&self) -> Result<(), TensorError> {
        let state = self.state.borrow();
        if state.data.is_some() && state.written != self.layers {
            return Err(TensorError::new(
                ErrorCode::Internal,
                "incomplete device KV update",
            ));
        }
        Ok(())
    }

    fn spill(&self, cache: &mut Cache) -> Result<(), TensorError> {
        let mut state = self.state.borrow_mut();
        if let Some(data) = &state.data {
            let stride = self.kv_heads * self.width;
            let mut parts = Vec::with_capacity(self.layers * 2);
            for i in 0..self.layers * 2 {
                let start = i * state.capacity * stride;
                let mut host = vec![0.; cache.tokens * stride];
                if !host.is_empty() {
                    self.stream
                        .memcpy_dtoh(&data.slice(start..start + host.len()), &mut host)
                        .map_err(error)?;
                }
                parts.push(host);
            }
            self.stream.synchronize().map_err(error)?;
            cache.parts = parts;
            *state = Storage::default();
        }
        Ok(())
    }

    /// Reserve capacity before weight placement. Growth copies only the
    /// committed prefix. A failed step may overwrite the unused tail safely.
    pub fn prepare(
        &self,
        cache: &mut Cache,
        n: usize,
        budget: usize,
        weights: usize,
        clear: impl FnOnce(),
    ) -> Result<usize, TensorError> {
        let stride = self.kv_heads * self.width;
        // Q, K, V, both rotary tables and the output must fit together.
        let embedding = self.heads * self.width;
        let work = n
            .saturating_mul(2 * embedding + 2 * stride + self.width)
            .saturating_mul(4)
            .saturating_add(4);
        self.reserve(cache, n, budget, weights, work, clear)
    }

    pub fn reserve(
        &self,
        cache: &mut Cache,
        n: usize,
        budget: usize,
        weights: usize,
        work: usize,
        clear: impl FnOnce(),
    ) -> Result<usize, TensorError> {
        let embedding = self.heads * self.width;
        let total = cache
            .tokens
            .checked_add(n)
            .ok_or_else(|| TensorError::new(ErrorCode::ResourceExhausted, "KV length overflow"))?;
        let stride = self.kv_heads * self.width;
        let bytes_per_token = 2 * self.layers * stride * 4;
        let limit = budget.saturating_sub(work) / bytes_per_token;
        if total > limit
            || self.width > 256
            || total > u32::MAX as usize
            || n.saturating_mul(embedding) > i32::MAX as usize
        {
            self.spill(cache)?;
            return Ok(0);
        }
        let current = self.state.borrow().capacity;
        let capacity = if (total..=limit).contains(&current) {
            current
        } else {
            total.next_power_of_two().min(limit)
        };
        let reserved = capacity * bytes_per_token;
        if current != capacity {
            // Count both buffers during growth. Stage through host memory if
            // the previous allocation cannot coexist with the new one.
            if self.bytes() > budget - reserved {
                self.spill(cache)?;
            }
            if weights > budget - reserved - self.bytes() {
                clear();
            }
            let mut data = self
                .stream
                .alloc_zeros::<f32>(reserved / 4)
                .map_err(error)?;
            let mut state = self.state.borrow_mut();
            let len = cache.tokens * stride;
            if len > 0 {
                // Captured steps do not bind host input placeholders, so
                // cache.parts can be empty during device-to-device growth.
                for i in 0..2 * self.layers {
                    let start = i * capacity * stride;
                    let mut dst = data.slice_mut(start..start + len);
                    if let Some(old) = &state.data {
                        let from = i * state.capacity * stride;
                        self.stream
                            .memcpy_dtod(&old.slice(from..from + len), &mut dst)
                            .map_err(error)?;
                    } else {
                        let part =
                            cache
                                .parts
                                .get(i)
                                .filter(|v| v.len() == len)
                                .ok_or_else(|| {
                                    TensorError::new(ErrorCode::Internal, "missing host KV prefix")
                                })?;
                        self.stream.memcpy_htod(part, &mut dst).map_err(error)?;
                    }
                }
            }
            self.stream.synchronize().map_err(error)?;
            state.data = Some(data);
            state.capacity = capacity;
            cache.parts.clear();
        }
        let mut state = self.state.borrow_mut();
        state.old = cache.tokens;
        state.written = 0;
        Ok(reserved)
    }
}
