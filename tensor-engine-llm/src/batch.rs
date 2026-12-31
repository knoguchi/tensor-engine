//! Iteration-level batching with one weight bank and private sequence pages.
use super::*;
use crate::granite::kv::Storage;

/// A greedy prediction, tagged with its submission ID.
#[derive(Debug, PartialEq, Eq)]
pub struct BatchToken {
    pub id: u64,
    pub token: u32,
    /// EOS or the requested generation limit has been reached.
    pub finished: bool,
}

struct Request {
    id: u64,
    prompt: Vec<u32>,
    position: usize,
    next: u32,
    remaining: usize,
    eos: Option<u32>,
    reserved: usize,
    storage: Storage,
    pages: pages::Pages,
}

impl Request {
    fn input(&self, chunk: usize) -> &[u32] {
        if self.position < self.prompt.len() {
            &self.prompt[self.position..self.prompt.len().min(self.position + chunk)]
        } else {
            std::slice::from_ref(&self.next)
        }
    }
}

/// A synchronous GPU batch. Submit or cancel between iterations.
pub struct ContinuousBatch<'a> {
    active: Vec<Request>,
    session: Q8Session<'a>,
    pool: KvPagePool,
    max_pages: usize,
    slots: usize,
    chunk: usize,
    next_id: u64,
}

fn invalid() -> TensorError {
    TensorError::new(
        ErrorCode::InvalidBuffer,
        "invalid batch dimensions, token or generation limit",
    )
}

enum Placement<'a> {
    Local,
    Cuda(&'a [(usize, usize)]),
    External(Box<dyn ExternalExperts>),
}

impl GraniteQ8 {
    /// Experimental two-way split. The external worker owns the upper half.
    pub fn external_expert_batch(
        &self,
        device: &Device,
        budget: usize,
        worker: Box<dyn ExternalExperts>,
        slots: usize,
        chunk: usize,
        max_pages: usize,
    ) -> Result<ContinuousBatch<'_>, TensorError> {
        self.build_batch(
            device,
            budget,
            slots,
            chunk,
            max_pages,
            Placement::External(worker),
        )
    }

    /// Create a batch with a shared Q8_1 ordered-down weight bank. The
    /// budget must cover the full pool, page tables and largest iteration.
    pub fn continuous_batch(
        &self,
        device: &Device,
        budget: usize,
        slots: usize,
        chunk: usize,
        max_pages: usize,
    ) -> Result<ContinuousBatch<'_>, TensorError> {
        self.build_batch(device, budget, slots, chunk, max_pages, Placement::Local)
    }

    /// Shard every layer's experts across the primary device and the
    /// additional (CUDA ordinal, byte budget) workers. Repeated ordinals
    /// create separate streams for single-device validation.
    pub fn expert_parallel_batch(
        &self,
        device: &Device,
        budget: usize,
        peers: &[(usize, usize)],
        slots: usize,
        chunk: usize,
        max_pages: usize,
    ) -> Result<ContinuousBatch<'_>, TensorError> {
        if peers.is_empty() {
            return Err(invalid());
        }
        self.build_batch(
            device,
            budget,
            slots,
            chunk,
            max_pages,
            Placement::Cuda(peers),
        )
    }

    fn build_batch(
        &self,
        device: &Device,
        budget: usize,
        slots: usize,
        chunk: usize,
        max_pages: usize,
        placement: Placement<'_>,
    ) -> Result<ContinuousBatch<'_>, TensorError> {
        let rows = slots.checked_mul(chunk).ok_or_else(invalid)?;
        if rows == 0 || rows > 65535 * 32 {
            return Err(invalid());
        }
        let pool = self.kv_page_pool(device, max_pages)?;
        let workers = match placement {
            Placement::Local => None,
            Placement::Cuda(peers) => Some(parallel::Parallel::new(
                self, device, budget, peers, rows, None,
            )?),
            Placement::External(worker) => Some(parallel::Parallel::new(
                self,
                device,
                budget,
                &[],
                rows,
                Some(worker),
            )?),
        };
        let mut session = self.session(device, budget, Some(Down::Ordered), workers)?;
        session.ops.paged = true;
        let sizes = session.sizes(rows, slots)?;
        let work = (sizes.iter().sum::<usize>() + rows + slots) * 4;
        let capacity = max_pages
            .checked_mul(pool.stats().page_bytes + 8)
            .ok_or_else(exhausted)?;
        if (budget - session.bytes).saturating_sub(capacity) < work {
            return Err(exhausted());
        }
        Ok(ContinuousBatch {
            active: Vec::new(),
            session,
            pool,
            slots,
            chunk,
            max_pages,
            next_id: 0,
        })
    }
}

impl ContinuousBatch<'_> {
    /// Consume this diagnostic batch and replay recorded jobs on CUDA.
    /// Returns route count, aggregate relative L2 and worst per-route relative L2.
    pub fn replay_external(
        mut self,
        model: &GraniteQ8,
        device: &Device,
    ) -> Result<(usize, f64, f64), TensorError> {
        if !std::ptr::eq(self.session.decoder.model, &model.granite) {
            return Err(invalid());
        }
        let parallel = self
            .session
            .ops
            .parallel
            .take()
            .ok_or_else(invalid)?
            .into_inner();
        drop(self);
        parallel.replay(model, device)
    }

    /// Cumulative dispatch and memory counters, primary first.
    pub fn expert_stats(&self) -> Vec<ExpertRankStats> {
        self.session
            .ops
            .parallel
            .as_ref()
            .map(|p| p.borrow().stats())
            .unwrap_or_default()
    }
    pub fn active(&self) -> usize {
        self.active.len()
    }
    pub fn page_stats(&self) -> KvPageStats {
        self.pool.stats()
    }

    /// Admit a prompt without waiting for earlier generations to finish.
    /// Reserve its maximum length logically to guarantee forward progress.
    /// On ResourceExhausted, retry after completion or cancellation.
    pub fn submit(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        eos: Option<u32>,
    ) -> Result<u64, TensorError> {
        let tokens = prompt
            .len()
            .checked_add(max_new_tokens)
            .ok_or_else(invalid)?;
        if prompt.is_empty()
            || max_new_tokens == 0
            || tokens - 1 > i32::MAX as usize
            || prompt
                .iter()
                .chain(eos.iter())
                .any(|&id| id as usize >= self.session.decoder.model.vocab)
        {
            return Err(invalid());
        }
        // The final prediction is emitted without feeding it back.
        let limit = tokens - 1;
        let reserved = limit.div_ceil(PAGE_TOKENS);
        let used: usize = self.active.iter().map(|r| r.reserved).sum();
        if self.active.len() == self.slots || reserved > self.max_pages - used {
            return Err(exhausted());
        }
        let id = self.next_id;
        self.next_id = id.checked_add(1).ok_or_else(exhausted)?;
        self.active.push(Request {
            id,
            prompt: prompt.to_vec(),
            position: 0,
            next: 0,
            remaining: max_new_tokens,
            eos,
            reserved,
            storage: Storage::default(),
            pages: self
                .pool
                .sequence(self.session.decoder.stream.clone(), limit),
        });
        Ok(id)
    }

    /// Immediately return a live request's pages to this batch.
    pub fn cancel(&mut self, id: u64) -> bool {
        let Some(i) = self.active.iter().position(|r| r.id == id) else {
            return false;
        };
        self.active.remove(i);
        true
    }

    /// Run one packed forward pass. A prompt contributes at most chunk
    /// rows and a decoding request contributes one. A partially consumed
    /// prompt produces no event until its last row is processed.
    pub fn step(&mut self) -> Result<Vec<BatchToken>, TensorError> {
        if self.active.is_empty() {
            return Ok(Vec::new());
        }
        let chunk = self.chunk;
        let ids: Vec<_> = self
            .active
            .iter()
            .flat_map(|r| r.input(chunk).iter().copied())
            .collect();
        let n = self.active.len();
        let sizes = self.session.sizes(ids.len(), n)?;
        let decoder = &self.session.decoder;
        let stream = &decoder.stream;
        let mut segments = Vec::with_capacity(n);
        for r in &mut self.active {
            let rows = r.input(chunk).len();
            // Pool and table capacities were charged at construction.
            r.pages
                .ensure(r.position + rows, self.session.budget, &mut r.storage)?;
            segments.push(Segment {
                rows: rows as u32,
                position: Some(r.position as u32),
                data: r.storage.data.as_mut().unwrap(),
            });
        }
        let input = stream.clone_htod(&ids).map_err(error)?;
        let mut output = stream.alloc_zeros(n).map_err(error)?;
        let mut scratch = sizes
            .into_iter()
            .map(|len| stream.alloc_zeros(len))
            .collect::<Result<Vec<_>, _>>()
            .map_err(error)?;
        let bank = self
            .session
            .bank
            .iter()
            .map(|(&name, v)| (name, v))
            .collect();
        let mut results = vec![0f32; n];
        let run = decoder
            .record(
                &bank,
                &mut segments,
                &input,
                &mut output,
                &mut scratch,
                Some(&self.session.ops),
            )
            .and_then(|_| stream.memcpy_dtoh(&output, &mut results));
        let finish = stream.synchronize();
        run.and(finish).map_err(error)?;
        // Commit positions only after every row completed successfully.
        let mut events = Vec::with_capacity(n);
        for (r, result) in self.active.iter_mut().zip(results) {
            r.position += r.input(chunk).len();
            if r.position >= r.prompt.len() {
                r.next = result.to_bits();
                r.remaining -= 1;
                if r.eos == Some(r.next) {
                    r.remaining = 0;
                }
                events.push(BatchToken {
                    id: r.id,
                    token: r.next,
                    finished: r.remaining == 0,
                });
            }
        }
        self.active.retain(|r| r.remaining != 0);
        Ok(events)
    }
}
