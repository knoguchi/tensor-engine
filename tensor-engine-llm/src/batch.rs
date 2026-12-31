//! Iteration-level batching with one weight bank and private sequence pages.
use super::*;
use crate::granite::kv::Storage;
use tensor_engine_runtime::{DeviceBudgets, DeviceLease};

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
    // Last field: release capacity only after dropping the table and pages.
    _kv: Option<DeviceLease>,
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
    budgets: Option<(DeviceBudgets, usize)>,
    workspace: Option<DeviceLease>,
}

fn invalid() -> TensorError {
    TensorError::new(
        ErrorCode::InvalidBuffer,
        "invalid batch dimensions, token or generation limit",
    )
}

enum Placement<'a> {
    Local,
    Cuda(&'a [(usize, usize)], Option<&'a DeviceBudgets>),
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
            Placement::Cuda(peers, None),
        )
    }

    /// Share physical CUDA ordinal limits with other batches. Repeated
    /// ordinals share one limit. Request KV is charged on admission.
    pub fn budgeted_expert_batch(
        &self,
        device: &Device,
        budgets: &DeviceBudgets,
        peers: &[usize],
        slots: usize,
        chunk: usize,
        max_pages: usize,
    ) -> Result<ContinuousBatch<'_>, TensorError> {
        if peers.is_empty() {
            return Err(invalid());
        }
        let limit = budgets
            .usage(device.graph_stream().context().ordinal())?
            .limit;
        let peers = peers
            .iter()
            .map(|&id| Ok((id, budgets.usage(id)?.limit)))
            .collect::<Result<Vec<_>, TensorError>>()?;
        self.build_batch(
            device,
            limit,
            slots,
            chunk,
            max_pages,
            Placement::Cuda(&peers, Some(budgets)),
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
        let budgets = match &placement {
            Placement::Cuda(_, Some(pool)) => {
                Some(((*pool).clone(), device.graph_stream().context().ordinal()))
            }
            _ => None,
        };
        let workers = match placement {
            Placement::Local => None,
            Placement::Cuda(peers, limits) => Some(parallel::Parallel::new(
                self, device, budget, peers, rows, None, limits,
            )?),
            Placement::External(worker) => Some(parallel::Parallel::new(
                self,
                device,
                budget,
                &[],
                rows,
                Some(worker),
                None,
            )?),
        };
        let mut session = self.session(device, budget, Some(Down::Ordered), workers)?;
        session.ops.paged = true;
        let sizes = session.sizes(rows, slots)?;
        let work = (sizes.iter().sum::<usize>() + rows + slots) * 4;
        let capacity = max_pages
            .checked_mul(pool.stats().page_bytes + 8)
            .ok_or_else(exhausted)?;
        // Keep admission independent of other batches' future steps. Reserve
        // the largest iteration for the batch lifetime, KV per live request.
        let workspace = budgets
            .as_ref()
            .map(|(pool, id)| pool.reserve(&[(*id, work)]))
            .transpose()?;
        if budgets.is_none() && (budget - session.bytes).saturating_sub(capacity) < work {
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
            budgets,
            workspace,
        })
    }
}

impl ContinuousBatch<'_> {
    /// Diagnostic only. Supply job and flat Down element ranges to replay a trusted #149 trace.
    #[cfg(feature = "hybrid-trace")]
    pub fn trace_hybrid(
        &mut self,
        source: std::path::PathBuf,
        output: Option<std::path::PathBuf>,
        replace: Option<(std::ops::Range<usize>, std::ops::Range<usize>)>,
    ) {
        self.session.ops.trace = Some(super::super::hybrid_trace::Trace::new(
            source, output, replace,
        ));
    }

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
        let kv = self
            .budgets
            .as_ref()
            .map(|(pool, id)| {
                let bytes = reserved
                    .checked_mul(self.pool.stats().page_bytes + 8)
                    .ok_or_else(exhausted)?;
                pool.reserve(&[(*id, bytes)])
            })
            .transpose()?;
        let id = self.next_id;
        self.next_id = id.checked_add(1).ok_or_else(exhausted)?;
        let mut pages = self
            .pool
            .sequence(self.session.decoder.stream.clone(), limit);
        // A shared device budget may immediately admit another batch with
        // the released bytes. Do not leave uncharged pages in this pool.
        pages.retain_idle = kv.is_none();
        self.active.push(Request {
            id,
            prompt: prompt.to_vec(),
            position: 0,
            next: 0,
            remaining: max_new_tokens,
            eos,
            reserved,
            storage: Storage::default(),
            _kv: kv,
            pages,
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
        let result = self.run_step();
        if result.is_err() && self.budgets.is_some() {
            // No position was committed. Preserve only the previous prefix.
            let _ = self.session.decoder.stream.synchronize();
            for r in &mut self.active {
                r.pages.rollback(r.position, &mut r.storage);
            }
        }
        result
    }

    fn run_step(&mut self) -> Result<Vec<BatchToken>, TensorError> {
        let chunk = self.chunk;
        let ids: Vec<_> = self
            .active
            .iter()
            .flat_map(|r| r.input(chunk).iter().copied())
            .collect();
        let n = self.active.len();
        let sizes = self.session.sizes(ids.len(), n)?;
        if let (Some(lease), Some((_, ordinal))) = (&self.workspace, &self.budgets) {
            let required = (sizes.iter().sum::<usize>() + ids.len() + n) * 4;
            if required > lease.bytes(*ordinal) {
                return Err(exhausted());
            }
        }
        let decoder = &self.session.decoder;
        let stream = &decoder.stream;
        let mut segments = Vec::with_capacity(n);
        for r in &mut self.active {
            let rows = r.input(chunk).len();
            // KV is covered by the batch limit or an admission lease.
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

#[test]
#[ignore = "requires CUDA and an exported Granite Q8 model in model/"]
fn device_ownership_cancel_and_retry() -> Result<(), Box<dyn std::error::Error>> {
    use std::{fs, io::BufReader};
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../model");
    let model = GraniteQ8::read(
        &fs::read_to_string(dir.join("model.txt"))?,
        BufReader::new(fs::File::open(dir.join("weights.bin"))?),
    )?;
    let dev = Device::new()?;
    let ordinal = dev.graph_stream().context().ordinal();
    let ids: Vec<u32> = include_str!("../../benchmarks/granite/tokens.txt")
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .cycle()
        .take(64)
        .collect();
    let build =
        |pool: &DeviceBudgets| model.budgeted_expert_batch(&dev, pool, &[ordinal], 2, 16, 12);
    let pool = DeviceBudgets::new(&[(ordinal, 3usize << 30)])?;
    let mut batch = build(&pool)?;
    let fixed = pool.usage(ordinal)?.reserved;
    let ranks = batch.expert_stats();
    assert_eq!(ranks.len(), 2);
    let persistent: usize = ranks
        .iter()
        .map(|s| s.expert_bytes + s.shared_bytes + s.workspace_bytes)
        .sum();
    assert!(fixed > persistent);
    let page = batch.page_stats().page_bytes;
    let unit = page + 8;
    println!(
        "device={ordinal} ranks=2 resident={persistent} workspace={} page={page}",
        fixed - persistent
    );
    // Save an uninterrupted output, then retry a failed iteration with the
    // same prefix. Force the second table update to exceed available bytes.
    let mut reference = Vec::new();
    for retry in [false, true] {
        batch.submit(&ids[..32], 1, None)?;
        batch.submit(&ids[..48], 1, None)?;
        assert_eq!(pool.usage(ordinal)?.reserved, fixed + 5 * unit);
        if retry {
            let full = batch.session.budget;
            batch.session.budget = page + 16;
            assert_eq!(
                batch.step().unwrap_err().code(),
                ErrorCode::ResourceExhausted
            );
            assert_eq!(batch.page_stats().active, 0);
            assert!(batch.active.iter().all(|r| r.storage.data.is_none()));
            batch.session.budget = full;
        }
        assert!(batch.step()?.is_empty());
        assert_eq!(batch.page_stats().active, 2);
        if retry {
            let full = batch.session.budget;
            batch.session.budget = 2 * page + 16;
            assert_eq!(
                batch.step().unwrap_err().code(),
                ErrorCode::ResourceExhausted
            );
            assert_eq!(batch.page_stats().active, 2);
            assert!(batch.active.iter().all(|r| r.position == 16));
            batch.session.budget = full;
        }
        let predictions: Vec<_> = batch
            .step()?
            .into_iter()
            .chain(batch.step()?)
            .map(|t| t.token)
            .collect();
        assert_eq!(predictions.len(), 2);
        if retry {
            assert_eq!(predictions, reference);
        } else {
            reference = predictions;
        }
        assert_eq!(batch.page_stats().active, 0);
        assert_eq!(batch.page_stats().free, 0);
        assert_eq!(pool.usage(ordinal)?.reserved, fixed);
    }
    drop(batch);
    assert_eq!(pool.usage(ordinal)?.reserved, 0);
    // Fail once before worker allocation and once after shard construction.
    for limit in [persistent - 1, fixed - 1] {
        let tight = DeviceBudgets::new(&[(ordinal, limit)])?;
        assert!(matches!(build(&tight),Err(e) if e.code()==ErrorCode::ResourceExhausted));
        assert_eq!(tight.usage(ordinal)?.reserved, 0);
    }
    let tight = DeviceBudgets::new(&[(ordinal, fixed + 3 * unit)])?;
    let mut batch = build(&tight)?;
    let id = batch.submit(&ids[..48], 1, None)?;
    batch.step()?;
    assert_eq!(batch.page_stats().active, 1);
    assert_eq!(
        batch.submit(&ids[..16], 1, None).unwrap_err().code(),
        ErrorCode::ResourceExhausted
    );
    assert_eq!(tight.usage(ordinal)?.reserved, fixed + 3 * unit);
    assert!(batch.cancel(id));
    assert!(!batch.cancel(id));
    assert_eq!(tight.usage(ordinal)?.reserved, fixed);
    assert_eq!((batch.page_stats().active, batch.page_stats().free), (0, 0));
    let next = batch.submit(&ids[..16], 1, None)?;
    assert_eq!(next, id + 1);
    assert!(batch.step()?[0].finished);
    assert_eq!(tight.usage(ordinal)?.reserved, fixed);
    batch.submit(&ids[..48], 1, None)?;
    batch.step()?;
    drop(batch);
    assert_eq!(tight.usage(ordinal)?.reserved, 0);
    println!("after drop {:?}", tight.usage(ordinal)?);

    // A different batch must be able to spend the cancelled request's
    // capacity immediately, without destroying either model.
    let shared = DeviceBudgets::new(&[(ordinal, 2 * fixed + 3 * unit)])?;
    let mut a = build(&shared)?;
    let mut b = build(&shared.clone())?;
    let id = a.submit(&ids[..48], 1, None)?;
    a.step()?;
    assert_eq!(
        b.submit(&ids[..48], 1, None).unwrap_err().code(),
        ErrorCode::ResourceExhausted
    );
    assert!(a.cancel(id));
    b.submit(&ids[..48], 1, None)?;
    b.step()?;
    drop(a);
    assert_eq!(shared.usage(ordinal)?.reserved, fixed + 3 * unit);
    assert!(b.step()?.is_empty());
    assert!(b.step()?[0].finished);
    drop(b);
    assert_eq!(shared.usage(ordinal)?.reserved, 0);
    println!("shared after drop {:?}", shared.usage(ordinal)?);
    Ok(())
}
