//! Stable bindings for complete single-sequence Granite steps.
use super::*;
use tensor_engine_cuda::RowGraphs;
use tensor_engine_runtime::RegionStats;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Capture {
    Direct,
    Eager,
    Adaptive,
}

/// A reusable contiguous-KV sequence. Executables drop before their bound
/// allocations. All shapes share scratch because steps run serially.
pub struct PreparedQ8<'a> {
    graphs: RowGraphs,
    input: CudaSlice<u32>,
    output: CudaSlice<f32>,
    scratch: Vec<CudaSlice<f32>>,
    session: Q8Session<'a>,
    shapes: Vec<usize>,
    limit: usize,
    launches: usize,
    // Adaptive mode learns one stable region per prepared shape. A plan
    // owns every binding until drop, so it never invalidates a live region.
    seen: Vec<bool>,
    capture: Capture,
    regions: RegionStats,
    ids: Vec<u32>,
}

impl<'a> Q8Session<'a> {
    /// Prepare the listed prompt lengths plus one-token decode. The token
    /// limit includes the prompt. Existing sequence contents are discarded.
    pub fn prepare_replay(
        self,
        prompts: &[usize],
        limit: usize,
    ) -> Result<PreparedQ8<'a>, TensorError> {
        self.prepare(prompts, limit, Capture::Eager)
    }

    /// Bind the same buffers but submit individual kernels at every step.
    pub fn prepare_direct(
        self,
        prompts: &[usize],
        limit: usize,
    ) -> Result<PreparedQ8<'a>, TensorError> {
        self.prepare(prompts, limit, Capture::Direct)
    }

    /// Submit each prepared shape directly on its first successful use.
    /// Capture on its second use and reuse across later tokens and resets.
    /// Token IDs and the KV position are dynamic inputs outside the region.
    pub fn prepare_adaptive(
        self,
        prompts: &[usize],
        limit: usize,
    ) -> Result<PreparedQ8<'a>, TensorError> {
        self.prepare(prompts, limit, Capture::Adaptive)
    }

    fn prepare(
        mut self,
        prompts: &[usize],
        limit: usize,
        capture: Capture,
    ) -> Result<PreparedQ8<'a>, TensorError> {
        if self.pages.is_some()
            || self.ops.parallel.is_some()
            || self.ops.quantize.is_none()
            || limit == 0
            || limit > i32::MAX as usize
            || prompts.iter().any(|&r| r == 0 || r > limit)
        {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "expected single-device Q8_1 with contiguous KV and valid prompt lengths",
            ));
        }
        self.reset();
        let mut shapes = prompts.to_vec();
        shapes.push(1);
        shapes.sort_unstable();
        shapes.dedup();
        let max = *shapes.last().unwrap();
        let mut sizes = self.sizes(1, 1)?;
        for &rows in &shapes[1..] {
            // Down fusion and last-layer selection can change individual
            // buffer requirements independently of the largest row count.
            for (slot, n) in sizes.iter_mut().zip(self.sizes(rows, 1)?) {
                *slot = (*slot).max(n);
            }
        }
        let work = (sizes.iter().sum::<usize>() + max + 2) * 4;
        let kv = &self.decoder.kernels.kv;
        let kv_bytes = limit
            .checked_mul(8 * self.decoder.model.model.size("layers") * kv.width * kv.kv_heads)
            .ok_or_else(exhausted)?;
        if (self.budget - self.bytes).saturating_sub(work) < kv_bytes
            || kv.reserve(&mut self.cache, limit, kv_bytes, 0, 0, || {})? != kv_bytes
        {
            return Err(exhausted());
        }
        self.peak = self.bytes + kv_bytes + work;
        let stream = &self.decoder.stream;
        let input = stream.alloc_zeros(max + 1).map_err(error)?;
        let output = stream.alloc_zeros(1).map_err(error)?;
        let scratch = sizes
            .into_iter()
            .map(|n| stream.alloc_zeros(n))
            .collect::<Result<Vec<_>, _>>()
            .map_err(error)?;
        stream.synchronize().map_err(error)?;
        let mut plan = PreparedQ8 {
            graphs: RowGraphs::default(),
            session: self,
            seen: vec![false; shapes.len()],
            capture,
            regions: RegionStats::default(),
            shapes,
            limit,
            input,
            output,
            scratch,
            launches: 0,
            ids: Vec::with_capacity(max + 1),
        };
        if capture == Capture::Eager {
            let mut graphs = RowGraphs::default();
            let stream = plan.session.decoder.stream.clone();
            for i in 0..plan.shapes.len() {
                let rows = plan.shapes[i];
                graphs.capture(rows, &stream, || plan.submit(rows))?;
            }
            plan.regions.captures = graphs.count() as u64;
            plan.graphs = graphs;
        }
        Ok(plan)
    }
}

impl PreparedQ8<'_> {
    fn submit(&mut self, rows: usize) -> Result<(), TensorError> {
        let d = &self.session.decoder;
        let bank = self.session.bank.iter().map(|(&k, v)| (k, v)).collect();
        let mut state = d.kernels.kv.state.borrow_mut();
        d.record(
            &bank,
            &mut [Segment {
                data: state.data.as_mut().expect("fixed KV"),
                rows: rows as u32,
                position: None,
            }],
            &self.input,
            &mut self.output,
            &mut self.scratch,
            Some(&self.session.ops),
        )
        .map_err(error)
    }

    /// Forget the valid prefix. Every new step overwrites its own KV range.
    pub fn reset(&mut self) {
        self.session.cache.tokens = 0;
    }

    pub fn peak_bytes(&self) -> usize {
        self.session.peak_bytes()
    }
    pub fn graph_counts(&self) -> (usize, usize) {
        (self.graphs.count(), self.launches)
    }

    /// Count successful captures, launches after the first and invalidations.
    pub fn region_stats(&self) -> RegionStats {
        self.regions
    }

    /// Append a prepared shape. Rejected inputs leave the prefix intact.
    pub fn step(&mut self, tokens: &[u32]) -> Result<u32, TensorError> {
        let rows = tokens.len();
        let pos = self.session.cache.tokens;
        let Ok(shape) = self.shapes.binary_search(&rows) else {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "unprepared row count",
            ));
        };
        if rows > self.limit - pos {
            return Err(exhausted());
        }
        if tokens
            .iter()
            .any(|&id| id as usize >= self.session.decoder.model.vocab)
        {
            return Err(TensorError::new(
                ErrorCode::IndexOutOfRange,
                "expected valid token IDs",
            ));
        }
        self.ids.clear();
        self.ids.extend_from_slice(tokens);
        self.ids.push(pos as u32);
        let stream = self.session.decoder.stream.clone();
        let capture =
            self.capture == Capture::Adaptive && self.seen[shape] && !self.graphs.contains(rows);
        if capture {
            let mut graphs = std::mem::take(&mut self.graphs);
            let result = graphs.capture(rows, &stream, || self.submit(rows));
            self.graphs = graphs;
            result?;
            self.regions.captures += 1;
            // Mark this as the first launch even if the upload needs a retry.
            self.seen[shape] = false;
        }
        let mut result = [0f32];
        let run = (|| {
            stream
                .memcpy_htod(&self.ids[..], &mut self.input)
                .map_err(error)?;
            if !self.graphs.contains(rows) {
                self.submit(rows)?;
            } else {
                // SAFETY: only the token data and position vary. The owned
                // bank, KV and buffers never move and every step drains.
                unsafe {
                    self.graphs.launch(rows)?;
                }
                self.launches += 1;
                if self.seen[shape] {
                    self.regions.replays += 1;
                }
            }
            stream
                .memcpy_dtoh(&self.output, &mut result[..])
                .map_err(error)
        })();
        let finish = stream.synchronize().map_err(error);
        run.and(finish)?;
        self.seen[shape] = true;
        self.session.cache.tokens += rows;
        Ok(result[0].to_bits())
    }
}
