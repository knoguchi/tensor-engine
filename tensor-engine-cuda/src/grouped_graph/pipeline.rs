//! One-batch lookahead for host input streams.
use super::*;
use cudarc::driver::{CudaView, DeviceSlice, PinnedHostSlice};

/// Host F32 input and one ID slice per planned routing slot.
pub struct GroupedBatch<'a> {
    pub x: &'a [f32],
    pub ids: &'a [&'a [u32]],
}

/// Ordered batches with a budgeted second input slot. Graphs are tied
/// to a slot's addresses. Both slots share scratch on the compute stream.
pub struct GroupedPipeline<'a> {
    cache: SharedGroupedGraphCache<'a>,
    spare: Option<Slot>,
    staging: Option<Staging>,
    download: Option<Download>,
    bytes: usize,
}

struct Slot {
    plans: Vec<SharedPlan>,
    x: GraphBuffer,
    ids: Vec<GraphBuffer>,
}

impl Slot {
    fn supports(&self, batch: &GroupedBatch<'_>) -> bool {
        self.plans.iter().any(|p| {
            p.shape.0 == batch.x.len()
                && p.shape
                    .1
                    .iter()
                    .copied()
                    .eq(batch.ids.iter().map(|v| v.len()))
        })
    }
}

// The other slot owns a separate device output. Only one download is
// outstanding, so the two outputs can share a single pinned host buffer.
struct Download {
    other: Option<GraphBuffer>,
    stream: Arc<CudaStream>,
    host: PinnedHostSlice<f32>,
    pending: usize,
}

impl Download {
    fn new(
        cache: &SharedGroupedGraphCache<'_>,
        staging: &Staging,
        words: usize,
    ) -> Result<Self, TensorError> {
        let ctx = staging.stream.context();
        let stream = ctx
            .new_stream()
            .map_err(|e| driver_error("create download stream", &e))?;
        let max = cache.workspace.output.as_ref().unwrap().values().len();
        // SAFETY: read only the prefix filled by a completed D2H copy.
        // Use cacheable memory because the CPU consumes each result.
        let host = unsafe { ctx.alloc_pinned_with_flags(max, 0) }
            .map_err(|e| driver_error("pin grouped output", &e))?;
        let other = Some(GraphBuffer::uninit(&cache.device.stream, words * 4)?);
        Ok(Self {
            other,
            stream,
            host,
            pending: 0,
        })
    }

    fn queue(&mut self, out: &CudaView<'_, f32>) -> Result<(), TensorError> {
        debug_assert_eq!(self.pending, 0);
        self.stream
            .join(out.stream())
            .map_err(|e| driver_error("wait for grouped sums", &e))?;
        // cudarc copies the destination length, even for a smaller view.
        let host = self
            .host
            .as_mut_slice()
            .map_err(|e| driver_error("stage sums", &e))?;
        self.stream
            .memcpy_dtoh(out, &mut host[..out.len()])
            .map_err(|e| driver_error("download grouped output", &e))?;
        self.pending = out.len();
        Ok(())
    }

    fn collect(&mut self, results: &mut Vec<Vec<f32>>) -> Result<(), TensorError> {
        if self.pending != 0 {
            self.drain()?;
            let host = self
                .host
                .as_slice()
                .map_err(|e| driver_error("read grouped sums", &e))?;
            results.push(host[..self.pending].to_vec());
            self.pending = 0;
        }
        Ok(())
    }

    fn drain(&self) -> Result<(), TensorError> {
        self.stream
            .synchronize()
            .map_err(|e| driver_error("finish grouped download", &e))
    }
}

struct Staging {
    stream: Arc<CudaStream>,
    x: PinnedHostSlice<f32>,
    ids: Vec<PinnedHostSlice<u32>>,
}

impl Staging {
    fn new(device: &Device, x: &GraphBuffer, ids: &[GraphBuffer]) -> Result<Self, TensorError> {
        // Keep the compute context's stream tracking unchanged during capture.
        let ctx = CudaContext::new(device.stream.context().ordinal())
            .map_err(|e| driver_error("open transfer context", &e))?;
        if ctx.cu_ctx() != device.stream.context().cu_ctx() {
            return Err(error(ErrorCode::InvalidBuffer, "transfer context mismatch"));
        }
        let stream = ctx
            .new_stream()
            .map_err(|e| driver_error("create transfer stream", &e))?;
        // The first copy must follow the stream-ordered device allocations.
        stream
            .join(&device.stream)
            .map_err(|e| driver_error("wait for input allocations", &e))?;
        // SAFETY: every copied prefix is initialized before submission. The
        // transfer stream is drained before staging is reused or dropped.
        let x = unsafe { ctx.alloc_pinned(x.values().len()) }
            .map_err(|e| driver_error("pin grouped input", &e))?;
        let ids = ids
            .iter()
            .map(|id| {
                // SAFETY: same lifetime and prefix rules as the F32 input.
                unsafe { ctx.alloc_pinned(id.values().len()) }
                    .map_err(|e| driver_error("pin grouped IDs", &e))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { stream, x, ids })
    }

    fn queue(&mut self, batch: &GroupedBatch<'_>, dst: &mut Slot) -> Result<(), TensorError> {
        let n = batch.x.len();
        let x = &mut self
            .x
            .as_mut_slice()
            .map_err(|e| driver_error("stage input", &e))?[..n];
        x.copy_from_slice(batch.x);
        #[cfg(te_rocm)]
        // SAFETY: the staging stream is drained before slot reuse and on error.
        let sent = unsafe { self.stream.enqueue_staged(&*x, dst.x.values_mut()) };
        #[cfg(not(te_rocm))]
        let sent = self.stream.memcpy_htod(&*x, dst.x.values_mut());
        sent.map_err(|e| driver_error("prefetch grouped input", &e))?;
        for ((src, host), id) in batch.ids.iter().zip(&mut self.ids).zip(&mut dst.ids) {
            let data = &mut host
                .as_mut_slice()
                .map_err(|e| driver_error("stage IDs", &e))?[..src.len()];
            data.copy_from_slice(src);
            // SAFETY: the plan bounds each aligned 32-bit ID prefix.
            let mut words = unsafe { id.values_mut().transmute_mut::<u32>(src.len()) }.unwrap();
            #[cfg(te_rocm)]
            // SAFETY: the ID slots follow the same drain protocol as the input.
            let sent = unsafe { self.stream.enqueue_staged(&*data, &mut words) };
            #[cfg(not(te_rocm))]
            let sent = self.stream.memcpy_htod(&*data, &mut words);
            sent.map_err(|e| driver_error("prefetch grouped IDs", &e))?;
        }
        Ok(())
    }

    fn drain(&self) -> Result<(), TensorError> {
        self.stream
            .synchronize()
            .map_err(|e| driver_error("finish grouped prefetch", &e))
    }
}

impl Drop for GroupedPipeline<'_> {
    fn drop(&mut self) {
        if let Some(staging) = &self.staging {
            let _ = staging.drain();
        }
        if let Some(download) = &self.download {
            let _ = download.drain();
        }
    }
}

impl<'a> GroupedPipeline<'a> {
    /// Reserve the shared plan, then fit a second set of inputs, IDs and
    /// sums within the remaining budget. Fall back to upload-only overlap
    /// if a second output cannot fit, or serial copies if neither fits.
    pub fn new(
        device: &'a mut Device,
        stages: &[(&'a Q81Bank, usize)],
        shapes: &[(usize, &[usize])],
        budget: usize,
    ) -> Result<Self, TensorError> {
        let cache = SharedGroupedGraphCache::new(device, stages, shapes, budget)?;
        let mut bytes = cache.bytes();
        let mut sums = 0;
        let available = (budget - bytes) / 4;
        let paired = cache
            .plans
            .iter()
            .any(|p| p.shape.0 + p.shape.1.iter().sum::<usize>() + p.sums <= available);
        let mut x = 0;
        let mut ids = vec![0; cache.ids.len()];
        let mut candidates: Vec<_> = cache.plans.iter().collect();
        candidates.sort_by_key(|p| std::cmp::Reverse(p.shape.0 + p.shape.1.iter().sum::<usize>()));
        for plan in candidates {
            let next = x.max(plan.shape.0);
            let lengths: Vec<_> = ids
                .iter()
                .zip(&plan.shape.1)
                .map(|(&a, &b)| a.max(b))
                .collect();
            let output = if paired { sums.max(plan.sums) } else { 0 };
            if next + lengths.iter().sum::<usize>() + output <= available {
                sums = output;
                x = next;
                ids = lengths;
            }
        }
        let (spare, staging) = if x == 0 {
            (None, None)
        } else {
            let plans = cache
                .plans
                .iter()
                .filter(|p| {
                    (!paired || p.sums <= sums)
                        && p.shape.0 <= x
                        && p.shape.1.iter().zip(&ids).all(|(a, b)| a <= b)
                })
                .map(|p| SharedPlan {
                    shape: p.shape.clone(),
                    sums: p.sums,
                    graph: None,
                })
                .collect();
            bytes += (x + ids.iter().sum::<usize>()) * 4;
            let x = GraphBuffer::uninit(&cache.device.stream, x * 4)?;
            let ids = ids
                .into_iter()
                .map(|n| GraphBuffer::uninit(&cache.device.stream, n * 4))
                .collect::<Result<_, _>>()?;
            let staging = Staging::new(cache.device, &cache.x, &cache.ids)?;
            (Some(Slot { plans, x, ids }), Some(staging))
        };
        let download = if sums > 0 {
            bytes += sums * 4;
            Some(Download::new(&cache, staging.as_ref().unwrap(), sums)?)
        } else {
            None
        };
        Ok(Self {
            download,
            cache,
            spare,
            staging,
            bytes,
        })
    }

    /// Planned GPU bytes with both slots, excluding banks and device status.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Pinned host bytes used for upload and download staging.
    pub fn pinned_bytes(&self) -> usize {
        self.staging.as_ref().map_or(0, |s| {
            4 * (s.x.len() + s.ids.iter().map(|v| v.len()).sum::<usize>())
        }) + self.download.as_ref().map_or(0, |d| d.host.len() * 4)
    }

    fn swap(&mut self) {
        let slot = self.spare.as_mut().unwrap();
        std::mem::swap(&mut self.cache.x, &mut slot.x);
        std::mem::swap(&mut self.cache.ids, &mut slot.ids);
        std::mem::swap(&mut self.cache.plans, &mut slot.plans);
        if let Some(d) = &mut self.download {
            std::mem::swap(&mut self.cache.workspace.output, &mut d.other);
        }
        self.cache.uploaded = None;
    }

    /// Upload fresh inputs and return checked host sums in submission order.
    /// Use the same batch order to reuse the same slot-specific graphs.
    pub fn run(&mut self, batches: &[GroupedBatch<'_>]) -> Result<Vec<Vec<f32>>, TensorError> {
        if !self.cache.valid {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalidated grouped pipeline",
            ));
        }
        // Start small when only the primary slot can hold batch two.
        let mut secondary = self.spare.as_ref().is_some_and(|slot| {
            batches.len() >= 2 && slot.supports(&batches[0]) && !slot.supports(&batches[1])
        });
        if secondary {
            self.swap();
        }
        let result = self.execute(batches, &mut secondary);
        // Also drain partially submitted copies on any failure.
        if result.is_err() {
            let compute = self.cache.finish();
            let transfer = self.staging.as_ref().map(Staging::drain).transpose();
            let download = self
                .download
                .as_mut()
                .map(|d| {
                    d.pending = 0;
                    d.drain()
                })
                .transpose();
            if compute.is_err() || transfer.is_err() || download.is_err() {
                self.cache.valid = false;
            }
        }
        if secondary {
            self.swap();
        }
        result
    }

    fn execute(
        &mut self,
        batches: &[GroupedBatch<'_>],
        secondary: &mut bool,
    ) -> Result<Vec<Vec<f32>>, TensorError> {
        let mut outputs = Vec::with_capacity(batches.len());
        let mut ready = false;
        let stream = self.cache.device.stream.clone();
        for (i, batch) in batches.iter().enumerate() {
            let lengths: Vec<_> = batch.ids.iter().map(|v| v.len()).collect();
            if ready {
                if self.download.is_some() {
                    let staging = self.staging.as_ref().unwrap();
                    // Only the previous graph reads the next upload target.
                    // Fence before launching this graph to keep it independent.
                    staging.drain()?;
                    staging
                        .stream
                        .join(&stream)
                        .map_err(|e| driver_error("wait for slot", &e))?;
                }
                self.swap();
                *secondary = !*secondary;
                self.cache.uploaded = Some((batch.x.len(), lengths.clone()));
            } else {
                // Consecutive uses of one slot must retire its old output.
                if let Some(d) = &mut self.download {
                    d.collect(&mut outputs)?;
                }
                self.cache.upload(batch.x, batch.ids)?;
            }
            let (_, out) = self.cache.run(batch.x.len(), &lengths)?;
            ready = false;
            if let (Some(slot), Some(s), Some(next)) =
                (&mut self.spare, &mut self.staging, batches.get(i + 1))
                && slot.supports(next)
            {
                s.queue(next, slot)?;
                ready = true;
            }
            if let Some(d) = &mut self.download {
                // While graph i and upload i+1 run, retire download i-1.
                // It must finish before the following graph can reuse its slot.
                d.collect(&mut outputs)?;
                if ready {
                    d.queue(&out)?;
                    continue;
                }
            }
            // When there is no following independent compute, download
            // directly to the final host vector and avoid an extra copy.
            outputs.push(
                stream
                    .clone_dtoh(&out)
                    .map_err(|e| driver_error("download grouped sums", &e))?,
            );
            // Compute is complete before its slot becomes a transfer target.
            self.cache.finish()?;
            if ready {
                self.staging.as_ref().unwrap().drain()?;
            }
        }
        Ok(outputs)
    }
}
