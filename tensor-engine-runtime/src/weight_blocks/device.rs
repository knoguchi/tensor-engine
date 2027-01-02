//! A cache owns one source and layout and borrows one device. Only its
//! block number varies, so no global source ID or pointer identity is needed.
use super::*;
pub(super) mod traffic;

/// A resident matrix bank and the slot indices for this selection. Bind both
/// as resident graph inputs. Other slots are outside the selection.
pub struct ResidentWeights<B> {
    /// First extent is slot capacity, including any vacant slots.
    pub descriptor: TensorDescriptor,
    pub bank: Arc<B>,
    pub indices: Arc<B>,
    /// Distinct requested blocks already resident.
    pub hits: usize,
    pub misses: usize,
    pub evictions: usize,
    pub read_bytes: usize,
    pub weight_upload_bytes: usize,
    pub index_upload_bytes: usize,
    pub index_download_bytes: usize,
    /// Peak temporary device payload including ranks, excluding bank and input.
    pub index_device_bytes: usize,
}

/// An opt-in, fixed-capacity bank. Cloning a selected bank pins its storage.
/// Concurrent readers may hit the same bank. Release all readers before
/// filling new slots. No copy-on-write allocation can exceed the budget.
pub struct DeviceWeightBlocks<'d, S, D: Device> {
    weights: WeightBlocks<S>,
    gpu: Bank<'d, D>,
}
struct Bank<'d, D: Device> {
    descriptor: TensorDescriptor,
    block: usize,
    device: &'d mut D,
    bank: Option<Arc<D::Buffer>>,
    slots: Vec<u32>,
    hand: usize,
}

fn limit(message: &'static str) -> TensorError {
    TensorError::new(ErrorCode::ResourceExhausted, message)
}
fn invalid() -> TensorError {
    TensorError::new(ErrorCode::InvalidBuffer, "invalid device block lookup")
}
const EMPTY: u32 = u32::MAX;

impl<S: TileIo> WeightBlocks<S> {
    /// Bind this immutable source to a device. Budget is the resident weight
    /// payload, rounded down to complete slots. Lookup scratch is separate.
    pub fn on_device<D: Device>(
        self,
        device: &mut D,
        budget: usize,
    ) -> Result<DeviceWeightBlocks<'_, S, D>, TensorError> {
        let blocks = self.descriptor.shape[0];
        if u32::try_from(blocks).is_err() {
            return Err(invalid());
        }
        let capacity = (budget / self.block).min(blocks);
        if capacity == 0 {
            return Err(limit("no weight block fits device budget"));
        }
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(capacity)
            .map_err(|_| limit("cannot allocate block directory"))?;
        slots.resize(capacity, EMPTY);
        Ok(DeviceWeightBlocks {
            gpu: Bank {
                descriptor: self.descriptor.clone(),
                block: self.block,
                device,
                bank: None,
                slots,
                hand: 0,
            },
            weights: self,
        })
    }
}

impl<S: TileIo, D: Device> DeviceWeightBlocks<'_, S, D> {
    /// Use this queue for the consumer of the selected tensors.
    pub fn device(&mut self) -> &mut D {
        self.gpu.device
    }
    pub fn cached_bytes(&self) -> usize {
        self.gpu.slots.iter().filter(|&&v| v != EMPTY).count() * self.weights.block
    }
    pub fn allocated_bytes(&self) -> usize {
        if self.gpu.bank.is_some() {
            self.gpu.slots.len() * self.weights.block
        } else {
            0
        }
    }
    /// Release the GPU bank once there are no outstanding readers.
    pub fn clear(&mut self) -> Result<(), TensorError> {
        if self
            .gpu
            .bank
            .as_mut()
            .is_some_and(|b| Arc::get_mut(b).is_none())
        {
            return Err(limit("device weight bank still in use"));
        }
        self.gpu.bank = None;
        self.gpu.slots.fill(EMPTY);
        self.gpu.hand = 0;
        Ok(())
    }

    /// Select a dense UInt32 ID tensor. Host staging covers distinct misses
    /// only. If the working set exceeds capacity, use a smaller request or
    /// the host-staged WeightBlocks::select_resident path.
    pub fn select(
        &mut self,
        ids: &D::Buffer,
        count: usize,
        staging_budget: usize,
        workspace_budget: usize,
    ) -> Result<ResidentWeights<D::Buffer>, TensorError> {
        self.weights.check_cancel()?;
        let request = self
            .gpu
            .plan(ids, count, staging_budget, workspace_budget)?;
        self.apply_request(request)
    }

    fn apply_request(
        &mut self,
        request: Request<D::Buffer>,
    ) -> Result<ResidentWeights<D::Buffer>, TensorError> {
        self.weights.check_cancel()?;
        let stage = if request.pairs.is_empty() {
            None
        } else {
            self.gpu.writable()?;
            let selected = self
                .weights
                .load(request.pairs.iter().map(|p| p.0), (), 0)?;
            Some((selected.data, selected.read_bytes))
        };
        self.gpu
            .apply(request, stage, || self.weights.check_cancel())
    }
}

struct Request<B> {
    pairs: Vec<(u32, u32)>,
    distinct: usize,
    indices: B,
    cold: bool,
    scratch: usize,
    next_hand: usize,
}
impl<D: Device> Bank<'_, D> {
    fn writable(&mut self) -> Result<(), TensorError> {
        if self
            .bank
            .as_mut()
            .is_some_and(|b| Arc::get_mut(b).is_none())
        {
            return Err(limit("device weight bank still in use"));
        }
        Ok(())
    }
    fn plan(
        &mut self,
        ids: &D::Buffer,
        count: usize,
        staging_budget: usize,
        workspace_budget: usize,
    ) -> Result<Request<D::Buffer>, TensorError> {
        if count == 0 || u32::try_from(count).is_err() {
            return Err(invalid());
        }
        let capacity = self.slots.len();
        let mut scratch = capacity
            .checked_mul(4)
            .and_then(|n| n.checked_add(2))
            .and_then(|n| n.checked_add(count))
            .and_then(|n| n.checked_mul(4))
            .filter(|&n| n <= workspace_budget)
            .ok_or_else(|| limit("block lookup exceeds device workspace"))?;
        let blocks = self.descriptor.shape[0];
        self.device.flush_region()?;
        // With an empty directory every distinct ID is a miss. The
        // existing compactor assigns storage-order ranks in a single pass.
        let cold = self.bank.is_none() && count.min(blocks) < 4 * capacity + 2;
        let (mut pairs, distinct, indices) = if cold {
            let (unique, indices) = self.device.compact_indices(ids, count, blocks)?;
            if unique.len() > capacity {
                return Err(limit("request exceeds device weight bank"));
            }
            scratch = (count + count.min(blocks) + 1) * 4;
            let n = unique.len();
            (
                unique
                    .into_iter()
                    .enumerate()
                    .map(|(i, id)| (id, i as u32))
                    .collect(),
                n,
                indices,
            )
        } else {
            self.device
                .lookup_blocks(ids, count, blocks, &self.slots, self.hand)?
        };
        let misses = pairs.len();
        if distinct == 0 || distinct > count.min(capacity) || misses > distinct {
            return Err(invalid());
        }
        let block = self.block;
        if misses > staging_budget / block {
            return Err(limit("device misses exceed host staging budget"));
        }
        let mut next_hand = self.hand;
        if let Some(&(_, last)) = pairs.last() {
            let mut targets = BTreeSet::new();
            pairs.sort_unstable();
            if pairs.iter().any(|&(id, slot)| {
                id as usize >= blocks || slot as usize >= capacity || !targets.insert(slot)
            }) || pairs.windows(2).any(|w| w[0].0 == w[1].0)
            {
                return Err(invalid());
            }
            next_hand = (last as usize + 1) % capacity;
        }
        Ok(Request {
            pairs,
            distinct,
            indices,
            cold,
            scratch,
            next_hand,
        })
    }
    fn apply(
        &mut self,
        request: Request<D::Buffer>,
        stage: Option<(Scratch, usize)>,
        check: impl Fn() -> Result<(), TensorError>,
    ) -> Result<ResidentWeights<D::Buffer>, TensorError> {
        let Request {
            pairs,
            distinct,
            indices,
            cold,
            scratch,
            next_hand,
        } = request;
        let capacity = self.slots.len();
        let block = self.block;
        let misses = pairs.len();
        let mut evictions = 0;
        let mut read_bytes = 0;
        if misses > 0 {
            self.writable()?;
            let (stage, read) = stage.ok_or_else(invalid)?;
            read_bytes = read;
            let data = stage.view().as_slice::<u8>()?;
            let mut fresh = None;
            if cold && misses == capacity {
                let full = self.device.upload(stage.view())?;
                fresh = Some(full);
            } else {
                let bank = match &mut self.bank {
                    Some(current) => Arc::get_mut(current).unwrap(),
                    None => fresh.insert(self.device.weight_bank(capacity * block)?),
                };
                // Invalidate before the first write. A failed or cancelled copy
                // must never leave a stale tag pointing at overwritten data.
                for &(_, slot) in &pairs {
                    let entry = &mut self.slots[slot as usize];
                    evictions += usize::from(*entry != EMPTY);
                    *entry = EMPTY;
                }
                let mut start = 0;
                while start < misses {
                    check()?;
                    let mut end = start + 1;
                    while end < misses && pairs[end].1 == pairs[end - 1].1 + 1 {
                        end += 1;
                    }
                    self.device.write_blocks(
                        bank,
                        pairs[start].1 as usize * block,
                        BufferView::from_bytes(&data[start * block..end * block]),
                    )?;
                    start = end;
                }
            }
            check()?;
            if let Some(bank) = fresh {
                self.bank = Some(Arc::new(bank));
            }
            for &(id, slot) in &pairs {
                self.slots[slot as usize] = id;
            }
            self.hand = next_hand;
        }
        let mut descriptor = self.descriptor.clone();
        descriptor.shape[0] = capacity;
        Ok(ResidentWeights {
            descriptor,
            bank: self.bank.as_ref().ok_or_else(invalid)?.clone(),
            indices: Arc::new(indices),
            hits: distinct - misses,
            misses,
            evictions,
            read_bytes,
            weight_upload_bytes: misses * block,
            index_upload_bytes: if cold { 0 } else { capacity * 4 },
            index_download_bytes: if cold {
                4 * (1 + misses)
            } else {
                8 + 8 * misses
            },
            index_device_bytes: scratch,
        })
    }
}

use std::time::{Duration, Instant};

/// Wall-clock intervals from the reader and consumer, on the same host clock.
#[derive(Debug, Default)]
pub struct WeightPipelineStats {
    pub completed: usize,
    pub staging: Duration,
    pub consumer: Duration,
    /// Intersection of storage/staging with the preceding consumer and drain.
    pub overlap: Duration,
    /// Live host cache plus the one staging payload, excluding metadata.
    pub host_peak_bytes: usize,
    /// Peak additional index payload, including current and next ranks.
    pub index_peak_bytes: usize,
}

impl<S: TileIo + Send, D: Device> DeviceWeightBlocks<'_, S, D> {
    /// Read and stage at most one request ahead of the ordered consumer.
    /// Inputs are resident (IDs, count) pairs on this device. Workspace covers
    /// both the current ranks and the next lookup. A callback may enqueue work.
    /// It must release bank handles before a subsequent fill. On error the
    /// reader joins and any queued product drains before the bank can be reused.
    pub fn pipeline<'a>(
        &mut self,
        requests: impl IntoIterator<Item = (&'a D::Buffer, usize)>,
        staging_budget: usize,
        workspace_budget: usize,
        mut consume: impl FnMut(&mut D, ResidentWeights<D::Buffer>) -> Result<(), TensorError>,
    ) -> Result<WeightPipelineStats, TensorError>
    where
        D::Buffer: 'a,
    {
        use std::sync::{Mutex, mpsc::sync_channel};
        let mut requests = requests.into_iter();
        let mut stats = WeightPipelineStats {
            host_peak_bytes: self.weights.cached_bytes(),
            ..Default::default()
        };
        let Some((ids, mut count)) = requests.next() else {
            return Ok(stats);
        };
        self.weights.check_cancel()?;
        let gpu = &mut self.gpu;
        let mut current = gpu.plan(ids, count, staging_budget, workspace_budget)?;
        stats.index_peak_bytes = current.scratch;
        let block = gpu.block;
        // The accounting guard belongs to the caller. Only the store and
        // initialized payloads cross threads, never device objects or Held.
        let store = Mutex::new(&mut self.weights.store);
        let result = std::thread::scope(|scope| {
            let (jobs, rx) = sync_channel::<Vec<u32>>(1);
            let (tx, ready) = sync_channel(1);
            let mut receiver = Some((rx, tx));
            let shared = &store;
            let mut reader = None;
            let mut previous: Option<(Instant, Instant)> = None;
            let check = || store.lock().map_err(|_| invalid())?.check_cancel();
            let mut stage = if current.pairs.is_empty() {
                None
            } else {
                gpu.writable()?;
                let mut source = store.lock().map_err(|_| invalid())?;
                let (data, hits) =
                    source.stage(current.pairs.iter().map(|p| p.0), &mut self.weights.held)?;
                stats.host_peak_bytes = stats
                    .host_peak_bytes
                    .max((source.cached.len() + current.pairs.len()) * block);
                Some((data, (current.pairs.len() - hits) * block))
            };
            loop {
                if let Some((start, end)) = previous.take() {
                    let (data, bytes, peak, begin, finish) =
                        ready.recv().map_err(|_| invalid())??;
                    stats.staging += finish - begin;
                    stats.overlap += std::cmp::min(end, finish)
                        .saturating_duration_since(std::cmp::max(start, begin));
                    stats.host_peak_bytes = stats.host_peak_bytes.max(peak);
                    stage = Some((Scratch::receive(data), bytes));
                }
                check()?;
                let selection = gpu.apply(current, stage.take(), check)?;
                let next = requests
                    .next()
                    .map(|(ids, n)| {
                        let live = count * 4;
                        let plan = gpu.plan(
                            ids,
                            n,
                            staging_budget,
                            workspace_budget.checked_sub(live).ok_or_else(invalid)?,
                        )?;
                        stats.index_peak_bytes = stats.index_peak_bytes.max(live + plan.scratch);
                        Ok::<_, TensorError>((plan, n))
                    })
                    .transpose();
                // A bad future request cannot suppress an earlier output.
                let mut pending = false;
                if let Ok(Some((plan, _))) = &next
                    && !plan.pairs.is_empty()
                {
                    if let Some((rx, tx)) = receiver.take() {
                        reader = Some(
                            std::thread::Builder::new()
                                .name("weight-reader".into())
                                .spawn_scoped(scope, move || {
                                    let mut held = hold(Space::Host, 0);
                                    while let Ok(ids) = rx.recv() {
                                        let n = ids.len();
                                        let result = (|| {
                                            let mut source =
                                                shared.lock().map_err(|_| invalid())?;
                                            let begin = Instant::now();
                                            let (data, hits) =
                                                source.stage(ids.into_iter(), &mut held)?;
                                            Ok::<_, TensorError>((
                                                data.send(),
                                                (n - hits) * block,
                                                (source.cached.len() + n) * block,
                                                begin,
                                                Instant::now(),
                                            ))
                                        })();
                                        if tx.send(result).is_err() {
                                            break;
                                        }
                                    }
                                })
                                .map_err(|_| limit("cannot start weight reader"))?,
                        );
                    }
                    jobs.send(plan.pairs.iter().map(|p| p.0).collect())
                        .map_err(|_| invalid())?;
                    pending = true;
                }
                let start = Instant::now();
                let submitted = consume(gpu.device, selection);
                let drained = gpu.device.finish();
                let end = Instant::now();
                submitted?;
                drained?;
                stats.completed += 1;
                stats.consumer += end - start;
                if pending {
                    previous = Some((start, end));
                }
                let Some((plan, n)) = next? else { break };
                current = plan;
                count = n;
            }
            drop(jobs);
            if let Some(handle) = reader {
                handle.join().map_err(|_| invalid())?;
            }
            check()?;
            Ok(stats)
        });
        self.weights.held.resize(self.weights.cached_bytes());
        result
    }
}
