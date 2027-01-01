//! One-step traffic planning for an immutable bank on one local device.
use super::*;

/// Reproduce the immutable bytes of a block in host staging.
pub type BlockGenerator<'a> = dyn FnMut(u32, &mut [u8]) -> Result<(), TensorError> + 'a;

/// Median costs for one device, storage source, block size and consumer shape.
/// Startup charges are per contiguous read, upload or extra partition.
#[derive(Clone, Copy, Debug)]
pub struct TrafficCosts {
    pub read_start_ns: u64,
    pub read_block_ns: u64,
    pub upload_start_ns: u64,
    pub upload_block_ns: u64,
    pub lookup_ns: u64,
    pub compact_ns: u64,
    pub extra_partition_ns: u64,
    pub generate_block_ns: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrafficPolicy {
    Auto,
    Full,
    Selected,
    Regenerate,
    Retain,
}

#[derive(Debug)]
pub struct TrafficStats {
    pub policy: TrafficPolicy,
    /// Estimated variable time, excluding common compaction and product.
    pub estimated_ns: u128,
    pub regenerated: usize,
    pub device_hits: usize,
    pub index_upload_bytes: usize,
    pub execution: PartitionStats,
}

#[derive(Default)]
struct Reads {
    runs: usize,
    blocks: usize,
    last: Option<u32>,
}
impl Reads {
    fn push(&mut self, id: u32) {
        self.runs += usize::from(self.last.and_then(|n| n.checked_add(1)) != Some(id));
        self.last = Some(id);
        self.blocks += 1;
    }
    fn cost(&self, c: TrafficCosts) -> u128 {
        self.runs as u128 * c.read_start_ns as u128 + self.blocks as u128 * c.read_block_ns as u128
    }
}

struct Choices {
    full: Option<u128>,
    selected: Option<u128>,
    regenerate: Option<u128>,
    retain: Option<u128>,
}
impl Choices {
    fn choose(self, policy: TrafficPolicy) -> Result<(TrafficPolicy, u128), TensorError> {
        use TrafficPolicy::*;
        // Preserve an equally cheap bank for subsequent requests.
        [
            (Retain, self.retain),
            (Selected, self.selected),
            (Full, self.full),
            (Regenerate, self.regenerate),
        ]
        .into_iter()
        .filter(|(p, _)| policy == Auto || *p == policy)
        .filter_map(|(p, ns)| ns.map(|v| (p, v)))
        .min_by_key(|v| v.1)
        .ok_or_else(|| limit("requested traffic policy cannot fit or lacks a generator"))
    }
}

impl<S> Store<S> {
    // Reuse the LRU order without cloning any block data. Distinct IDs occur
    // once, so after i rows of the compact list only capacity-i old entries
    // can still serve a future partition. Each group copies hits before fills.
    fn predict_reads(&self, unique: &[u32], chunk: usize) -> Reads {
        let mut reads = Reads::default();
        let mut survivors =
            (chunk < unique.len() && !self.cached.is_empty()).then(|| self.lru.clone());
        let mut done = 0;
        for part in unique.chunks(chunk) {
            reads.last = None;
            for &id in part {
                let hit = self.cached.get(&id).is_some_and(|(age, _)| {
                    survivors.as_mut().is_none_or(|set| set.remove(&(*age, id)))
                });
                if !hit {
                    reads.push(id);
                }
            }
            done += part.len();
            if let Some(set) = &mut survivors {
                while set.len() > self.capacity.saturating_sub(done) {
                    set.pop_first();
                }
            }
        }
        reads
    }
}

impl<S: TileIo, D: Device> DeviceWeightBlocks<'_, S, D> {
    /// Execute one row-independent product. The bank limit comes from
    /// on_device. Host staging and transient device workspace are independent.
    /// Fixed modes never silently change policy. Non-retained modes release
    /// any previous device bank before materializing a new one.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_traffic(
        &mut self,
        features: Arc<D::Buffer>,
        ids: Arc<D::Buffer>,
        rows: usize,
        output_row_bytes: usize,
        staging: usize,
        workspace: usize,
        policy: TrafficPolicy,
        costs: TrafficCosts,
        generator: Option<&mut BlockGenerator<'_>>,
        mut consume: impl FnMut(
            &mut D,
            WeightPartition<D::Buffer>,
        ) -> Result<Arc<D::Buffer>, TensorError>,
    ) -> Result<(Arc<D::Buffer>, TrafficStats), TensorError> {
        use TrafficPolicy::*;
        let block = self.weights.block;
        let capacity = self.gpu.slots.len();
        let blocks = self.weights.descriptor.shape[0];
        let chunk = capacity.min(staging / block);
        let input = self
            .gpu
            .device
            .selection_bytes(&features)
            .ok_or_else(invalid)?;
        let rank_bytes = rows.checked_mul(4).ok_or_else(invalid)?;
        let output = rows.checked_mul(output_row_bytes).ok_or_else(invalid)?;
        if rows == 0
            || input == 0
            || !input.is_multiple_of(rank_bytes)
            || output == 0
            || !output_row_bytes.is_multiple_of(4)
            || self.gpu.device.selection_bytes(&ids) != Some(rank_bytes)
        {
            return Err(invalid());
        }
        let base = input.checked_add(rank_bytes).ok_or_else(invalid)?;
        let upload = |count: usize, calls: usize| {
            count as u128 * costs.upload_block_ns as u128
                + calls as u128 * costs.upload_start_ns as u128
        };
        // Warm fast path. Lookup returns only misses and the exact physical
        // ranks. All other policies must at minimum upload every requested
        // block. When retention beats that lower bound, skip compaction.
        self.weights.check_cancel()?;
        let lookup_bytes = 4 * (rows + 4 * capacity + 2);
        let mut probe_cost = None;
        let mut probe_down = 0;
        let mut probe_up = 0;
        let mut probe_peak = 0;
        if matches!(policy, Auto | Retain) && self.gpu.bank.is_some() && lookup_bytes <= workspace {
            probe_down = 8;
            probe_up = capacity * 4;
            probe_peak = lookup_bytes;
            match self.gpu.plan(&ids, rows, usize::MAX, workspace) {
                Ok(request) => {
                    let n = request.distinct;
                    let missing = request.pairs.len();
                    probe_down += missing * 8;
                    let mut reads = Reads::default();
                    let mut patches = 0;
                    let mut last = None;
                    for &(id, slot) in &request.pairs {
                        if !self.weights.store.cached.contains_key(&id) {
                            reads.push(id);
                        }
                        if last != Some(slot) {
                            patches += 1;
                        }
                        last = Some(slot + 1);
                    }
                    let estimated_ns = reads.cost(costs) + upload(missing, patches);
                    probe_cost = Some(estimated_ns);
                    // The other paths need fresh dense ranks. Even a full read
                    // must cover every uncached block. A generator can bypass IO.
                    let min_io = if reads.blocks == 0 {
                        0
                    } else {
                        costs.read_start_ns as u128
                            + reads.blocks as u128 * costs.read_block_ns as u128
                    };
                    let min_prep = if generator.is_some() {
                        min_io.min(n as u128 * costs.generate_block_ns as u128)
                    } else {
                        min_io
                    };
                    let lower_bound = upload(n, 1) + min_prep + costs.compact_ns as u128;
                    if missing <= staging / block
                        && (policy == Retain || estimated_ns <= lower_bound)
                    {
                        let selected = self.apply_request(request)?;
                        let resident = base.checked_add(capacity * block).ok_or_else(invalid)?;
                        let peak = resident
                            .checked_add(
                                lookup_bytes
                                    .max(rank_bytes.checked_add(output).ok_or_else(invalid)?),
                            )
                            .ok_or_else(invalid)?;
                        let result = consume(
                            self.gpu.device,
                            WeightPartition {
                                rows,
                                features,
                                indices: selected.indices,
                                bank: selected.bank,
                                descriptor: selected.descriptor,
                            },
                        );
                        let drained = self.gpu.device.finish();
                        let values = result?;
                        drained?;
                        self.weights.check_cancel()?;
                        if self.gpu.device.selection_bytes(&values) != Some(output) {
                            return Err(invalid());
                        }
                        return Ok((
                            values,
                            TrafficStats {
                                policy: Retain,
                                estimated_ns,
                                regenerated: 0,
                                device_hits: selected.hits,
                                index_upload_bytes: probe_up,
                                execution: PartitionStats {
                                    partitions: 1,
                                    distinct: n,
                                    read_bytes: selected.read_bytes,
                                    weight_upload_bytes: selected.weight_upload_bytes,
                                    index_download_bytes: probe_down,
                                    workspace_peak_bytes: lookup_bytes,
                                    device_peak_bytes: peak,
                                },
                            },
                        ));
                    }
                }
                Err(e) if e.code() == ErrorCode::ResourceExhausted && policy == Auto => {}
                Err(e) => return Err(e),
            }
        }
        let (unique, ranks, scratch) =
            self.weights
                .compact(self.gpu.device, &ids, rows, workspace)?;
        let n = unique.len();
        let aligned = self.gpu.slots.starts_with(&unique);
        let cold = self.gpu.bank.is_none();
        let remap = !aligned && !cold;
        let selected = self.weights.store.predict_reads(&unique, chunk.max(1));
        let mut retained = Reads::default();
        let mut misses = 0;
        // Only track requested IDs, even for a very large, mostly vacant bank.
        let mut resident = BTreeSet::new();
        if !cold && !aligned && n <= capacity {
            for &id in &self.gpu.slots {
                if id != EMPTY && unique.binary_search(&id).is_ok() {
                    resident.insert(id);
                }
            }
        }
        if !aligned && n <= capacity {
            for &id in &unique {
                if !resident.contains(&id) {
                    misses += 1;
                    if !self.weights.store.cached.contains_key(&id) {
                        retained.push(id);
                    }
                }
            }
        }
        let parts = n.div_ceil(chunk.max(1));
        let common = upload(n, parts) + (parts - 1) as u128 * costs.extra_partition_ns as u128;

        let choices = Choices {
            full: (blocks <= chunk).then(|| {
                costs.read_start_ns as u128
                    + blocks as u128 * costs.read_block_ns as u128
                    + upload(blocks, 1)
            }),
            selected: (chunk > 0).then(|| selected.cost(costs) + common),
            regenerate: (chunk > 0 && generator.is_some())
                .then(|| n as u128 * costs.generate_block_ns as u128 + common),
            retain: (n <= capacity
                && misses <= staging / block
                && (!remap || lookup_bytes <= workspace))
                .then(|| {
                    if aligned {
                        0
                    } else {
                        probe_cost.unwrap_or_else(|| {
                            retained.cost(costs) + upload(misses, usize::from(misses > 0))
                        }) + u128::from(remap) * costs.lookup_ns as u128
                    }
                }),
        };
        let (policy, estimated_ns) = choices.choose(policy)?;
        let peak = base
            .checked_add(scratch.max(probe_peak))
            .and_then(|v| v.checked_add(self.allocated_bytes()))
            .ok_or_else(invalid)?;
        let mut stats = TrafficStats {
            policy,
            estimated_ns,
            regenerated: if policy == Regenerate { n } else { 0 },
            device_hits: 0,
            index_upload_bytes: probe_up,
            execution: PartitionStats {
                distinct: n,
                partitions: 1,
                index_download_bytes: probe_down + 4 * (n + 1),
                workspace_peak_bytes: scratch.max(probe_peak),
                device_peak_bytes: peak,
                ..Default::default()
            },
        };
        if policy != Retain {
            self.clear()?;
        }
        if matches!(policy, Selected | Regenerate) {
            let (values, mut execution) = self.weights.run_partition(
                self.gpu.device,
                features,
                &ids,
                rows,
                output_row_bytes,
                PartitionBudget {
                    device_weights: capacity * block,
                    host_staging: staging,
                    device_workspace: workspace,
                },
                Some((unique, ranks, scratch)),
                if policy == Regenerate {
                    generator
                } else {
                    None
                },
                consume,
            )?;
            execution.index_download_bytes += probe_down;
            execution.workspace_peak_bytes = execution.workspace_peak_bytes.max(probe_peak);
            execution.device_peak_bytes = execution.device_peak_bytes.max(peak);
            stats.execution = execution;
            return Ok((values, stats));
        }
        let (bank, indices, slots) = if policy == Full {
            drop(ranks);
            let size = blocks * block;
            let data = Scratch::download(&mut Pool::default(), size, |dst| {
                self.weights
                    .store
                    .source
                    .read(self.weights.store.input, 0, dst)
            })?;
            self.weights.check_cancel()?;
            stats.execution.read_bytes = size;
            stats.execution.weight_upload_bytes = size;
            (Arc::new(self.gpu.device.upload(data.view())?), ids, blocks)
        } else {
            let selected = if remap {
                drop(ranks);
                let s = self.select(&ids, rows, staging, workspace)?;
                stats.index_upload_bytes += s.index_upload_bytes;
                stats.execution.index_download_bytes += s.index_download_bytes;
                stats.execution.workspace_peak_bytes = scratch.max(s.index_device_bytes);
                stats.execution.device_peak_bytes =
                    peak.max(base + capacity * block + s.index_device_bytes);
                s
            } else {
                let (pairs, stage) = if cold {
                    let data = self.weights.load(unique.iter().copied(), (), 0)?;
                    (
                        unique
                            .iter()
                            .enumerate()
                            .map(|(slot, &id)| (id, slot as u32))
                            .collect(),
                        Some((data.data, data.read_bytes)),
                    )
                } else {
                    (vec![], None)
                };
                let request = Request {
                    pairs,
                    distinct: n,
                    indices: ranks,
                    cold,
                    scratch,
                    next_hand: n % capacity,
                };
                self.gpu
                    .apply(request, stage, || self.weights.check_cancel())?
            };
            stats.device_hits = selected.hits;
            stats.execution.read_bytes = selected.read_bytes;
            stats.execution.weight_upload_bytes = selected.weight_upload_bytes;
            (selected.bank, selected.indices, capacity)
        };
        let live = [
            output,
            slots * block,
            if policy == Full { 0 } else { rank_bytes },
        ]
        .into_iter()
        .try_fold(base, |v, b| v.checked_add(b).ok_or_else(invalid))?;
        stats.execution.device_peak_bytes = stats.execution.device_peak_bytes.max(live);
        let mut descriptor = self.weights.descriptor.clone();
        descriptor.shape[0] = slots;
        self.weights.check_cancel()?;
        let values = consume(
            self.gpu.device,
            WeightPartition {
                rows,
                features,
                bank,
                indices,
                descriptor,
            },
        );
        let drained = self.gpu.device.finish();
        let values = values?;
        drained?;
        self.weights.check_cancel()?;
        if self.gpu.device.selection_bytes(&values) != Some(output) {
            return Err(invalid());
        }
        Ok((values, stats))
    }
}
