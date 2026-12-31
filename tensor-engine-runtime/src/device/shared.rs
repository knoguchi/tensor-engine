use super::*;
use crate::{DeviceResources, ModelRequest};
use std::collections::{HashMap, HashSet};

type Identity = ([u8; 16], TensorDescriptor);

struct Allocation<B> {
    buffer: Arc<B>,
    owners: HashSet<u64>,
    last: u64,
    bytes: usize,
}

/// One device, one budget and a global namespace of immutable content keys.
/// Only required Shared inputs with a key participate. Callers must guarantee
/// that equal keys and descriptors mean identical bytes across all models.
pub struct SharedModelCache<D: Device> {
    weights: HashMap<Identity, Allocation<D::Buffer>>,
    device: D,
    budget: usize,
    bytes: usize,
    clock: u64,
}

impl<D: Device> SharedModelCache<D> {
    pub fn new(device: D, budget: usize) -> Self {
        Self {
            weights: HashMap::new(),
            device,
            budget,
            bytes: 0,
            clock: 0,
        }
    }

    /// Release all allocations and return the underlying device.
    pub fn into_device(self) -> D {
        self.device
    }

    /// Unique retained device bytes, excluding backend allocator reserves.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Drop a model's claims. Only the last release frees a resident weight.
    pub fn release(&mut self, id: u64) {
        self.weights.retain(|_, w| {
            if w.owners.remove(&id) && w.owners.is_empty() {
                self.bytes -= w.bytes;
                return false;
            }
            true
        });
    }

    pub fn set_budget(&mut self, bytes: usize) {
        self.budget = bytes;
        self.trim(bytes, &HashMap::new());
    }

    fn trim(&mut self, target: usize, active: &HashMap<Identity, usize>) {
        if self.bytes <= target {
            return;
        }
        let mut candidates: Vec<_> = self
            .weights
            .iter()
            .filter(|(k, _)| !active.contains_key(*k))
            .map(|(k, w)| (w.last, k.clone()))
            .collect();
        candidates.sort_unstable_by_key(|c| c.0);
        for (_, key) in candidates {
            if self.bytes <= target {
                break;
            }
            self.bytes -= self.weights.remove(&key).unwrap().bytes;
        }
    }

    /// Run one model. working_set includes weights and transient storage.
    /// A successful nonempty call replaces this model's previous claims.
    pub fn execute(
        &mut self,
        id: u64,
        working_set: usize,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
    ) -> Result<DeviceResources, TensorError> {
        self.execute_cancellable(
            id,
            working_set,
            graph,
            inputs,
            keys,
            outputs,
            &ModelRequest::default(),
        )
    }

    /// Cancellation drains submitted work without publishing new ownership.
    /// Admission evictions are permanent. Ignore outputs on any error.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cancellable(
        &mut self,
        id: u64,
        working_set: usize,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
        request: &ModelRequest,
    ) -> Result<DeviceResources, TensorError> {
        let entry = self.bytes;
        let result = request.run(|signal| {
            let rows = check_outputs(graph, outputs)?;
            check_inputs::<()>(graph, inputs, &[], rows)?;
            if rows == 0 {
                return Ok(None);
            }
            let ir = graph.graph();
            let mut active = HashMap::new();
            let mut aliases = Vec::new();
            let mut unique = vec![None; inputs.len()];
            let mut cache = DeviceCache::default();
            for (slot, &v) in ir.inputs().iter().enumerate() {
                if !ir.is_required(v) || ir.cardinality(v) != Cardinality::Shared {
                    continue;
                }
                let Some(&Some(key)) = keys.get(slot) else {
                    continue;
                };
                let descriptor = inputs[slot].descriptor.clone();
                let identity = (key, descriptor.clone());
                if let Some(&first) = active.get(&identity) {
                    aliases.push((v, ir.inputs()[first]));
                    continue;
                }
                if let Some(w) = self.weights.get(&identity) {
                    cache.weights.insert(
                        slot,
                        Weight {
                            key,
                            descriptor,
                            buffer: w.buffer.clone(),
                            recent: 0,
                        },
                    );
                    cache.bytes += w.bytes;
                }
                unique[slot] = Some(key);
                active.insert(identity, slot);
            }
            signal.check()?;
            // Hits are already part of the working set. Only reserve the
            // difference. Other models' idle bytes remain charged throughout.
            self.trim(
                self.budget
                    .saturating_sub(working_set.saturating_sub(cache.bytes)),
                &active,
            );
            let idle = self.bytes - cache.bytes;
            let mut session = DeviceSession::with_cache(&mut self.device, cache);
            session.shared_aliases = Some(aliases);
            session.query = Some(signal);
            session.execute(graph, inputs, &unique, outputs, self.budget - idle)?;
            let mut stats = session.resources();
            stats.peak_bytes = entry.max(idle + stats.peak_bytes);
            Ok(Some((session.into_cache(), stats)))
        })?;
        let Some((cache, stats)) = result else {
            return Ok(DeviceResources {
                peak_bytes: entry,
                ..Default::default()
            });
        };
        // No fallible device work after this point. Retained hits carry
        // their Arc across release even when this was their only owner.
        self.release(id);
        for (_, weight) in cache.weights {
            self.clock += 1;
            let key = (weight.key, weight.descriptor);
            let allocation = self.weights.entry(key).or_insert_with_key(|k| {
                let bytes = k.1.byte_size(1).expect("validated shared input");
                self.bytes += bytes;
                Allocation {
                    buffer: weight.buffer,
                    owners: HashSet::new(),
                    last: 0,
                    bytes,
                }
            });
            allocation.owners.insert(id);
            allocation.last = self.clock;
        }
        debug_assert!(self.bytes <= self.budget);
        Ok(stats)
    }
}
