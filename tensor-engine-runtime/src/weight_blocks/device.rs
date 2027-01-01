//! A cache owns one source and layout and borrows one device. Only its
//! block number varies, so no global source ID or pointer identity is needed.
use super::*;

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
            weights: self,
            device,
            bank: None,
            slots,
            hand: 0,
        })
    }
}

impl<S: TileIo, D: Device> DeviceWeightBlocks<'_, S, D> {
    /// Use this queue for the consumer of the selected tensors.
    pub fn device(&mut self) -> &mut D {
        self.device
    }
    pub fn cached_bytes(&self) -> usize {
        self.slots.iter().filter(|&&v| v != EMPTY).count() * self.weights.block
    }
    pub fn allocated_bytes(&self) -> usize {
        if self.bank.is_some() {
            self.slots.len() * self.weights.block
        } else {
            0
        }
    }
    /// Release the GPU bank once there are no outstanding readers.
    pub fn clear(&mut self) -> Result<(), TensorError> {
        if self
            .bank
            .as_mut()
            .is_some_and(|b| Arc::get_mut(b).is_none())
        {
            return Err(limit("device weight bank still in use"));
        }
        self.bank = None;
        self.slots.fill(EMPTY);
        self.hand = 0;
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
        let blocks = self.weights.descriptor.shape[0];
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
        self.weights.check_cancel()?;
        let misses = pairs.len();
        if distinct == 0 || distinct > count.min(capacity) || misses > distinct {
            return Err(invalid());
        }
        let block = self.weights.block;
        if misses > staging_budget / block {
            return Err(limit("device misses exceed host staging budget"));
        }
        let mut read_bytes = 0;
        let mut evictions = 0;
        if let Some(&(_, last)) = pairs.last() {
            let mut targets = BTreeSet::new();
            pairs.sort_unstable();
            if pairs.iter().any(|&(id, slot)| {
                id as usize >= blocks || slot as usize >= capacity || !targets.insert(slot)
            }) || pairs.windows(2).any(|w| w[0].0 == w[1].0)
            {
                return Err(invalid());
            }
            if self
                .bank
                .as_mut()
                .is_some_and(|b| Arc::get_mut(b).is_none())
            {
                return Err(limit("device weight bank still in use"));
            }
            let stage = self.weights.load(pairs.iter().map(|p| p.0), (), 0)?;
            read_bytes = stage.read_bytes;
            let data = stage.data().as_slice::<u8>()?;
            let mut fresh = None;
            if cold && misses == capacity {
                let full = self.device.upload(stage.data())?;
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
                    self.weights.check_cancel()?;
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
            self.weights.check_cancel()?;
            if let Some(bank) = fresh {
                self.bank = Some(Arc::new(bank));
            }
            for &(id, slot) in &pairs {
                self.slots[slot as usize] = id;
            }
            self.hand = (last as usize + 1) % capacity;
        }
        let mut descriptor = self.weights.descriptor.clone();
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
