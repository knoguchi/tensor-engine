//! Operations that wait for the GPU, and the memory that they reuse.
use super::{Encoder, SharedBuffer, check_completed, error};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use tensor_engine_core::{ErrorCode, TensorError};

type Command = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// The GPU gets the operations in groups of this size, so that it can start
/// while the CPU encodes the next ones.
const GROUP: usize = 8;

/// Encoded operations. Command buffers keep the buffers they use, and Metal
/// orders the commands that use the same buffer.
pub(super) struct Queue {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    command: Option<Command>,
    encoder: Option<Encoder>,
    /// Operations in `command`.
    encoded: usize,
    committed: Vec<Command>,
    observation: Option<Prefix>,
    spare_flag: Option<SharedBuffer>,
}

impl Queue {
    pub fn new(queue: Retained<ProtocolObject<dyn MTLCommandQueue>>) -> Self {
        Self {
            queue,
            command: None,
            encoder: None,
            encoded: 0,
            committed: Vec::new(),
            observation: None,
            spare_flag: None,
        }
    }

    /// For kernels of this crate. Each sees the results of earlier ones.
    pub fn encoder(&mut self) -> Result<Encoder, TensorError> {
        if self.encoder.is_none() {
            let encoder = self
                .command()?
                .computeCommandEncoder()
                .ok_or_else(|| error(ErrorCode::ResourceExhausted, "no command encoder"))?;
            self.encoder = Some(encoder);
        }
        Ok(self.encoder.clone().expect("open encoder"))
    }

    /// For kernels that create their own encoder.
    pub fn command(&mut self) -> Result<Command, TensorError> {
        self.end_encoding();
        if self.command.is_none() {
            let command = self
                .queue
                .commandBuffer()
                .ok_or_else(|| error(ErrorCode::ResourceExhausted, "no command buffer"))?;
            self.command = Some(command);
        }
        Ok(self.command.clone().expect("open command buffer"))
    }

    /// Call after each operation.
    pub fn submit(&mut self) {
        self.encoded += 1;
        if self.encoded >= GROUP {
            self.commit();
        }
    }

    pub fn has_open_command(&self) -> bool {
        self.command.is_some()
    }

    pub fn is_idle(&self) -> bool {
        self.command.is_none() && self.committed.is_empty()
    }

    /// Waits for all operations, and returns the first error.
    pub fn wait(&mut self) -> Result<(), TensorError> {
        self.wait_with_transfers(None)
    }

    pub fn wait_with_transfers(&mut self, pool: Option<&Pool>) -> Result<(), TensorError> {
        self.commit();
        if let Some(pool) = pool {
            // Give Metal a chance to start before short CPU copies. Never
            // wait for a kernel to finish before starting an independent copy.
            let batch = std::mem::take(&mut pool.memory().transfers);
            batch.drain(|| {
                if let Some(command) = self.committed.first() {
                    command.waitUntilScheduled();
                }
            });
        }
        self.wait_committed()
    }

    pub fn wait_committed(&mut self) -> Result<(), TensorError> {
        // A pressure drain may complete an observation before its reader.
        // Preserve that exact result on the ticket and still drain the tail.
        let prefix = self.complete_observation();
        prefix.and(self.wait_first(self.committed.len()))
    }

    fn complete_observation(&mut self) -> Result<(), TensorError> {
        let Some(prefix) = self.observation.take() else {
            return Ok(());
        };
        let result = self.wait_first(prefix.commands);
        // SAFETY: the prefix is complete and later commands bind a separate flag.
        let checked = unsafe { check_indices(&prefix.flag) };
        self.spare_flag = Some(prefix.flag);
        let result = result.and(checked);
        prefix
            .completion
            .set(result.clone())
            .expect("single observation completion");
        result
    }

    fn wait_first(&mut self, count: usize) -> Result<(), TensorError> {
        let mut prefix = self.committed.drain(..count);
        let Some(tail) = prefix.next_back() else {
            return Ok(());
        };
        // Waiting for the tail lets the queue run without waking the CPU
        // for each group. Inspect every earlier command in submission order
        // to preserve the first error. A failed tail or a delayed status
        // update must never let us recycle buffers still in use.
        wait_for_completion(&tail);
        let mut result = Ok(());
        for command in prefix {
            if command.status() != MTLCommandBufferStatus::Completed {
                wait_for_completion(&command);
                result = result.and(check_completed(&command));
            }
            crate::timeline::gpu(&command);
        }
        crate::timeline::gpu(&tail);
        result.and(check_completed(&tail))
    }

    pub fn commit(&mut self) {
        self.end_encoding();
        self.encoded = 0;
        if let Some(command) = self.command.take() {
            command.commit();
            self.committed.push(command);
        }
    }

    fn end_encoding(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            encoder.endEncoding();
        }
    }
}

fn wait_for_completion(command: &Command) {
    let start = crate::timeline::start();
    command.waitUntilCompleted();
    crate::timeline::copied(start, "wait", 0);
}

impl Drop for Queue {
    fn drop(&mut self) {
        // Metal stops the process if an open encoder is released.
        self.end_encoding();
    }
}

struct Free {
    slot: Option<u64>,
    capacity: usize,
    buffer: SharedBuffer,
    /// `Memory::finished` when it was released.
    released: u64,
}

/// Released buffers. New ones cost page faults on their first use.
#[derive(Default)]
struct Memory {
    // Sorted by capacity, then by release epoch within a size.
    free: Vec<Free>,
    slot_hits: u64,
    limit: Option<usize>,
    stats: tensor_engine_runtime::ResidentPoolStats,
    transfers: crate::transfer::Transfers,
    uploaded: u64,
    downloaded: u64,
    live: usize,
    peak: usize,
    /// How many times the queue has become empty.
    finished: u64,
}

impl Memory {
    // The sorted tail frees the most capacity per eviction. Encoded Metal
    // commands retain their resources even after the pool drops its handle.
    fn make_room(&mut self, bytes: usize) {
        if let Some(limit) = self.limit {
            while self.stats.reserved_bytes > limit.saturating_sub(bytes) {
                let Some(free) = self.free.pop() else { break };
                self.stats.reserved_bytes -= free.capacity;
                self.stats.free_bytes -= free.capacity;
            }
        }
    }

    fn reuse(&mut self, index: usize) -> SharedBuffer {
        let entry = self.free.remove(index);
        self.stats.reuses += 1;
        self.stats.free_bytes -= entry.capacity;
        entry.buffer
    }
}

#[derive(Clone, Default)]
pub(super) struct Pool(Arc<Mutex<Memory>>, bool);

impl Pool {
    pub fn same_queue(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    pub fn schedule(&self, fence: &crate::Readback) {
        self.memory().transfers.submit(fence);
    }
    pub fn enable_trace(&mut self) {
        self.1 = true;
    }
    pub fn set_limit(&self, bytes: Option<usize>) {
        let mut m = self.memory();
        m.limit = bytes;
        m.make_room(0);
    }

    pub fn slot_hits(&self) -> u64 {
        self.memory().slot_hits
    }
    pub fn stats_physical(&self) -> tensor_engine_runtime::ResidentPoolStats {
        self.memory().stats
    }

    pub fn allocate(&self, len: usize, new_capacity: Option<usize>) {
        if new_capacity.is_none() && !self.1 {
            return;
        }
        let mut m = self.memory();
        if let Some(bytes) = new_capacity {
            m.stats.allocations += 1;
            m.stats.reserved_bytes += bytes;
            m.stats.peak_reserved_bytes = m.stats.peak_reserved_bytes.max(m.stats.reserved_bytes);
        }
        if self.1 {
            m.live += len;
            m.peak = m.peak.max(m.live);
        }
    }
    pub fn upload(&self, len: usize) {
        if self.1 {
            self.memory().uploaded += len as u64;
        }
    }
    pub fn download(&self, len: usize) {
        if self.1 {
            self.memory().downloaded += len as u64;
        }
    }
    pub fn stats(&self) -> (u64, u64, usize) {
        let m = self.memory();
        (m.uploaded, m.downloaded, m.peak)
    }

    fn memory(&self) -> MutexGuard<'_, Memory> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The smallest free buffer that fits and wastes at most a quarter. The
    /// GPU may still use it for earlier operations, unless `for_host`.
    pub fn take(&self, bytes: usize, for_host: bool) -> Option<SharedBuffer> {
        self.take_slot(bytes, for_host, None)
    }
    pub fn take_slot(
        &self,
        bytes: usize,
        for_host: bool,
        slot: Option<u64>,
    ) -> Option<SharedBuffer> {
        let mut memory = self.memory();
        let finished = memory.finished;
        let limit = bytes.saturating_add(bytes / 4);
        let free = &mut memory.free;
        let mut index = free.partition_point(|f| f.capacity < bytes);
        while let Some(entry) = free.get(index) {
            if entry.capacity > limit {
                break;
            }
            // GPU operations can reuse the newest buffer, leaving older
            // buffers available for host writes without a queue drain.
            let capacity = entry.capacity;
            let end = index + free[index..].partition_point(|f| f.capacity == capacity);
            if !for_host {
                // Preserve capacity order and the host-write epoch rule.
                // Only idle GPU destinations compete for a prior binding.
                if let Some(key) = slot
                    && let Some(i) = free[index..end].iter().rposition(|f| f.slot == Some(key))
                {
                    memory.slot_hits += 1;
                    return Some(memory.reuse(index + i));
                }
                return Some(memory.reuse(end - 1));
            }
            if entry.released < finished {
                return Some(memory.reuse(index));
            }
            index = end;
        }
        memory.make_room(bytes.max(4));
        None
    }

    /// The GPU has finished all operations.
    pub fn finished(&self) {
        self.memory().finished += 1;
    }

    /// Releases the buffers that no operation has used since the last call.
    /// `since` is `Memory::finished` at that time.
    pub fn trim(&self, since: &mut u64) {
        let mut memory = self.memory();
        if memory.limit.is_none() {
            let mut released = 0;
            memory.free.retain(|free| {
                if free.released >= *since {
                    return true;
                }
                released += free.capacity;
                false
            });
            memory.stats.reserved_bytes -= released;
            memory.stats.free_bytes -= released;
        }
        *since = memory.finished;
    }
}

/// A Metal allocation owned by the runtime for one graph value.
pub struct GraphBuffer {
    pub(super) slot: Option<u64>,
    pub(super) packed: Option<Box<std::sync::OnceLock<super::packed::Weight>>>,
    pub(super) identity: tensor_engine_runtime::StorageIdentity,
    pub(super) buffer: SharedBuffer,
    /// Bytes of the value. The allocation can be longer.
    pub(super) len: usize,
    pub(super) pool: Pool,
    // Only the root owns a pool entry. Siblings can outlive one another.
    pub(super) owner: Option<Arc<GraphBuffer>>,
}

impl Drop for GraphBuffer {
    fn drop(&mut self) {
        if self.owner.is_some() {
            return;
        }
        let mut memory = self.pool.memory();
        if self.pool.1 {
            memory.live -= self.len;
        }
        let released = memory.finished;
        let capacity = self.buffer.length();
        if memory
            .limit
            .is_some_and(|limit| memory.stats.reserved_bytes > limit)
        {
            memory.stats.reserved_bytes -= capacity;
            return;
        }
        memory.stats.free_bytes += capacity;
        let index = memory.free.partition_point(|f| f.capacity <= capacity);
        memory.free.insert(
            index,
            Free {
                slot: self.slot,
                capacity,
                buffer: self.buffer.clone(),
                released,
            },
        );
    }
}

// Exactly one producer prefix can be outstanding. Its commands remain
// queue-owned, so abandoning the ticket cannot hide errors at finish().
type Completion = Arc<OnceLock<Result<(), TensorError>>>;

struct Prefix {
    commands: usize,
    flag: SharedBuffer,
    completion: Completion,
}

/// A committed prefix and the immutable logical value to read at completion.
#[must_use]
pub struct Observation {
    source: Arc<GraphBuffer>,
    completion: Completion,
}

// SAFETY: all commands referencing this flag must have completed.
pub(super) unsafe fn check_indices(flag: &SharedBuffer) -> Result<(), TensorError> {
    // SAFETY: a dedicated, aligned u32 in shared storage, now exclusively host-owned.
    if unsafe { flag.contents().cast::<u32>().replace(0) } != 0 {
        return Err(error(
            ErrorCode::IndexOutOfRange,
            "index is out of range on the device",
        ));
    }
    Ok(())
}

impl tensor_engine_runtime::ObservationDevice for super::Device {
    type Observation = Observation;

    fn stage_observation(&mut self, buffer: &Arc<GraphBuffer>) -> Result<Observation, TensorError> {
        if !self.pool.same_queue(&buffer.pool) {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "observation belongs to another Metal queue",
            ));
        }
        let mut q = self.pending.borrow_mut();
        if let Some(prefix) = &q.observation {
            if Arc::strong_count(&prefix.completion) > 1 {
                return Err(error(ErrorCode::InvalidGraph, "pending Metal observation"));
            }
            // A caller dropped a ticket without finishing the queue.
            q.complete_observation()?;
        }
        let ticket = Observation {
            source: buffer.clone(),
            completion: Arc::default(),
        };
        q.commit();
        if q.is_idle() {
            ticket.completion.set(Ok(())).expect("new ticket");
        } else {
            let spare = match q.spare_flag.take() {
                Some(flag) => flag,
                None => self.empty_buffer(4)?,
            };
            q.observation = Some(Prefix {
                commands: q.committed.len(),
                flag: std::mem::replace(&mut self.invalid_index, spare),
                completion: ticket.completion.clone(),
            });
        }
        Ok(ticket)
    }

    fn read_observation(&mut self, ticket: Observation) -> Result<Vec<u8>, TensorError> {
        if !self.pool.same_queue(&ticket.source.pool) {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "observation belongs to another Metal queue",
            ));
        }
        let q = self.pending.get_mut();
        // Run speculative work during the host read and validation. A commit
        // can also happen automatically every GROUP operations, so the last
        // committed command is not necessarily the one we must wait for.
        q.commit();
        if ticket.completion.get().is_none() {
            let result = q.complete_observation();
            if q.is_idle() {
                self.pool.finished();
            }
            result?;
        }
        ticket
            .completion
            .get()
            .ok_or_else(|| error(ErrorCode::Internal, "missing Metal observation completion"))?
            .clone()?;
        let mut bytes = vec![0; ticket.source.len];
        // SAFETY: the prefix succeeded. The ticket's Arc pins the allocation
        // and forces copy-on-write for any updates submitted after staging.
        unsafe {
            ticket.source.read_completed(&mut bytes)?;
        }
        Ok(bytes)
    }
}
