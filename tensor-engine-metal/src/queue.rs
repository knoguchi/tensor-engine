//! Operations that wait for the GPU, and the memory that they reuse.
use super::{Encoder, SharedBuffer, check_completed, error};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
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
}

impl Queue {
    pub fn new(queue: Retained<ProtocolObject<dyn MTLCommandQueue>>) -> Self {
        Self {
            queue,
            command: None,
            encoder: None,
            encoded: 0,
            committed: Vec::new(),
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
            if !batch.is_empty() {
                if let Some(command) = self.committed.first() {
                    command.waitUntilScheduled();
                }
                batch.drain();
            }
        }
        self.wait_committed()
    }

    pub fn wait_committed(&mut self) -> Result<(), TensorError> {
        let mut result = Ok(());
        for command in self.committed.drain(..) {
            let start = crate::timeline::start();
            command.waitUntilCompleted();
            crate::timeline::copied(start, "wait", 0);
            crate::timeline::gpu(&command);
            result = result.and(check_completed(&command));
        }
        result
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

impl Drop for Queue {
    fn drop(&mut self) {
        // Metal stops the process if an open encoder is released.
        self.end_encoding();
    }
}

struct Free {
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
    transfers: crate::transfer::Transfers,
    uploaded: u64,
    downloaded: u64,
    live: usize,
    peak: usize,
    /// How many times the queue has become empty.
    finished: u64,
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
    pub fn allocate(&self, len: usize) {
        if self.1 {
            let mut m = self.memory();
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
        let mut memory = self.memory();
        let finished = memory.finished;
        let limit = bytes.saturating_add(bytes / 4);
        let free = &mut memory.free;
        let mut index = free.partition_point(|f| f.capacity < bytes);
        while let Some(entry) = free.get(index) {
            if entry.capacity > limit {
                return None;
            }
            // GPU operations can reuse the newest buffer, leaving older
            // buffers available for host writes without a queue drain.
            let capacity = entry.capacity;
            let end = index + free[index..].partition_point(|f| f.capacity == capacity);
            if !for_host {
                return Some(free.remove(end - 1).buffer);
            }
            if entry.released < finished {
                return Some(free.remove(index).buffer);
            }
            index = end;
        }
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
        memory.free.retain(|free| free.released >= *since);
        *since = memory.finished;
    }
}

/// A Metal allocation owned by the runtime for one graph value.
pub struct GraphBuffer {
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
        let index = memory.free.partition_point(|f| f.capacity <= capacity);
        memory.free.insert(
            index,
            Free {
                capacity,
                buffer: self.buffer.clone(),
                released,
            },
        );
    }
}
