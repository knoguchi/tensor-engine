//! Snapshot a graph value before speculative work on the same stream.
use super::{Device, ErrorCode, GraphBuffer, PinnedHostSlice, TensorError, driver_error, error};
use std::sync::Arc;

// Unlike synchronous readback, an async transfer needs its full destination
// pinned. Retain at most one idle observation slot, bounded per device.
const MAX_RETAINED_OBSERVATION: usize = 16 << 20;

enum Snapshot {
    Copy(Arc<PinnedHostSlice<u8>>),
    Empty(super::CudaEvent),
}

/// A staged observation holds the source until the independent copy finishes.
pub struct Observation {
    snapshot: Option<Snapshot>,
    source: Arc<GraphBuffer>,
}

impl Drop for Observation {
    fn drop(&mut self) {
        // Cancellation can leave the pinned slot owned by the pool. Fence
        // the DMA here before GraphBuffer::drop can recycle the source.
        if let Some(Snapshot::Copy(slot)) = &self.snapshot {
            let ctx = self.source.words.stream().context();
            ctx.record_err(slot.as_ptr().map(|_| ()));
        }
    }
}

impl tensor_engine_runtime::ObservationDevice for Device {
    type Observation = Observation;

    fn stage_observation(&mut self, buffer: &Arc<GraphBuffer>) -> Result<Observation, TensorError> {
        if !buffer.is_on(self) {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "observation belongs to another CUDA stream",
            ));
        }
        if self.recording.is_some() {
            return Err(error(
                ErrorCode::InvalidGraph,
                "cannot observe during CUDA graph capture",
            ));
        }
        // Checked kernels share a device status word. Resolve any earlier
        // error before a speculative suffix can also write that word.
        if self.check_status {
            self.finish_graph_step()?;
        }
        let len = buffer.bytes;
        let snapshot = if len == 0 {
            Snapshot::Empty(
                self.stream
                    .record_event(None)
                    .map_err(|e| driver_error("record empty observation", &e))?,
            )
        } else {
            // Reserve space for one required observation alongside any
            // live opportunistic prefetches. Evict unused slots as needed.
            let pool = &mut self.graph_prefetch;
            let live: usize = pool
                .slots
                .iter()
                .filter(|s| Arc::strong_count(s) > 1)
                .map(|s| s.len())
                .sum();
            let slot = pool
                .queue(buffer, live.saturating_add(len))?
                .ok_or_else(|| {
                    error(
                        ErrorCode::ResourceExhausted,
                        "cannot stage CUDA observation",
                    )
                })?;
            if len > MAX_RETAINED_OBSERVATION {
                pool.slots.retain(|s| !Arc::ptr_eq(s, &slot));
            }
            Snapshot::Copy(slot)
        };
        Ok(Observation {
            snapshot: Some(snapshot),
            source: buffer.clone(),
        })
    }

    fn read_observation(&mut self, ticket: Observation) -> Result<Vec<u8>, TensorError> {
        self.inspect_observation(ticket, |bytes| Ok(bytes.to_vec()))
    }

    fn inspect_observation<T>(
        &mut self,
        mut ticket: Observation,
        inspect: impl FnOnce(&[u8]) -> Result<T, TensorError>,
    ) -> Result<T, TensorError> {
        if !ticket.source.is_on(self) {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "observation belongs to another CUDA stream",
            ));
        }
        // Wait for the prefix only. Speculative errors and host upload
        // lifetimes remain the responsibility of the next checked drain.
        let data = match ticket.snapshot.as_ref().unwrap() {
            Snapshot::Copy(slot) => slot
                .as_slice()
                .map_err(|e| driver_error("wait for observation", &e))?,
            Snapshot::Empty(event) => {
                event
                    .synchronize()
                    .map_err(|e| driver_error("wait for empty observation", &e))?;
                &[]
            }
        };
        let result = inspect(data);
        ticket.snapshot = None;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor_engine_core::BufferView;
    use tensor_engine_runtime::{Device as Backend, ObservationDevice};

    fn input(device: &mut Device, values: &[u8]) -> Arc<GraphBuffer> {
        Arc::new(Backend::upload(device, BufferView::from_slice(values)).unwrap())
    }

    #[test]
    #[ignore = "CUDA hardware"]
    fn observation_release_and_retry() {
        let mut device = Device::new().unwrap();
        let mut other = Device::new().unwrap();
        let bytes = [1u8, 2, 3];
        let source = input(&mut device, &bytes);
        assert!(other.stage_observation(&source).is_err());
        let ticket = device.stage_observation(&source).unwrap();
        assert_eq!(
            other.read_observation(ticket).unwrap_err().code(),
            ErrorCode::InvalidBuffer
        );
        let ticket = device.stage_observation(&source).unwrap();
        drop(ticket);
        assert_eq!(Arc::strong_count(&source), 1);
        let ticket = device.stage_observation(&source).unwrap();
        drop(source);
        assert_eq!(device.read_observation(ticket).unwrap(), bytes);
        assert_eq!(device.graph_prefetch.slots.len(), 1);

        // A shorter prefetch must never copy the old destination length.
        let mut smaller = Arc::into_inner(input(&mut device, &[5u8])).unwrap();
        assert!(device.prefetch(&mut smaller, 16).unwrap());
        assert_eq!(smaller.pending.as_ref().unwrap().len(), 1);
        let mut out = [0u8];
        device.download(&smaller, &mut out).unwrap();
        assert_eq!(out, [5]);
        let empty = input(&mut device, &[]);
        let ticket = device.stage_observation(&empty).unwrap();
        assert!(device.read_observation(ticket).unwrap().is_empty());
    }

    #[test]
    #[ignore = "CUDA hardware"]
    fn observation_separates_prefix_and_suffix_status() {
        let mut device = Device::new().unwrap();
        let source = input(&mut device, &[7u8]);
        // Emulate a checked index kernel setting the shared status word.
        let flag_error = |d: &mut Device| {
            d.stream.memcpy_htod(&[1u32][..], &mut d.status).unwrap();
            d.check_status = true;
        };
        flag_error(&mut device);
        assert!(
            matches!(device.stage_observation(&source), Err(e) if e.code() == ErrorCode::IndexOutOfRange)
        );
        let ticket = device.stage_observation(&source).unwrap();
        flag_error(&mut device);
        assert_eq!(device.read_observation(ticket).unwrap(), [7]);
        assert_eq!(
            device.finish().unwrap_err().code(),
            ErrorCode::IndexOutOfRange
        );
        device.finish().unwrap();
    }
}
