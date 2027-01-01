//! Selective host checks inside a cancellable resident chain.
use super::{Device, ResidentChain, ResidentStorage};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tensor_engine_core::{ErrorCode, TensorError};

/// A read of an immutable buffer at a particular position in a device queue.
/// Implementations must keep the snapshot valid through later submissions,
/// including pressure-driven drains. Dropping a ticket must always be safe.
pub trait ObservationDevice: Device {
    type Observation;
    /// Seal the producer prefix. Surface any shared validation errors before
    /// later commands can overwrite them.
    fn stage_observation(
        &mut self,
        buffer: &Arc<Self::Buffer>,
    ) -> Result<Self::Observation, TensorError>;
    /// Wait for the producer prefix and return the selected logical bytes.
    fn read_observation(&mut self, ticket: Self::Observation) -> Result<Vec<u8>, TensorError>;

    /// Allow validation directly on a completed staging buffer when available.
    fn inspect_observation<T>(
        &mut self,
        ticket: Self::Observation,
        inspect: impl FnOnce(&[u8]) -> Result<T, TensorError>,
    ) -> Result<T, TensorError> {
        inspect(&self.read_observation(ticket)?)
    }
}

impl<D: Device> ResidentChain<'_, D> {
    pub(super) fn check_request(&self) -> Result<(), TensorError> {
        self.signal.check()?;
        match &self.failed {
            Some(err) => Err(err.clone()),
            None => Ok(()),
        }
    }

    // A failed observation aborts publication even if the caller catches its
    // error. The enclosing run_cancellable still drains all outstanding work.
    pub(super) fn record_failure<T>(
        &mut self,
        result: Result<T, TensorError>,
    ) -> Result<T, TensorError> {
        result.inspect_err(|err| {
            self.failed.get_or_insert_with(|| err.clone());
        })
    }

    fn begin_check(&mut self) -> Result<(), TensorError> {
        self.check_request()?;
        if self.observing {
            return self.record_failure(Err(TensorError::new(
                ErrorCode::InvalidGraph,
                "an observation is already pending on this chain",
            )));
        }
        self.observing = true;
        Ok(())
    }

    /// Drain the queue and read the selected buffer before submitting more work.
    /// Returns time spent waiting and copying, excluding the validation callback.
    pub fn observe_sync(
        &mut self,
        buffer: &Arc<D::Buffer>,
        validate: impl FnOnce(&[u8]) -> Result<(), TensorError>,
    ) -> Result<Duration, TensorError>
    where
        D::Buffer: ResidentStorage,
    {
        self.begin_check()?;
        let result = (|| {
            let mut data = vec![0; buffer.logical_bytes()];
            let start = Instant::now();
            self.pipeline.finish()?;
            self.pipeline.device.download(buffer, &mut data)?;
            let waited = start.elapsed();
            self.check_request()?;
            validate(&data)?;
            self.check_request()?;
            Ok(waited)
        })();
        self.observing = false;
        self.record_failure(result)
    }
}

impl<D: ObservationDevice> ResidentChain<'_, D>
where
    D::Buffer: ResidentStorage,
{
    /// Start a read, submit independent or speculative work, then check the
    /// snapshot. The duration includes staging and blocking readback, excluding
    /// speculative submission and validation. Only one check may be outstanding.
    ///
    /// Return handles from `speculate` rather than publishing them as side
    /// effects. Validation failure aborts the request. Keep immutable inputs
    /// outside the request and use a fresh request for a retry.
    pub fn observe<T>(
        &mut self,
        buffer: &Arc<D::Buffer>,
        speculate: impl FnOnce(&mut Self) -> Result<T, TensorError>,
        validate: impl FnOnce(&[u8]) -> Result<(), TensorError>,
    ) -> Result<(T, Duration), TensorError> {
        self.begin_check()?;
        let result = (|| {
            let start = Instant::now();
            let ticket = self.pipeline.device.stage_observation(buffer)?;
            let stage = start.elapsed();
            self.check_request()?;
            let value = speculate(self)?;
            self.check_request()?;
            let start = Instant::now();
            let elapsed = self.pipeline.device.inspect_observation(ticket, |bytes| {
                let elapsed = stage + start.elapsed();
                self.signal.check()?;
                if bytes.len() != buffer.logical_bytes() {
                    return Err(TensorError::new(
                        ErrorCode::InvalidBuffer,
                        "invalid observation size",
                    ));
                }
                validate(bytes)?;
                Ok(elapsed)
            })?;
            self.check_request()?;
            Ok((value, elapsed))
        })();
        self.observing = false;
        self.record_failure(result)
    }
}
