//! Validated geometry for replacing one slice in every logical row.
use super::{Device, ResidentPipeline};
use crate::{DeviceResources, ModelRequest};
use std::sync::Arc;
use tensor_engine_core::{
    ErrorCode, TensorDescriptor, TensorError,
    memory::{Space, hold},
};

/// A dense patch has the same dimensions as the target except on one axis.
/// The patch extent determines the number of elements replaced on that axis.
#[derive(Clone, Copy, Debug)]
pub struct SliceUpdate {
    bytes: usize,
    patch: usize,
    stride: usize,
    offset: usize,
    width: usize,
}

impl SliceUpdate {
    pub fn new(
        target: &TensorDescriptor,
        patch: &TensorDescriptor,
        rows: usize,
        axis: usize,
        start: usize,
    ) -> Result<Self, TensorError> {
        if target.plain().is_none() || patch.plain().is_none() {
            return Err(TensorError::new(
                ErrorCode::UnsupportedDType,
                "slice updates require plain storage",
            ));
        }
        if target.dtype != patch.dtype {
            return Err(TensorError::new(
                ErrorCode::DTypeMismatch,
                "slice update type mismatch",
            ));
        }
        if axis >= target.rank()
            || target.rank() != patch.rank()
            || target
                .shape
                .iter()
                .zip(&patch.shape)
                .enumerate()
                .any(|(i, (a, b))| i != axis && a != b)
        {
            return Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                "slice update shape mismatch",
            ));
        }
        let extent = target.shape[axis];
        let len = patch.shape[axis];
        if start > extent || len > extent - start {
            return Err(TensorError::new(
                ErrorCode::IndexOutOfRange,
                "slice update exceeds axis",
            ));
        }
        let bytes = target.byte_size(rows)?;
        let patch = patch.byte_size(rows)?;
        // A nonempty target's checked size bounds every subproduct.
        let inner = if bytes == 0 {
            0
        } else {
            target.shape[axis + 1..].iter().product::<usize>() * target.block().1
        };
        Ok(Self {
            bytes,
            patch,
            stride: extent * inner,
            offset: start * inner,
            width: len * inner,
        })
    }

    pub fn target_bytes(self) -> usize {
        self.bytes
    }
    pub fn patch_bytes(self) -> usize {
        self.patch
    }

    /// Return count, pitch, start, width, bytes per lane and in-place flag.
    /// A shared update writes the complete result in one pass.
    pub fn dispatch(self, in_place: bool, available: usize) -> Result<[u32; 6], TensorError> {
        if !in_place && self.bytes > available {
            return Err(TensorError::new(
                ErrorCode::ResourceExhausted,
                "shared slice update exceeds available memory",
            ));
        }
        let unit = if (self.offset | self.width | self.stride).is_multiple_of(4) {
            4
        } else {
            1
        };
        let lanes = self.bytes / unit;
        if lanes > u32::MAX as usize {
            return Err(TensorError::new(
                ErrorCode::SizeOverflow,
                "slice update exceeds device index range",
            ));
        }
        Ok([
            if in_place { self.patch / unit } else { lanes } as u32,
            (self.stride / unit) as u32,
            (self.offset / unit) as u32,
            (self.width / unit) as u32,
            unit as u32,
            in_place as u32,
        ])
    }
}

impl<D: Device> ResidentPipeline<D> {
    /// Replace a slice on the pipeline queue. An exclusive allocation can
    /// be updated in place. Shared buffers and views keep their old contents.
    /// As with submit, discard unpublished results on a deferred device error.
    pub fn update_slice(
        &mut self,
        target: &mut Arc<D::Buffer>,
        patch: &Arc<D::Buffer>,
        update: SliceUpdate,
    ) -> Result<DeviceResources, TensorError> {
        let queued = self.device.supports_resident_queue();
        let mut base = 0;
        let available = if let Some(m) = &mut self.ledger {
            m.track(target, false);
            m.track(patch, false);
            let copy = m.is_view(target) || Arc::get_mut(target).is_none();
            base = self.reserve(
                None,
                if copy && update.patch > 0 {
                    update.bytes
                } else {
                    0
                },
            )?;
            let m = self.ledger.as_mut().unwrap();
            m.track(target, queued);
            m.track(patch, queued);
            m.budget - base
        } else {
            self.weights.available()
        };
        let result = self.device.enqueue_update(target, patch, update, available);
        self.pending |= queued;
        let result = if self.pending && result.is_ok() {
            result
        } else {
            let finished = self.device.finish();
            self.pending = false;
            if let Some(m) = &mut self.ledger {
                m.collect(true);
            }
            result.and_then(|v| finished.map(|_| v))
        };
        let replacement = result.inspect_err(|_| self.weights.clear())?;
        let mut stats = DeviceResources::default();
        if let Some(buffer) = replacement {
            let _live = hold(Space::Device, update.bytes);
            stats.peak_bytes = update.bytes;
            *target = Arc::new(buffer);
        }
        if let Some(m) = &mut self.ledger {
            m.track(target, queued);
            stats.peak_bytes += base;
            m.peak = m.peak.max(stats.peak_bytes);
        }
        Ok(stats)
    }

    /// Stage into private storage and publish only if completion wins the
    /// cancellation race. Retry with a fresh request and the original target.
    pub fn update_slice_cancellable(
        &mut self,
        target: &mut Arc<D::Buffer>,
        patch: &Arc<D::Buffer>,
        update: SliceUpdate,
        request: &ModelRequest,
    ) -> Result<DeviceResources, TensorError> {
        let mut staged = target.clone();
        let stats = request.run(|signal| {
            signal.check()?;
            let stats = self.update_slice(&mut staged, patch, update)?;
            self.finish()?;
            Ok(stats)
        })?;
        *target = staged;
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeviceOp, EvictionPolicy};
    use tensor_engine_core::{BufferView, DType};

    #[test]
    fn validate_before_dispatch() {
        let f = |s: [usize; 2]| TensorDescriptor::new(DType::Float64, s);
        let t = f([3, 5]);
        for (p, axis, start) in [
            (f([2, 2]), 1, 0),
            (f([3, 2]), 1, 4),
            (f([3, 2]), 2, 0),
            (f([3, 2]), 1, usize::MAX),
            (TensorDescriptor::new(DType::UInt64, [3, 2]), 1, 1),
        ] {
            assert!(SliceUpdate::new(&t, &p, 2, axis, start).is_err());
        }
        assert!(SliceUpdate::new(&t, &f([3, 2]), usize::MAX, 1, 0).is_err());
        assert_eq!(
            SliceUpdate::new(&t, &f([3, 0]), 2, 1, 5)
                .unwrap()
                .patch_bytes(),
            0
        );
        let u = SliceUpdate::new(&t, &f([3, 2]), 2, 1, 2).unwrap();
        assert_eq!(u.dispatch(true, 0).unwrap(), [24, 10, 4, 4, 4, 1]);
        assert_eq!(u.dispatch(false, 240).unwrap(), [60, 10, 4, 4, 4, 0]);
    }

    // Cancel deterministically after producing the staged value and
    // before the pipeline is allowed to publish it.
    struct CancelOnFinish(Arc<ModelRequest>);
    impl Device for CancelOnFinish {
        type Buffer = u32;
        fn workspace(&self, _: &DeviceOp<'_>) -> Option<usize> {
            None
        }
        fn upload(&mut self, _: BufferView<'_>) -> Result<u32, TensorError> {
            unreachable!()
        }
        fn download(&mut self, _: &u32, _: &mut [u8]) -> Result<(), TensorError> {
            unreachable!()
        }
        fn compute(&mut self, _: &DeviceOp<'_>, _: &[&u32]) -> Result<u32, TensorError> {
            unreachable!()
        }
        fn enqueue_update(
            &mut self,
            t: &mut Arc<u32>,
            p: &u32,
            _: SliceUpdate,
            _: usize,
        ) -> Result<Option<u32>, TensorError> {
            assert!(Arc::get_mut(t).is_none());
            Ok(Some(*p))
        }
        fn finish(&mut self) -> Result<(), TensorError> {
            assert!(self.0.cancel());
            Ok(())
        }
    }
    #[test]
    fn cancellation_discards_queued_replacement() {
        let req = Arc::new(ModelRequest::default());
        let mut pipe =
            ResidentPipeline::new(CancelOnFinish(req.clone()), 4, EvictionPolicy::Lru, 0);
        let d = TensorDescriptor::new(DType::UInt32, [1]);
        let u = SliceUpdate::new(&d, &d, 1, 0, 0).unwrap();
        let mut t = Arc::new(17);
        assert_eq!(
            pipe.update_slice_cancellable(&mut t, &Arc::new(42), u, &req)
                .unwrap_err()
                .code(),
            ErrorCode::Cancelled
        );
        assert_eq!(*t, 17);
    }
}
