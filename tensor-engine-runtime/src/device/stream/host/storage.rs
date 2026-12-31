//! Read shared weights by physical range. Keep the result private until
//! every K panel for this row batch has completed.
use super::*;
use crate::{
    DeviceOp, Operand,
    tiles::{Contraction, Weights},
};

impl Run<'_> {
    pub(super) fn product<D: Device>(
        &mut self,
        s: &mut DeviceSession<'_, D>,
        g: &ResolvedGraph<'_>,
        rows: usize,
    ) -> Result<bool, TensorError> {
        let ir = g.graph();
        let [id] = *ir.outputs() else {
            return Ok(false);
        };
        let node = g.node(id);
        let Node::MatMul { lhs, rhs } = *node else {
            return Ok(false);
        };
        let (Node::Input { index: x }, Node::Input { index: w }) = (g.node(lhs), g.node(rhs))
        else {
            return Ok(false);
        };
        if ir.cardinality(lhs) != Cardinality::PerRow || ir.cardinality(rhs) != Cardinality::Shared
        {
            return Ok(false);
        }
        let operands = [lhs, rhs].map(|v| Operand {
            descriptor: g.descriptor(v).unwrap(),
            offset: 0,
            is_constant: v == rhs,
            is_converted: false,
        });
        let output = g.descriptor(id).unwrap();
        let device = self.gpu.saturating_sub(s.cached_bytes());
        // Bound the activation batch, unpublished result, packed left
        // panel, weight staging and download scratch together. The latter
        // three fit in the device plan plus alignment of the staging block.
        let plan = std::iter::successors(Some(rows), |&r| (r > 1).then_some(r.div_ceil(2)))
            .find_map(|r| {
                let input = aligned(operands[0].descriptor.byte_size(r).ok()?).ok()?;
                let result = aligned(output.byte_size(r).ok()?).ok()?;
                let fixed = input.checked_add(result)?;
                let limit = device.min(self.host.checked_sub(fixed)?.checked_sub(7)?);
                let op = DeviceOp {
                    id,
                    node,
                    operands: &operands,
                    output,
                    rows: r,
                };
                let plan = Contraction::plan(s.device, &op, limit, true)?;
                Some((r, plan, limit, fixed))
            });
        let Some((batch, plan, limit, fixed)) = plan else {
            return Ok(false);
        };
        self.stats.device.tile_rows = batch;
        for row in (0..rows).step_by(batch) {
            self.check()?;
            let r = batch.min(rows - row);
            let op = DeviceOp {
                id,
                node,
                operands: &operands,
                output,
                rows: r,
            };
            let tail;
            let current = if r == batch {
                &plan
            } else {
                tail = Contraction::plan(s.device, &op, limit, true).ok_or_else(capacity)?;
                &tail
            };
            let (bytes, tiles, depth) = current.storage_shape();
            let xlen = operands[0].descriptor.byte_size(r)?;
            let ylen = output.byte_size(r)?;
            let mut input = Block::new(xlen)?;
            let mut result = Block::new(ylen)?;
            let mut stage = Block::new(bytes)?;
            self.io.read(
                *x,
                row * self.original[*x].0,
                input.dst(xlen).overwrite_bytes()?,
            )?;
            self.stats.read_bytes = add(self.stats.read_bytes, xlen)?;
            self.check()?;
            let mut read = |offset: usize, dst: &mut [u8]| {
                self.check()?;
                self.io.read(*w, offset, dst)?;
                self.stats.read_bytes = add(self.stats.read_bytes, dst.len())?;
                self.check()
            };
            let mut buffer = stage.dst(bytes);
            let source = Weights::Storage {
                staging: buffer.overwrite_bytes()?,
                read: &mut read,
            };
            let run = current.run(
                s.device,
                &op,
                input.view(xlen),
                source,
                result.dst(ylen).overwrite_bytes()?,
                false,
            );
            let drained = s.device.finish();
            let (up, down, peak, _) = run?;
            drained?;
            let stats = &mut self.stats.device;
            stats.uploaded_bytes = add(stats.uploaded_bytes, up)?;
            stats.downloaded_bytes = add(stats.downloaded_bytes, down)?;
            stats.peak_bytes = stats.peak_bytes.max(peak + s.cached_bytes());
            stats.tiles = add(stats.tiles, tiles)?;
            stats.tile_extent = stats.tile_extent.max(Some(depth));
            self.stats.host_reserved_peak = self.stats.host_reserved_peak.max(fixed + peak + 7);
            self.emit(0, row * output.byte_size(1)?, result.view(ylen).as_slice()?)?;
        }
        self.check()?;
        Ok(true)
    }
}
