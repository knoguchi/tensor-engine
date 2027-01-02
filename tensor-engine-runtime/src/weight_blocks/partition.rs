//! Partition by distinct rank, not by consecutive input rows.
use super::*;

/// Independent byte limits. Inputs, final output and the consumer's private
/// workspace are separate. No full-size weight allocation is required.
#[derive(Clone, Copy, Debug)]
pub struct PartitionBudget {
    pub device_weights: usize,
    pub host_staging: usize,
    pub device_workspace: usize,
}

/// One dense subproblem. Indices address the compact bank. The consumer
/// must preserve this partition's row order and release its inputs.
pub struct WeightPartition<B> {
    pub rows: usize,
    pub features: Arc<B>,
    pub bank: Arc<B>,
    pub indices: Arc<B>,
    pub descriptor: TensorDescriptor,
}

#[derive(Default, Debug)]
pub struct PartitionStats {
    pub partitions: usize,
    pub distinct: usize,
    pub read_bytes: usize,
    pub weight_upload_bytes: usize,
    pub index_download_bytes: usize,
    /// Maximum temporary payload excluding weights and final output.
    pub workspace_peak_bytes: usize,
    /// Live logical payload including original features, IDs, output and
    /// selected weights. Consumer-private scratch is additional.
    pub device_peak_bytes: usize,
}

fn limit() -> TensorError {
    TensorError::new(
        ErrorCode::ResourceExhausted,
        "selection exceeds partition budget",
    )
}
fn bad() -> TensorError {
    TensorError::new(ErrorCode::InvalidBuffer, "invalid partition row layout")
}
fn sum(parts: &[usize]) -> Result<usize, TensorError> {
    parts
        .iter()
        .try_fold(0usize, |a, &b| a.checked_add(b).ok_or_else(limit))
}

impl<S: TileIo> WeightBlocks<S> {
    /// Compute one fixed-width output per resident ID, with a bounded bank.
    /// The callback is a row-independent product. It returns one dense device
    /// buffer, with no host round trip. Only complete output is published.
    #[allow(clippy::too_many_arguments)]
    pub fn partition_resident<D: Device>(
        &mut self,
        device: &mut D,
        features: Arc<D::Buffer>,
        ids: &D::Buffer,
        rows: usize,
        output_row_bytes: usize,
        budget: PartitionBudget,
        consume: impl FnMut(&mut D, WeightPartition<D::Buffer>) -> Result<Arc<D::Buffer>, TensorError>,
    ) -> Result<(Arc<D::Buffer>, PartitionStats), TensorError> {
        self.run_partition(
            device,
            features,
            ids,
            rows,
            output_row_bytes,
            budget,
            None,
            None,
            consume,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_partition<D: Device>(
        &mut self,
        device: &mut D,
        features: Arc<D::Buffer>,
        ids: &D::Buffer,
        rows: usize,
        output_row_bytes: usize,
        budget: PartitionBudget,
        prepared: Option<(Vec<u32>, D::Buffer, usize)>,
        mut regenerate: Option<&mut super::BlockGenerator<'_>>,
        mut consume: impl FnMut(
            &mut D,
            WeightPartition<D::Buffer>,
        ) -> Result<Arc<D::Buffer>, TensorError>,
    ) -> Result<(Arc<D::Buffer>, PartitionStats), TensorError> {
        let capacity = budget.device_weights.min(budget.host_staging) / self.block;
        if capacity == 0 {
            return Err(limit());
        }
        let input = device.selection_bytes(&features).ok_or_else(bad)?;
        let ranks_bytes = rows.checked_mul(4).ok_or_else(bad)?;
        if rows == 0
            || input == 0
            || !input.is_multiple_of(ranks_bytes)
            || output_row_bytes == 0
            || !output_row_bytes.is_multiple_of(4)
            || device.selection_bytes(ids) != Some(ranks_bytes)
        {
            return Err(bad());
        }
        let output_bytes = rows.checked_mul(output_row_bytes).ok_or_else(bad)?;
        let base = sum(&[input, ranks_bytes])?;
        let (unique, ranks, scratch) = match prepared {
            Some(plan) => plan,
            None => self.compact(device, ids, rows, budget.device_workspace)?,
        };
        let mut stats = PartitionStats {
            distinct: unique.len(),
            index_download_bytes: 4 * (unique.len() + 1),
            workspace_peak_bytes: scratch,
            device_peak_bytes: sum(&[base, scratch])?,
            ..Default::default()
        };
        let split = unique.len() > capacity;
        // All but one distinct ID may have one row each. Bound the largest
        // possible group before allocating even when the distribution is skewed.
        let feature_width = input / rows;
        let workspace = |n: usize| -> Result<usize, TensorError> {
            let packed = sum(&[ranks_bytes, n * feature_width, n * 8])?;
            sum(&[packed, (ranks_bytes + 4).max(n * output_row_bytes)])
        };
        let mut output = if split {
            if workspace(rows - unique.len() + capacity)? > budget.device_workspace {
                return Err(limit());
            }
            Some(device.weight_bank(output_bytes)?)
        } else {
            None
        };
        let ranks = Arc::new(ranks);
        let mut processed = 0;
        let mut offset = 0;
        for keys in unique.chunks(capacity) {
            self.check_cancel()?;
            let end = offset + keys.len();
            let (n, x, indices, positions) = if split {
                let (n, x, local, positions) =
                    device.pack_rows(&features, &ranks, rows, offset as u32..end as u32)?;
                if n < keys.len()
                    || n > rows - processed
                    || device.selection_bytes(&x) != Some(n * feature_width)
                    || device.selection_bytes(&local) != Some(n * 4)
                    || device.selection_bytes(&positions) != Some(n * 4)
                {
                    return Err(bad());
                }
                stats.index_download_bytes += 4;
                stats.workspace_peak_bytes = stats.workspace_peak_bytes.max(workspace(n)?);
                let pack = sum(&[
                    base,
                    output_bytes,
                    ranks_bytes,
                    n * feature_width,
                    n * 8,
                    ranks_bytes,
                    4,
                ])?;
                stats.device_peak_bytes = stats.device_peak_bytes.max(pack);
                (n, Arc::new(x), Arc::new(local), Some(positions))
            } else {
                (rows, features.clone(), ranks.clone(), None)
            };
            let data = if let Some(generate) = regenerate.as_mut() {
                Scratch::download(&mut Pool::default(), keys.len() * self.block, |dst| {
                    for (&id, slot) in keys.iter().zip(dst.chunks_exact_mut(self.block)) {
                        self.check_cancel()?;
                        generate(id, slot)?;
                    }
                    self.check_cancel()
                })?
            } else {
                let stage = self.load(keys.iter().copied(), (), 0)?;
                stats.read_bytes += stage.read_bytes;
                stage.data
            };
            let bank = Arc::new(device.upload(data.view())?);
            stats.weight_upload_bytes += keys.len() * self.block;
            let mut descriptor = self.descriptor.clone();
            descriptor.shape[0] = keys.len();
            drop(data);
            let extra = if split {
                sum(&[n * feature_width, n * 8, n * output_row_bytes])?
            } else {
                0
            };
            stats.device_peak_bytes = stats.device_peak_bytes.max(sum(&[
                base,
                ranks_bytes,
                output_bytes,
                keys.len() * self.block,
                extra,
            ])?);
            self.check_cancel()?;
            // A consumer that pins an input must not silently multiply the
            // live bank or packed workspace by the number of partitions.
            let leases = [
                Arc::downgrade(&bank),
                Arc::downgrade(&x),
                Arc::downgrade(&indices),
            ];
            let result = (|| {
                let values = consume(
                    device,
                    WeightPartition {
                        rows: n,
                        features: x,
                        bank,
                        indices,
                        descriptor,
                    },
                )?;
                if device.selection_bytes(&values) != Some(n * output_row_bytes) {
                    return Err(bad());
                }
                if let Some(pos) = positions {
                    device.scatter_rows(output.as_mut().ok_or_else(bad)?, &pos, &values, n)?;
                    Ok(None)
                } else {
                    Ok(Some(values))
                }
            })();
            let drained = device.finish();
            let direct = result?;
            drained?;
            self.check_cancel()?;
            if end < unique.len() && leases.iter().any(|lease| lease.strong_count() != 0) {
                return Err(TensorError::new(
                    ErrorCode::ResourceExhausted,
                    "partition inputs still in use",
                ));
            }
            stats.partitions += 1;
            processed += n;
            offset = end;
            if let Some(values) = direct {
                return Ok((values, stats));
            }
        }
        if processed != rows {
            return Err(bad());
        }
        Ok((Arc::new(output.ok_or_else(bad)?), stats))
    }
}
