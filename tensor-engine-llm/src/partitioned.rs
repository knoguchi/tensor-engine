//! Sequence-parallel Float32 scaled dot-product attention.
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError, LaunchConfig, PushKernelArg,
};
use std::sync::Arc;
use tensor_engine_core::{ErrorCode, TensorError};
use tensor_engine_runtime::{DeviceBudgets, DeviceLease};

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/granite.ptx"));

/// Grouped-query attention. Adjacent query heads share a KV head.
#[derive(Clone, Copy, Debug)]
pub struct AttentionShape {
    pub heads: usize,
    pub kv_heads: usize,
    pub width: usize,
    pub scale: f32,
}

/// Contiguous token range in [token, KV head, channel] order.
pub struct KvShard<'a> {
    pub ordinal: usize,
    pub keys: &'a [f32],
    pub values: &'a [f32],
}

struct Rank {
    ordinal: usize,
    tokens: usize,
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
    keys: CudaSlice<f32>,
    values: CudaSlice<f32>,
}

struct Work {
    query: CudaSlice<f32>,
    mask: CudaSlice<u8>,
    result: CudaSlice<f32>,
}

/// One resident KV shard per CUDA stream. The first rank merges the partial
/// records. A single shard computes full-cache attention without a merge.
pub struct PartitionedAttention {
    shape: AttentionShape,
    ranks: Vec<Rank>,
    merge: CudaFunction,
    tokens: usize,
    budgets: DeviceBudgets,
    _resident: DeviceLease,
}

fn invalid() -> TensorError {
    TensorError::new(
        ErrorCode::InvalidBuffer,
        "invalid attention shape, mask or shard",
    )
}
fn driver(e: DriverError) -> TensorError {
    TensorError::new(ErrorCode::Internal, format!("CUDA attention: {e:?}"))
}
fn check(cancel: &mut impl FnMut() -> bool) -> Result<(), TensorError> {
    if cancel() {
        Err(TensorError::new(
            ErrorCode::Cancelled,
            "attention cancelled",
        ))
    } else {
        Ok(())
    }
}

impl PartitionedAttention {
    /// Upload 1..=32 independent shards, in sequence order. Width must be
    /// 32, 64, 128 or 256. Empty ranges use a one-word sentinel per plane.
    pub fn new(
        shape: AttentionShape,
        shards: &[KvShard<'_>],
        budgets: &DeviceBudgets,
    ) -> Result<Self, TensorError> {
        let AttentionShape {
            heads,
            kv_heads,
            width,
            scale,
        } = shape;
        if !(1..=32).contains(&shards.len())
            || !matches!(width, 32 | 64 | 128 | 256)
            || heads == 0
            || kv_heads == 0
            || heads > u32::MAX as usize / width
            || !heads.is_multiple_of(kv_heads)
            || !scale.is_finite()
        {
            return Err(invalid());
        }
        let stride = kv_heads * width;
        let mut tokens = 0usize;
        let mut charges = Vec::new();
        for s in shards {
            if s.keys.len() != s.values.len() || !s.keys.len().is_multiple_of(stride) {
                return Err(invalid());
            }
            tokens = tokens
                .checked_add(s.keys.len() / stride)
                .ok_or_else(invalid)?;
            if tokens > u32::MAX as usize {
                return Err(invalid());
            }
            charges.push((
                s.ordinal,
                s.keys.len().max(1).checked_mul(8).ok_or_else(invalid)?,
            ));
        }
        let resident = budgets.reserve(&charges)?;
        let mut ranks = Vec::new();
        for s in shards {
            let ctx = CudaContext::new(s.ordinal).map_err(driver)?;
            let stream = ctx.new_stream().map_err(driver)?;
            let module = ctx
                .load_module(cudarc::nvrtc::Ptx::from_src(PTX))
                .map_err(driver)?;
            let kernel = module.load_function("shard_attention").map_err(driver)?;
            let upload = |v: &[f32]| {
                stream
                    .clone_htod(if v.is_empty() { &[0f32][..] } else { v })
                    .map_err(driver)
            };
            let keys = upload(s.keys)?;
            let values = upload(s.values)?;
            stream.synchronize().map_err(driver)?;
            ranks.push(Rank {
                ordinal: s.ordinal,
                tokens: s.keys.len() / stride,
                stream,
                kernel,
                keys,
                values,
            });
        }
        let merge = ranks[0]
            .stream
            .context()
            .load_module(cudarc::nvrtc::Ptx::from_src(PTX))
            .map_err(driver)?
            .load_function("merge_shards")
            .map_err(driver)?;
        Ok(Self {
            shape,
            ranks,
            merge,
            tokens,
            budgets: budgets.clone(),
            _resident: resident,
        })
    }

    /// Bytes of partial records sent to rank zero per query token.
    pub fn partial_bytes_per_token(&self) -> usize {
        (self.ranks.len() - 1) * self.shape.heads * (self.shape.width + 2) * 4
    }

    /// Query and output layout is [row, head, channel]. Apply positional
    /// encoding before submission. The byte mask is [row, global KV token],
    /// shared across heads. Zero excludes a key. Fully masked rows return zero.
    pub fn run(&mut self, query: &[f32], mask: &[u8]) -> Result<Vec<f32>, TensorError> {
        self.run_cancellable(query, mask, || false)
    }

    /// Check cancellation between submissions and before returning the result.
    /// The resident KV survives cancellation and can be retried.
    pub fn run_cancellable(
        &mut self,
        query: &[f32],
        mask: &[u8],
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Vec<f32>, TensorError> {
        let AttentionShape {
            heads,
            kv_heads,
            width,
            scale,
        } = self.shape;
        let rows = query.len() / (heads * width);
        let blocks = rows * heads;
        if rows == 0
            || blocks > i32::MAX as usize
            || query.len() != blocks * width
            || rows.checked_mul(self.tokens) != Some(mask.len())
        {
            return Err(invalid());
        }
        check(&mut cancel)?;
        let parts = self.ranks.len();
        let words = blocks * (width + 2);
        let local = if parts == 1 { query.len() } else { words };
        let mut charges: Vec<_> = self
            .ranks
            .iter()
            .map(|r| {
                (
                    r.ordinal,
                    4 * (query.len() + local) + (rows * r.tokens).max(1),
                )
            })
            .collect();
        if parts > 1 {
            charges[0].1 += 4 * (words * parts + query.len());
        }
        let _lease = self.budgets.reserve(&charges)?;
        let mut work = Vec::new();
        let primary = &self.ranks[0].stream;
        let mut merged = None;
        let mut gathered = None;
        let result = (|| {
            let mut start = 0;
            for rank in &self.ranks {
                check(&mut cancel)?;
                let stream = &rank.stream;
                let mut visible = Vec::with_capacity((rows * rank.tokens).max(1));
                if rank.tokens == 0 {
                    visible.push(0);
                } else {
                    for row in mask.chunks_exact(self.tokens) {
                        visible.extend_from_slice(&row[start..start + rank.tokens]);
                    }
                }
                start += rank.tokens;
                let mut w = Work {
                    query: stream.clone_htod(query).map_err(driver)?,
                    mask: stream.clone_htod(&visible).map_err(driver)?,
                    result: stream.alloc_zeros(local).map_err(driver)?,
                };
                // SAFETY: one block per row/head, validated width and GQA
                // ratio. Each local mask and KV plane cover rank.tokens.
                // Full mode writes width words, partial mode width + 2.
                unsafe {
                    stream
                        .launch_builder(&rank.kernel)
                        .arg(&w.query)
                        .arg(&rank.keys)
                        .arg(&rank.values)
                        .arg(&w.mask)
                        .arg(&mut w.result)
                        .arg(&(heads as u32))
                        .arg(&(kv_heads as u32))
                        .arg(&(width as u32))
                        .arg(&(rank.tokens as u32))
                        .arg(&scale)
                        .arg(&u32::from(parts > 1))
                        .launch(config(blocks, 256))
                        .map_err(driver)?;
                }
                work.push(w);
            }
            check(&mut cancel)?;
            if parts == 1 {
                return primary.clone_dtoh(&work[0].result).map_err(driver);
            }
            let records =
                gathered.insert(primary.alloc_zeros::<f32>(words * parts).map_err(driver)?);
            for (i, w) in work.iter().enumerate() {
                check(&mut cancel)?;
                // cudarc orders the copy after the source stream's event.
                primary
                    .memcpy_dtod(
                        &w.result,
                        &mut records.slice_mut(i * words..(i + 1) * words),
                    )
                    .map_err(driver)?;
            }
            let output = merged.insert(primary.alloc_zeros::<f32>(query.len()).map_err(driver)?);
            // SAFETY: rank-major complete records, at most one warp of
            // factors, and one thread per output channel.
            unsafe {
                primary
                    .launch_builder(&self.merge)
                    .arg(&*records)
                    .arg(&mut *output)
                    .arg(&(width as u32))
                    .arg(&(parts as u32))
                    .launch(config(blocks, width))
                    .map_err(driver)?;
            }
            primary.clone_dtoh(output).map_err(driver)
        })();
        // Drain every stream even if a later upload, copy or kernel failed.
        // The lease and all source buffers outlive the final peer copy.
        let mut drained = Ok(());
        for r in &self.ranks {
            drained = drained.and(r.stream.synchronize().map_err(driver));
        }
        let output = result?;
        drained?;
        check(&mut cancel)?;
        Ok(output)
    }
}

fn config(blocks: usize, threads: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (threads as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA"]
    fn extreme_scores_and_masked_nan() {
        let shape = AttentionShape {
            heads: 1,
            kv_heads: 1,
            width: 32,
            scale: 1.,
        };
        let mut q = [0.; 96];
        for row in q.chunks_mut(32) {
            row[0] = 1.;
        }
        let mut k = [0.; 128];
        let mut v = [0.; 128];
        for (i, (score, value)) in [
            (-10000., 1.),
            (10000., 4.),
            (10000., 8.),
            (f32::NAN, f32::NAN),
        ]
        .into_iter()
        .enumerate()
        {
            k[i * 32] = score;
            v[i * 32..][..32].fill(value);
        }
        let budgets = DeviceBudgets::new(&[(0, 1 << 20)]).unwrap();
        for ranges in [vec![0, 4], vec![0, 0, 1, 3, 4]] {
            let shards = ranges
                .windows(2)
                .map(|r| KvShard {
                    ordinal: 0,
                    keys: &k[r[0] * 32..r[1] * 32],
                    values: &v[r[0] * 32..r[1] * 32],
                })
                .collect::<Vec<_>>();
            let mut plan = PartitionedAttention::new(shape, &shards, &budgets).unwrap();
            assert_eq!(
                plan.run(&q, &[]).unwrap_err().code(),
                ErrorCode::InvalidBuffer
            );
            let result = plan.run(&q, &[1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0]).unwrap();
            for (row, expected) in result.as_chunks::<32>().0.iter().zip([6., 1., 0.]) {
                assert_eq!(row, &[expected; 32]);
            }
        }
    }
}
