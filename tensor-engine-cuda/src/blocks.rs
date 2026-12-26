//! A value that grows along its first axis, kept as blocks of rows. A full
//! block never changes, so appending rows never copies the rows before them.
//! Blocks can be evicted from the device to host memory. The softmax-weighted
//! sum over the blocks then runs on the host for the evicted ones, and on the
//! device for the rest; the partial results are merged on the host.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use tensor_engine_core::{DType, ErrorCode, TensorDescriptor, TensorError};

use crate::dev::DevValue;
use crate::{Device, driver_error, error, to_u32};

/// Rows of a full block.
pub(crate) const BLOCK_ROWS: usize = 1024;

/// Where the bytes of a block are.
enum Resident {
    Device(DevValue),
    Host(Vec<u8>),
}

struct Slot {
    rows: usize,
    data: Resident,
}

/// Rows along the first axis of a value kept in blocks.
pub(crate) struct Blocks {
    dtype: DType,
    /// Shape of the value without its first axis, which grows.
    rest: Vec<usize>,
    /// Oldest first. Every block but the last holds `BLOCK_ROWS` rows, and the
    /// last one stays on the device.
    slots: Vec<Slot>,
    rows: usize,
    /// Bytes of the device blocks that appending keeps, at most.
    budget: usize,
}

/// The partial softmax-weighted sum of one block: its largest score, the sum
/// of the exponentials of score - largest, and the weighted sum of the values.
pub(crate) struct Part {
    largest: f32,
    sum: f32,
    weighted: Vec<f32>,
}

impl Blocks {
    /// An empty value of `dtype` whose rows have the shape `rest`, with no limit on the device bytes.
    pub(crate) fn new(dtype: DType, rest: Vec<usize>) -> Self {
        Self::with_budget(dtype, rest, usize::MAX)
    }

    /// As `new`, but after an append the oldest blocks move to the host until
    /// the device blocks take at most `budget` bytes. The last block stays on the device.
    pub(crate) fn with_budget(dtype: DType, rest: Vec<usize>, budget: usize) -> Self {
        Self {
            dtype,
            rest,
            slots: Vec::new(),
            rows: 0,
            budget,
        }
    }

    /// Rows stored now.
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// Number of blocks.
    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    /// Rows of block `index`.
    pub(crate) fn block_rows(&self, index: usize) -> usize {
        self.slots[index].rows
    }

    /// Whether block `index` is on the device.
    pub(crate) fn is_resident(&self, index: usize) -> bool {
        matches!(self.slots[index].data, Resident::Device(_))
    }

    /// Bytes of the blocks on the device.
    pub(crate) fn resident_bytes(&self) -> Result<usize, TensorError> {
        let row_bytes = self.row_bytes()?;
        Ok(self
            .slots
            .iter()
            .filter(|slot| matches!(slot.data, Resident::Device(_)))
            .map(|slot| slot.rows * row_bytes)
            .sum())
    }

    /// Appends the rows of `new`, of shape `[n, rest...]` in one stored row.
    /// Full blocks are not touched.
    pub(crate) fn append(&mut self, device: &Device, new: &DevValue) -> Result<(), TensorError> {
        if new.desc.dtype != self.dtype || new.desc.shape.get(1..) != Some(self.rest.as_slice()) {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "appended rows do not have the shape of the blocks",
            ));
        }
        let count = new.desc.shape[0];
        let row_bytes = self.row_bytes()?;
        let mut done = 0;
        while done < count {
            // The partial last block is replaced by one that takes its rows and
            // the new ones, up to a full block.
            let tail = match self.slots.last() {
                Some(slot) if slot.rows < BLOCK_ROWS => self.slots.pop(),
                _ => None,
            };
            let (tail_rows, tail_value) = match tail {
                Some(Slot {
                    rows,
                    data: Resident::Device(value),
                }) => (rows, Some(value)),
                Some(_) => {
                    return Err(error(
                        ErrorCode::Internal,
                        "the partial last block left the device",
                    ));
                }
                None => (0, None),
            };
            let take = (BLOCK_ROWS - tail_rows).min(count - done);
            let mut next = self.alloc_rows(device, tail_rows + take)?;
            let mut copied = 0;
            if let Some(tail) = &tail_value {
                copy_bytes(
                    device,
                    &tail.buf,
                    0,
                    &mut next.buf,
                    0,
                    tail_rows * row_bytes,
                )?;
                copied = tail_rows * row_bytes;
            }
            copy_bytes(
                device,
                &new.buf,
                done * row_bytes,
                &mut next.buf,
                copied,
                take * row_bytes,
            )?;
            self.slots.push(Slot {
                rows: tail_rows + take,
                data: Resident::Device(next),
            });
            self.rows += take;
            done += take;
        }
        self.enforce_budget(device)
    }

    /// Moves block `index` from the device to host memory. The last block,
    /// while it is partly filled, stays on the device.
    pub(crate) fn evict(&mut self, device: &Device, index: usize) -> Result<(), TensorError> {
        let row_bytes = self.row_bytes()?;
        let last = self.slots.len() - 1;
        let slot = &mut self.slots[index];
        if index == last && slot.rows < BLOCK_ROWS {
            return Err(error(
                ErrorCode::Internal,
                "the partial last block stays on the device",
            ));
        }
        let Resident::Device(value) = &slot.data else {
            return Ok(());
        };
        let bytes = slot.rows * row_bytes;
        let mut host = device
            .stream
            .clone_dtoh(&*value.buf)
            .map_err(|e| driver_error("copy a block to the host", &e))?;
        host.truncate(bytes);
        slot.data = Resident::Host(host);
        Ok(())
    }

    /// Moves block `index` back to the device, if it is on the host.
    pub(crate) fn load(&mut self, device: &Device, index: usize) -> Result<(), TensorError> {
        let rows = self.slots[index].rows;
        let Resident::Host(host) = &self.slots[index].data else {
            return Ok(());
        };
        let mut value = self.alloc_rows(device, rows)?;
        let buf = Arc::get_mut(&mut value.buf)
            .ok_or_else(|| error(ErrorCode::Internal, "a new block is shared"))?;
        device
            .stream
            .memcpy_htod(host.as_slice(), buf)
            .map_err(|e| driver_error("copy a block to the device", &e))?;
        self.slots[index].data = Resident::Device(value);
        Ok(())
    }

    /// The rows of block `index` as native-endian `Float32` bytes, row-major.
    /// The block stays where it is.
    pub(crate) fn block_bytes(
        &self,
        device: &Device,
        index: usize,
    ) -> Result<Vec<u8>, TensorError> {
        let slot = &self.slots[index];
        let bytes = slot.rows * self.row_bytes()?;
        match &slot.data {
            Resident::Host(host) => Ok(host.clone()),
            Resident::Device(value) => {
                let mut host = device
                    .stream
                    .clone_dtoh(&*value.buf)
                    .map_err(|e| driver_error("copy a block to the host", &e))?;
                host.truncate(bytes);
                Ok(host)
            }
        }
    }

    /// Blocks from the bytes of each block, as `block_bytes` gives them, with
    /// `rows` rows each. Every block but the last must have `BLOCK_ROWS` rows.
    /// The last block is put on the device; the others stay on the host until
    /// they are loaded.
    pub(crate) fn from_block_bytes(
        device: &Device,
        dtype: DType,
        rest: Vec<usize>,
        parts: Vec<(usize, Vec<u8>)>,
    ) -> Result<Self, TensorError> {
        let mut blocks = Self::with_budget(dtype, rest, usize::MAX);
        let row_bytes = blocks.row_bytes()?;
        let count = parts.len();
        for (index, (rows, bytes)) in parts.into_iter().enumerate() {
            let last = index + 1 == count;
            if bytes.len() != rows * row_bytes
                || rows == 0
                || rows > BLOCK_ROWS
                || (!last && rows != BLOCK_ROWS)
            {
                return Err(error(
                    ErrorCode::ShapeMismatch,
                    "a saved block has the wrong size",
                ));
            }
            blocks.rows += rows;
            blocks.slots.push(Slot {
                rows,
                data: Resident::Host(bytes),
            });
        }
        if !blocks.slots.is_empty() {
            let last = blocks.slots.len() - 1;
            blocks.load(device, last)?;
        }
        Ok(blocks)
    }

    /// Evicts the oldest device blocks, but not the last one, until the device
    /// blocks take at most the budget.
    fn enforce_budget(&mut self, device: &Device) -> Result<(), TensorError> {
        while self.resident_bytes()? > self.budget {
            let last = self.slots.len().saturating_sub(1);
            let oldest = (0..last).find(|&i| matches!(self.slots[i].data, Resident::Device(_)));
            let Some(index) = oldest else { break };
            self.evict(device, index)?;
        }
        Ok(())
    }

    /// Bytes of one row.
    fn row_bytes(&self) -> Result<usize, TensorError> {
        TensorDescriptor::new(self.dtype, self.rest.clone()).byte_size(1)
    }

    /// A new block of `rows` rows, uninitialized.
    fn alloc_rows(&self, device: &Device, rows: usize) -> Result<DevValue, TensorError> {
        let mut shape = vec![rows];
        shape.extend_from_slice(&self.rest);
        device.alloc_value(&TensorDescriptor::new(self.dtype, shape), 1, false)
    }

    /// The whole value on the device as one contiguous buffer. Every block must
    /// be on the device. The blocks are kept.
    #[cfg(test)]
    pub(crate) fn gather(&self, device: &Device) -> Result<DevValue, TensorError> {
        let mut out = self.alloc_rows(device, self.rows)?;
        let row_bytes = self.row_bytes()?;
        let mut offset = 0;
        for slot in &self.slots {
            let Resident::Device(value) = &slot.data else {
                return Err(error(
                    ErrorCode::Internal,
                    "gather needs every block on the device",
                ));
            };
            let bytes = slot.rows * row_bytes;
            copy_bytes(device, &value.buf, 0, &mut out.buf, offset, bytes)?;
            offset += bytes;
        }
        Ok(out)
    }

    /// The softmax-weighted sum over all blocks, for the scores of each block
    /// (`scores[i]` has one entry per row of block `i`). The values have the
    /// shape `[c]` per row, with `c` the rest of the blocks. Blocks on the device
    /// are reduced there, and the others on the host. The result has the shape
    /// `[c]`. Only `Float32` is supported.
    pub(crate) fn softmax_weighted_sum(
        &self,
        device: &Device,
        scores: &[Vec<f32>],
    ) -> Result<Vec<f32>, TensorError> {
        let parts = self.partials(device, scores)?;
        Ok(merge_parts(&parts, self.rest[0]))
    }

    /// The part of each block, from the blocks on this device. Only the parts need
    /// to leave a shard of the cache: `merge_parts` combines them with those of the others.
    pub(crate) fn partials(
        &self,
        device: &Device,
        scores: &[Vec<f32>],
    ) -> Result<Vec<Part>, TensorError> {
        if self.dtype != DType::Float32 || self.rest.len() != 1 {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "softmax_weighted_sum needs float32 values of shape [n, c]",
            ));
        }
        if scores.len() != self.slots.len() || self.slots.is_empty() {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "softmax_weighted_sum needs one score list per block",
            ));
        }
        let c = self.rest[0];
        let mut parts = Vec::with_capacity(self.slots.len());
        for (slot, block_scores) in self.slots.iter().zip(scores) {
            if block_scores.len() != slot.rows {
                return Err(error(
                    ErrorCode::ShapeMismatch,
                    "a block has a different number of scores",
                ));
            }
            let part = match &slot.data {
                Resident::Device(values) => {
                    let scores = upload_scores(device, block_scores)?;
                    device.softmax_part_dev(&scores, values, c)?
                }
                Resident::Host(bytes) => {
                    let values: Vec<f32> = bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    part_on_host(block_scores, &values, c)
                }
            };
            parts.push(part);
        }
        Ok(parts)
    }
}

/// Scores of one block on the device, of shape `[n]`.
fn upload_scores(device: &Device, scores: &[f32]) -> Result<DevValue, TensorError> {
    let buf: CudaSlice<u8> = device
        .stream
        .clone_htod(bytemuck_f32(scores))
        .map_err(|e| driver_error("copy scores to the device", &e))?;
    Ok(DevValue {
        buf: Arc::new(buf),
        desc: TensorDescriptor::new(DType::Float32, [scores.len()]),
        rows: 1,
        shared: false,
    })
}

fn bytemuck_f32(values: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding, and every byte of it is a valid u8.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// The partial softmax-weighted sum of one block, on the host.
fn part_on_host(scores: &[f32], values: &[f32], c: usize) -> Part {
    let largest = scores.iter().copied().fold(f32::MIN, f32::max);
    let mut sum = 0.0f32;
    let mut weighted = vec![0.0f32; c];
    for (i, &x) in scores.iter().enumerate() {
        let e = (x - largest).exp();
        sum += e;
        for (acc, &v) in weighted.iter_mut().zip(&values[i * c..(i + 1) * c]) {
            *acc += e * v;
        }
    }
    Part {
        largest,
        sum,
        weighted,
    }
}

/// Combines partial results with log-sum-exp.
fn merge_parts(parts: &[Part], c: usize) -> Vec<f32> {
    let big = parts
        .iter()
        .map(|part| part.largest)
        .fold(f32::MIN, f32::max);
    let mut total = 0.0f32;
    let mut acc = vec![0.0f32; c];
    for part in parts {
        let w = (part.largest - big).exp();
        total += w * part.sum;
        for (a, &x) in acc.iter_mut().zip(&part.weighted) {
            *a += w * x;
        }
    }
    acc.iter().map(|a| a / total).collect()
}

impl Device {
    /// The partial softmax-weighted sum of one block on the device. `scores` has
    /// shape `[n]` and `values` has shape `[n, c]`, with one row each.
    fn softmax_part_dev(
        &self,
        scores: &DevValue,
        values: &DevValue,
        c: usize,
    ) -> Result<Part, TensorError> {
        let n: usize = scores.desc.shape.iter().product();
        if n == 0 || n > 48 * 1024 / 4 {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "a block has from 1 to 12288 scores",
            ));
        }
        let stat =
            |len: usize| self.alloc_value(&TensorDescriptor::new(DType::Float32, [len]), 1, false);
        let m = stat(1)?;
        let l = stat(1)?;
        let o = stat(c)?;
        let (zero, one, n_u32, c_u32) = (0u32, 1u32, to_u32(n)?, to_u32(c)?);
        let (score_row, value_row) = (scores.row_elements(), values.row_elements());
        let mut builder = self.stream.launch_builder(&self.softmax_partial_f32);
        builder
            .arg(&*scores.buf)
            .arg(&*values.buf)
            .arg(&*m.buf)
            .arg(&*l.buf)
            .arg(&*o.buf)
            .arg(&zero)
            .arg(&one)
            .arg(&n_u32)
            .arg(&c_u32)
            .arg(&score_row)
            .arg(&value_row);
        let config = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: (n * 4) as u32,
        };
        // SAFETY: the arguments match the parameters of `softmax_partial_f32`; the
        // shared memory holds the `n` exponentials, and the one slot exists.
        unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;
        let read = |value: &DevValue| -> Result<Vec<f32>, TensorError> {
            let bytes = self
                .stream
                .clone_dtoh(&*value.buf)
                .map_err(|e| driver_error("copy a result to the host", &e))?;
            Ok(bytes
                .chunks_exact(4)
                .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
                .collect())
        };
        let largest = read(&m)?[0];
        let sum = read(&l)?[0];
        let weighted = read(&o)?;
        Ok(Part {
            largest,
            sum,
            weighted,
        })
    }
}

/// Copies `bytes` from `src[src_at..]` to `dst[dst_at..]` on the device.
fn copy_bytes(
    device: &Device,
    src: &Arc<CudaSlice<u8>>,
    src_at: usize,
    dst: &mut Arc<CudaSlice<u8>>,
    dst_at: usize,
    bytes: usize,
) -> Result<(), TensorError> {
    if bytes == 0 {
        return Ok(());
    }
    let dst = Arc::get_mut(dst)
        .ok_or_else(|| error(ErrorCode::Internal, "a block was copied while shared"))?;
    device
        .stream
        .memcpy_dtod(
            &src.slice(src_at..src_at + bytes),
            &mut dst.slice_mut(dst_at..dst_at + bytes),
        )
        .map_err(|e| driver_error("copy a block", &e))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows of `width` floats, row `r` holding `first + r` in every element.
    fn rows_of(count: usize, width: usize, first: usize) -> Vec<f32> {
        (0..count)
            .flat_map(|r| std::iter::repeat_n((first + r) as f32, width))
            .collect()
    }

    fn pattern(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 7919 + seed * 104729) % 2001) as f32 - 1000.0) / 1000.0)
            .collect()
    }

    fn upload(device: &Device, data: &[f32], rows: usize, width: usize) -> DevValue {
        let mut value = device
            .alloc_value(
                &TensorDescriptor::new(DType::Float32, [rows, width]),
                1,
                false,
            )
            .unwrap();
        let buf = Arc::get_mut(&mut value.buf).unwrap();
        device.stream.memcpy_htod(bytemuck_f32(data), buf).unwrap();
        value
    }

    fn download(device: &Device, value: &DevValue) -> Vec<f32> {
        let bytes = device.stream.clone_dtoh(&*value.buf).unwrap();
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// The softmax-weighted sum over all rows, in f64.
    fn reference(scores: &[Vec<f32>], values: &[f32], c: usize) -> Vec<f32> {
        let all: Vec<f64> = scores.iter().flatten().map(|&s| s as f64).collect();
        let big = all.iter().cloned().fold(f64::MIN, f64::max);
        let weights: Vec<f64> = all.iter().map(|s| (s - big).exp()).collect();
        let total: f64 = weights.iter().sum();
        (0..c)
            .map(|j| {
                let acc: f64 = weights
                    .iter()
                    .enumerate()
                    .map(|(i, w)| w * values[i * c + j] as f64)
                    .sum();
                (acc / total) as f32
            })
            .collect()
    }

    #[test]
    #[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
    fn appends_across_blocks_and_keeps_full_blocks() {
        const WIDTH: usize = 3;
        let device = Device::with_ordinal(0).unwrap();
        let mut blocks = Blocks::new(DType::Float32, vec![WIDTH]);

        // Two appends fill one block and start a second one.
        let first = BLOCK_ROWS - 10;
        blocks
            .append(
                &device,
                &upload(&device, &rows_of(first, WIDTH, 0), first, WIDTH),
            )
            .unwrap();
        blocks
            .append(
                &device,
                &upload(&device, &rows_of(30, WIDTH, first), 30, WIDTH),
            )
            .unwrap();
        assert_eq!(blocks.rows(), first + 30);
        assert_eq!(blocks.len(), 2);

        // Single-row appends after the second block is partial.
        let mut expected = rows_of(first + 30, WIDTH, 0);
        for r in 0..5 {
            let row = rows_of(1, WIDTH, first + 30 + r);
            expected.extend_from_slice(&row);
            blocks
                .append(&device, &upload(&device, &row, 1, WIDTH))
                .unwrap();
        }
        assert_eq!(blocks.len(), 2);

        // A full block keeps its buffer when a row is appended after it.
        let full = match &blocks.slots[0].data {
            Resident::Device(v) => Arc::clone(&v.buf),
            Resident::Host(_) => unreachable!(),
        };
        let row = rows_of(1, WIDTH, 999);
        blocks
            .append(&device, &upload(&device, &row, 1, WIDTH))
            .unwrap();
        let Resident::Device(v) = &blocks.slots[0].data else {
            unreachable!()
        };
        assert!(Arc::ptr_eq(&full, &v.buf));
        expected.extend_from_slice(&row);

        let whole = blocks.gather(&device).unwrap();
        assert_eq!(whole.desc.shape, vec![first + 36, WIDTH]);
        assert_eq!(download(&device, &whole), expected);
    }

    #[test]
    #[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
    fn evicted_blocks_give_the_same_weighted_sum() {
        const C: usize = 5;
        const N: usize = 2 * BLOCK_ROWS + 300;
        let device = Device::with_ordinal(0).unwrap();
        let values = pattern(N * C, 3);
        let scores = pattern(N, 4);

        let mut blocks = Blocks::new(DType::Float32, vec![C]);
        let mut at = 0;
        for chunk in [700usize, 1000, 900, 400, 1] {
            let take = chunk.min(N - at);
            if take == 0 {
                break;
            }
            let v = upload(&device, &values[at * C..(at + take) * C], take, C);
            blocks.append(&device, &v).unwrap();
            at += take;
        }
        assert_eq!(at, N);
        // Scores follow the blocks, which the appends split at BLOCK_ROWS.
        let mut block_scores = Vec::new();
        let mut at = 0;
        for i in 0..blocks.len() {
            let rows = blocks.block_rows(i);
            block_scores.push(scores[at..at + rows].to_vec());
            at += rows;
        }
        assert_eq!(at, N);
        let expected = reference(&block_scores, &values, C);

        let all_device = blocks.softmax_weighted_sum(&device, &block_scores).unwrap();
        for (g, e) in all_device.iter().zip(&expected) {
            assert!((g - e).abs() < 1e-5, "device: {g} vs {e}");
        }

        // Evict every block but the last, then compute the same sum.
        for i in 0..blocks.len() - 1 {
            blocks.evict(&device, i).unwrap();
            assert!(!blocks.is_resident(i));
        }
        let mixed = blocks.softmax_weighted_sum(&device, &block_scores).unwrap();
        for (g, e) in mixed.iter().zip(&expected) {
            assert!((g - e).abs() < 1e-5, "evicted: {g} vs {e}");
        }

        // Back on the device, the same again.
        for i in 0..blocks.len() - 1 {
            blocks.load(&device, i).unwrap();
        }
        let reloaded = blocks.softmax_weighted_sum(&device, &block_scores).unwrap();
        for (g, e) in reloaded.iter().zip(&expected) {
            assert!((g - e).abs() < 1e-5, "reloaded: {g} vs {e}");
        }
    }

    #[test]
    #[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
    fn saved_blocks_load_back_to_the_same_values() {
        const C: usize = 3;
        const N: usize = BLOCK_ROWS + 500;
        let device = Device::with_ordinal(0).unwrap();
        let values = pattern(N * C, 9);
        let scores = pattern(N, 10);
        let mut blocks = Blocks::with_budget(DType::Float32, vec![C], 0);
        let mut at = 0;
        for chunk in [600usize, 700, 300] {
            let take = chunk.min(N - at);
            blocks
                .append(
                    &device,
                    &upload(&device, &values[at * C..(at + take) * C], take, C),
                )
                .unwrap();
            at += take;
        }
        assert_eq!(at, N);

        // Save every block, and load them into new blocks.
        let mut parts = Vec::new();
        for i in 0..blocks.len() {
            parts.push((
                blocks.block_rows(i),
                blocks.block_bytes(&device, i).unwrap(),
            ));
        }
        let loaded = Blocks::from_block_bytes(&device, DType::Float32, vec![C], parts).unwrap();
        assert_eq!(loaded.rows(), N);
        assert_eq!(loaded.len(), blocks.len());
        let mut loaded = loaded;
        for i in 0..loaded.len() {
            loaded.load(&device, i).unwrap();
        }
        assert_eq!(download(&device, &loaded.gather(&device).unwrap()), values);

        // The same weighted sum from either.
        let mut block_scores = Vec::new();
        let mut at = 0;
        for i in 0..blocks.len() {
            let rows = blocks.block_rows(i);
            block_scores.push(scores[at..at + rows].to_vec());
            at += rows;
        }
        let before = blocks.softmax_weighted_sum(&device, &block_scores).unwrap();
        let after = loaded.softmax_weighted_sum(&device, &block_scores).unwrap();
        for (a, b) in before.iter().zip(&after) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    /// The blocks of one cache are split into two shards, each on its own device, as
    /// on two servers. Each shard sends only the parts of its blocks, and the
    /// coordinator combines them. The result is the one from a single cache.
    #[test]
    #[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
    fn sharded_blocks_give_the_same_weighted_sum() {
        const C: usize = 4;
        // Each append starts a new block, since every block but the last is full.
        let rows = [BLOCK_ROWS, BLOCK_ROWS, BLOCK_ROWS, BLOCK_ROWS, 700];
        let total: usize = rows.iter().sum();
        let values = pattern(total * C, 21);
        let all_scores = pattern(total, 22);
        let mut per_block_scores = Vec::new();
        let mut at = 0;
        for &count in &rows {
            per_block_scores.push(all_scores[at..at + count].to_vec());
            at += count;
        }
        let expected = reference(&per_block_scores, &values, C);

        // Shard 0 holds blocks 0 and 1, shard 1 holds blocks 2 to 4. The first block of
        // shard 0 is moved to the host, as on a server that is short of memory.
        let mut sent_bytes = 0;
        let mut parts = Vec::new();
        let mut first = 0;
        for shard in [0..2, 2..5] {
            let device = Device::with_ordinal(0).unwrap();
            let mut blocks = Blocks::new(DType::Float32, vec![C]);
            let mut from = first;
            for index in shard.clone() {
                let count = rows[index];
                let data = &values[from * C..(from + count) * C];
                blocks
                    .append(&device, &upload(&device, data, count, C))
                    .unwrap();
                from += count;
            }
            if shard.start == 0 {
                blocks.evict(&device, 0).unwrap();
            }
            let shard_parts = blocks
                .partials(&device, &per_block_scores[shard.clone()])
                .unwrap();
            sent_bytes += shard_parts.len() * (2 + C) * 4;
            parts.extend(shard_parts);
            first = from;
        }
        let sharded = merge_parts(&parts, C);

        let coordinator = Device::with_ordinal(0).unwrap();
        let mut single = Blocks::new(DType::Float32, vec![C]);
        let mut from = 0;
        for &count in &rows {
            let data = &values[from * C..(from + count) * C];
            single
                .append(&coordinator, &upload(&coordinator, data, count, C))
                .unwrap();
            from += count;
        }
        let whole = single
            .softmax_weighted_sum(&coordinator, &per_block_scores)
            .unwrap();

        for (name, got) in [("sharded", &sharded), ("single", &whole)] {
            for (a, b) in got.iter().zip(&expected) {
                assert!((a - b).abs() < 1e-5, "{name}: {a} vs {b}");
            }
        }
        println!(
            "KV bytes in the shards: {}, bytes sent to the coordinator: {}",
            total * C * 4,
            sent_bytes
        );
    }

    #[test]
    #[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
    fn budget_keeps_the_device_bytes_within_it() {
        const C: usize = 4;
        let device = Device::with_ordinal(0).unwrap();
        let block_bytes = BLOCK_ROWS * C * 4;
        let mut blocks = Blocks::with_budget(DType::Float32, vec![C], 2 * block_bytes);
        for step in 0..5 {
            let v = upload(&device, &pattern(BLOCK_ROWS * C, step), BLOCK_ROWS, C);
            blocks.append(&device, &v).unwrap();
            // The last block stays on the device, and the older ones fit the budget.
            assert!(blocks.resident_bytes().unwrap() <= 2 * block_bytes);
        }
        assert_eq!(blocks.len(), 5);
        assert!(blocks.is_resident(4));
        assert!(!blocks.is_resident(0), "the oldest block was not evicted");
    }
}
