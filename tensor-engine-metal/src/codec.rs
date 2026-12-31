//! Host framing and synchronous Metal column operations.
use super::{Device, Queue, error, to_u32};
use objc2_metal::MTLBuffer;
use tensor_engine_core::{
    DType, ErrorCode, TensorError,
    codec::{
        BlockSummary,
        parts::{Part, VECTOR, visit},
    },
};

// Matches ColumnPart, with no padding. Offsets into the original block are
// byte offsets. Up to 16 adjacent T64 matrices share one descriptor.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ColumnPart {
    mode: u32,
    data: u32,
    output: u32,
    count: u32,
    bits: u32,
    extra: u32,
    patches: u32,
    exceptions: u32,
    params: [u64; 5],
}

fn parts(block: &[u8], dtype: DType, size: usize) -> Result<Vec<ColumnPart>, TensorError> {
    let mut result: Vec<ColumnPart> = Vec::new();
    let mut output = 0;
    let width = dtype.width();
    let offset = |s: &[u8]| (s.as_ptr() as usize - block.as_ptr() as usize) as u32;
    visit(block, dtype, size, |bytes, part, patches| {
        let mut desc = ColumnPart {
            output,
            count: (bytes / width) as u32,
            ..Default::default()
        };
        output += bytes as u32;
        if !patches.is_empty() {
            desc.patches = offset(patches);
            desc.exceptions = (patches.len() / (width + 2)) as u32;
        }
        match part {
            Part::Prefix(s) => {
                desc.mode = 1;
                desc.count = bytes as u32;
                desc.data = offset(s);
            }
            Part::Raw(s) => desc.data = offset(s),
            Part::Decimal {
                packed,
                base,
                scale,
                inverse,
            } => {
                desc.mode = 2;
                desc.data = offset(packed.data);
                desc.bits = packed.bits;
                desc.params = [base, scale.to_bits(), inverse.to_bits(), 0, 0];
            }
            Part::Split {
                indices,
                right,
                dictionary,
            } => {
                desc.mode = 3;
                desc.data = offset(right.data);
                desc.bits = right.bits;
                desc.extra = indices.bits;
                desc.params = [
                    offset(indices.data) as u64,
                    dictionary.len() as u64,
                    0,
                    0,
                    0,
                ];
            }
            Part::Matrix {
                matrix,
                whole_bytes,
                bits,
                restore,
            } => {
                if let Some(last) = result.last_mut()
                    && last.mode >= 4
                    && last.count < VECTOR as u32
                {
                    last.count += desc.count;
                    return Ok(());
                }
                desc.mode = 4 + u32::from(restore.first.mask.is_some());
                desc.data = offset(matrix);
                desc.bits = bits;
                desc.extra = whole_bytes as u32;
                desc.params = [
                    restore.flag,
                    restore.first.common,
                    restore.second.common,
                    restore.first.mask.unwrap_or_default(),
                    restore.second.mask.unwrap_or_default(),
                ];
            }
        }
        result.push(desc);
        Ok(())
    })?;
    Ok(result)
}

impl Device {
    /// Decode one ClickHouse ALP or T64 block on Metal, including any T64 prefix.
    pub fn decode(&self, block: &[u8], dtype: DType, output: &mut [u8]) -> Result<(), TensorError> {
        self.column_op(block, dtype, output.len(), Some(output))
            .map(|_| ())
    }

    /// Compute extrema and counts on Metal without allocating a decoded column.
    pub fn summarize(
        &self,
        block: &[u8],
        dtype: DType,
        decoded_bytes: usize,
    ) -> Result<BlockSummary, TensorError> {
        self.column_op(block, dtype, decoded_bytes, None)
    }

    fn column_op(
        &self,
        block: &[u8],
        dtype: DType,
        size: usize,
        output: Option<&mut [u8]>,
    ) -> Result<BlockSummary, TensorError> {
        let descriptors = parts(block, dtype, size)?;
        if descriptors.is_empty() {
            return Ok(BlockSummary::default());
        }
        let count = descriptors.len();
        let signed = matches!(
            dtype,
            DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64
        );
        let params = [
            dtype.width() as u32,
            u32::from(signed),
            u32::from(dtype.is_float()),
            u32::from(output.is_none()),
            to_u32(count)?,
        ];
        let input = self.buffer_with(block)?;
        let metadata = self.buffer_with(&descriptors)?;
        let failure = self.buffer_with(&[0u32])?;
        let dst = self.empty_buffer(if output.is_some() {
            size
        } else {
            size_of::<BlockSummary>()
        })?;
        let slots = if output.is_some() { 1 } else { count };
        let partial = self.empty_buffer(slots * size_of::<BlockSummary>())?;
        let mut queue = Queue::new(self.queue.clone());
        let encoder = queue.encoder()?;
        self.groups(
            &encoder,
            &self.column,
            &[&input, &metadata, &dst, &partial, &failure],
            &params,
            count,
        );
        if output.is_none() {
            self.groups(&encoder, &self.merge_column, &[&partial, &dst], &params, 1);
        }
        queue.wait()?;
        // SAFETY: the shared flag is initialized before dispatch and GPU writes have finished.
        if unsafe { failure.contents().cast::<u32>().read() } != 0 {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid ALP dictionary index",
            ));
        }
        if let Some(output) = output {
            // SAFETY: the checked parts cover every byte once and the command
            // completed. The private allocation cannot alias the caller's slice.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    dst.contents().cast::<u8>().as_ptr(),
                    output.as_mut_ptr(),
                    size,
                );
            }
            Ok(BlockSummary::default())
        } else {
            // SAFETY: group zero wrote a complete, aligned repr(C) summary.
            Ok(unsafe { dst.contents().cast::<BlockSummary>().read() })
        }
    }
}
