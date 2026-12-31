//! Decodes blocks of the codecs `ALP` and `T64` in device memory, see
//! `tensor_engine_cpu::codec`.
use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, DeviceRepr, LaunchConfig, PushKernelArg, result,
    sys::{CUdeviceptr, CUstream},
};
use cudarc::nvrtc::Ptx;
use tensor_engine_core::codec::{BlockSummary, T64_LAYOUTS};
use tensor_engine_core::{DType, ErrorCode, TensorError};

use super::{driver_error, error, open_context, overflow, to_u32};

#[cfg(te_rocm)]
const PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/codec.hsaco"));
#[cfg(not(te_rocm))]
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/codec.ptx"));

/// `part_output_bytes` and `sizeof(Part)` in kernels/codec.cu.
const PART_OUTPUT_BYTES: usize = 4096;
const PART_BYTES: usize = 80;

const SPLIT_THREADS: u32 = 128;
const DECODE_THREADS: u32 = 256;

/// A block of `ALP` or `T64` in device memory, from its header on.
#[derive(Clone, Copy, Debug)]
pub struct EncodedBlock {
    pub data: CUdeviceptr,
    pub bytes: usize,
    /// Room for the values. The header has their size too.
    pub output: CUdeviceptr,
    pub output_bytes: usize,
    /// What the values are read as, see `tensor_engine_cpu::codec::decode`.
    pub dtype: DType,
}

/// `Block` in kernels/codec.cu.
#[repr(C)]
struct Block {
    from: u64,
    bytes: u64,
    to: u64,
    output_bytes: u64,
    first_part: u64,
    width: u32,
    category: u32,
}

/// `Layouts` in kernels/codec.cu.
#[repr(C)]
#[derive(Clone, Copy)]
struct Layouts([u8; 64]);

// SAFETY: plain bytes, with the layout of the struct in the kernel.
unsafe impl DeviceRepr for Layouts {}

/// Decodes blocks on any stream of a device. It has no stream and no memory of
/// its own, so that several threads can use it at once.
pub struct Decoder {
    context: Arc<CudaContext>,
    split: CudaFunction,
    decode: CudaFunction,
    reduce: CudaFunction,
    merge: CudaFunction,
}

fn part_count(blocks: &[EncodedBlock]) -> Result<usize, TensorError> {
    blocks.iter().try_fold(0usize, |count, block| {
        count
            .checked_add(block.output_bytes.div_ceil(PART_OUTPUT_BYTES))
            .ok_or_else(overflow)
    })
}

impl Decoder {
    /// Host-to-device metadata bytes per column block in either path.
    pub const BLOCK_DESCRIPTOR_BYTES: usize = size_of::<Block>();

    /// Compiles the kernels for the device with the given ordinal, from 0.
    pub fn new(ordinal: usize) -> Result<Self, TensorError> {
        let context = open_context(ordinal)?;
        if PTX.is_empty() {
            return Err(error(
                ErrorCode::Internal,
                if cfg!(te_rocm) {
                    "rebuild tensor-engine-rocm with hipcc to enable HIP kernels"
                } else {
                    "the crate was built without nvcc, so it has no CUDA kernels"
                },
            ));
        }
        let module = context
            .load_module(Ptx::from_src(PTX))
            .map_err(|e| driver_error("load the decoder", &e))?;
        let function = |name| {
            module
                .load_function(name)
                .map_err(|e| driver_error("find a kernel", &e))
        };
        Ok(Self {
            split: function("codec_split")?,
            decode: function("codec_decode")?,
            reduce: function("codec_reduce")?,
            merge: function("codec_merge")?,
            context,
        })
    }

    /// The device memory that `decode` needs for `blocks`.
    pub fn scratch_bytes(blocks: &[EncodedBlock]) -> Result<usize, TensorError> {
        part_count(blocks)?
            .checked_mul(PART_BYTES)
            .and_then(|bytes| bytes.checked_add(blocks.len() * size_of::<Block>()))
            .ok_or_else(overflow)
    }

    /// Queues the decoding of `blocks` on `stream`, without waiting for it.
    /// Then `failures`, a `u32` for each block, is 0 for those that are
    /// decoded, and not 0 for corrupted ones, whose output is to be discarded.
    /// A corrupted block does not affect other memory.
    ///
    /// # Safety
    ///
    /// `stream` is a stream of the primary context of the device. The device
    /// memory of `blocks`, `scratch` and `failures` belongs to it, does not
    /// overlap, and is valid until the work queued by this call is done.
    /// `scratch` has `scratch_bytes` bytes, and is aligned to 8.
    pub unsafe fn decode(
        &self,
        blocks: &[EncodedBlock],
        scratch: CUdeviceptr,
        failures: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(), TensorError> {
        // SAFETY: the caller supplies the buffers and stream for decoding.
        unsafe { self.submit(blocks, scratch, failures, None, stream) }
    }

    /// Temporary bytes for [Self::summarize], excluding output and failures.
    pub fn summary_scratch_bytes(blocks: &[EncodedBlock]) -> Result<usize, TensorError> {
        part_count(blocks)?
            .checked_mul(size_of::<BlockSummary>())
            .and_then(|n| Self::scratch_bytes(blocks).ok()?.checked_add(n))
            .ok_or_else(overflow)
    }

    /// Queue min, max and counts for each block. Set an input's
    /// `output` to zero to consume compressed values directly. A nonzero
    /// pointer requests ordinary decoding followed by the same reduction.
    /// In both cases `output_bytes` is the original decoded byte count.
    /// Ignore results whose corresponding failure flag is nonzero.
    ///
    /// # Safety
    /// The stream and buffers follow [Self::decode], except that zero
    /// output pointers require no decoded allocation. Scratch must have
    /// [Self::summary_scratch_bytes] bytes. The additional disjoint output
    /// holds one aligned [BlockSummary] per block until completion.
    pub unsafe fn summarize(
        &self,
        blocks: &[EncodedBlock],
        scratch: CUdeviceptr,
        failures: CUdeviceptr,
        summaries: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(), TensorError> {
        if !blocks.is_empty() && (summaries == 0 || !summaries.is_multiple_of(8)) {
            return Err(error(ErrorCode::InvalidBuffer, "invalid summary address"));
        }
        // SAFETY: the caller guarantees the extended scratch and output ranges.
        unsafe { self.submit(blocks, scratch, failures, Some(summaries), stream) }
    }

    unsafe fn submit(
        &self,
        blocks: &[EncodedBlock],
        scratch: CUdeviceptr,
        failures: CUdeviceptr,
        summaries: Option<CUdeviceptr>,
        stream: CUstream,
    ) -> Result<(), TensorError> {
        if blocks.is_empty() {
            return Ok(());
        }
        if scratch == 0
            || !scratch.is_multiple_of(8)
            || failures == 0
            || !failures.is_multiple_of(4)
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "the scratch memory or the failures are null or not aligned",
            ));
        }
        let count = to_u32(blocks.len())?;
        let parts_count = part_count(blocks)?;
        let grid = to_u32(parts_count)?;
        let arguments = blocks_of(blocks);
        let parts = scratch + size_of_val(arguments.as_slice()) as CUdeviceptr;
        self.context
            .bind_to_thread()
            .map_err(|e| driver_error("use the device", &e))?;
        // SAFETY: the sizes are those of `scratch_bytes`, and the rest is
        // guaranteed by the caller. The driver copies `arguments`, which are
        // in pageable memory, before the call returns.
        unsafe {
            result::memcpy_htod_async(scratch, &arguments, stream)
                .and_then(|()| result::memset_d8_async(parts, 0, parts_count * PART_BYTES, stream))
        }
        .map_err(|e| driver_error("prepare the decoder", &e))?;

        // SAFETY: guaranteed by the caller. The wrapper is dropped before the
        // function returns.
        let stream = unsafe { self.context.wrap_borrowed_stream(stream) };
        let threads = |blocks, threads| LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let layouts = Layouts(T64_LAYOUTS);
        let mut split = stream.launch_builder(&self.split);
        split
            .arg(&scratch)
            .arg(&count)
            .arg(&parts)
            .arg(&failures)
            .arg(&layouts);
        // SAFETY: the arguments match the parameters of the kernel, and
        // `parts` has room for the parts of all blocks.
        unsafe { split.launch(threads(count.div_ceil(SPLIT_THREADS), SPLIT_THREADS)) }
            .map_err(|e| driver_error("launch the decoder", &e))?;
        if grid != 0 && (summaries.is_none() || blocks.iter().any(|b| b.output != 0)) {
            let mut decode = stream.launch_builder(&self.decode);
            decode.arg(&parts).arg(&failures);
            // SAFETY: as above. The grid has a block for each part.
            unsafe { decode.launch(threads(grid, DECODE_THREADS)) }
                .map_err(|e| driver_error("launch the decoder", &e))?;
        }
        if let Some(out) = summaries {
            let partials = parts + (parts_count * PART_BYTES) as CUdeviceptr;
            if grid != 0 {
                let mut reduce = stream.launch_builder(&self.reduce);
                reduce
                    .arg(&scratch)
                    .arg(&parts)
                    .arg(&partials)
                    .arg(&failures);
                // SAFETY: one partial per part in the extended scratch range.
                unsafe { reduce.launch(threads(grid, DECODE_THREADS)) }
                    .map_err(|e| driver_error("reduce compressed parts", &e))?;
            }
            let mut merge = stream.launch_builder(&self.merge);
            merge.arg(&scratch).arg(&partials).arg(&out);
            // SAFETY: one warp and one output per input block.
            unsafe { merge.launch(threads(count, 32)) }
                .map_err(|e| driver_error("merge block summaries", &e))?;
        }
        Ok(())
    }
}

fn blocks_of(blocks: &[EncodedBlock]) -> Vec<Block> {
    let mut first_part = 0;
    blocks
        .iter()
        .map(|block| {
            let result = Block {
                from: block.data,
                bytes: block.bytes as u64,
                to: block.output,
                output_bytes: block.output_bytes as u64,
                first_part,
                width: block.dtype.width() as u32,
                category: match block.dtype {
                    DType::Float32 | DType::Float64 => 1,
                    DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => 2,
                    _ => 0,
                },
            };
            first_part += block.output_bytes.div_ceil(PART_OUTPUT_BYTES) as u64;
            result
        })
        .collect()
}
