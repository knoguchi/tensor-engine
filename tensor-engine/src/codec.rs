//! Blocks of the column codecs `ALP` and `T64`.
use std::ffi::c_void;
use std::slice;

use tensor_engine_core::{DType, ErrorCode, TensorError};

use super::{catch, report, size, te_error};

/// A block of the codec `ALP` or `T64` as ClickHouse stores it, from the
/// method byte in its header on, and where its values go.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct te_encoded_block {
    pub data: *const c_void,
    pub byte_len: u64,
    pub output: *mut c_void,
    /// Bytes of the values, as in the header of the block.
    pub output_len: u64,
    /// What the values are read as. A block of another width is an error, and so
    /// is an integer for `ALP` or a float for `T64`.
    pub dtype: u32,
}

fn invalid(message: &str) -> TensorError {
    TensorError::new(ErrorCode::InvalidBuffer, message)
}

/// # Safety
///
/// `blocks` is null or points to `count` blocks, for all of `'a`.
unsafe fn array<'a>(
    blocks: *const te_encoded_block,
    count: u64,
) -> Result<&'a [te_encoded_block], TensorError> {
    if count == 0 {
        return Ok(&[]);
    }
    if blocks.is_null() {
        return Err(invalid("the array of blocks is null"));
    }
    // SAFETY: guaranteed by the caller.
    Ok(unsafe { slice::from_raw_parts(blocks, size(count)?) })
}

/// Decodes blocks in host memory, one after another, on the calling thread.
///
/// # Safety
///
/// `blocks` points to `count` blocks. Each has `byte_len` readable bytes and
/// `output_len` writable ones, which do not overlap. `error` is null or
/// points to writable memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_decode(
    blocks: *const te_encoded_block,
    count: u64,
    error: *mut te_error,
) -> i32 {
    let outcome = catch(|| {
        // SAFETY: guaranteed by the caller.
        for block in unsafe { array(blocks, count)? } {
            if block.data.is_null() || (block.output.is_null() && block.output_len != 0) {
                return Err(invalid("a block or its output is null"));
            }
            let (bytes, output_bytes) = (size(block.byte_len)?, size(block.output_len)?);
            // SAFETY: guaranteed by the caller.
            let data = unsafe { slice::from_raw_parts(block.data.cast::<u8>(), bytes) };
            let output = if output_bytes == 0 {
                &mut []
            } else {
                // SAFETY: guaranteed by the caller. The bytes may be
                // uninitialized for Rust, so they are written first.
                unsafe {
                    block.output.cast::<u8>().write_bytes(0, output_bytes);
                    slice::from_raw_parts_mut(block.output.cast::<u8>(), output_bytes)
                }
            };
            tensor_engine_cpu::codec::decode(data, DType::try_from(block.dtype)?, output)?;
        }
        Ok(())
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

/// The bytes of device memory that `te_decode_on_device` needs for `blocks`,
/// of which it does not read the memory that they point to. 0 on failure, and without CUDA or ROCm support.
///
/// # Safety
///
/// `blocks` points to `count` blocks.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_decode_scratch_bytes(
    blocks: *const te_encoded_block,
    count: u64,
) -> u64 {
    let mut result = 0;
    // A failure leaves 0.
    let _ = catch(|| {
        // SAFETY: guaranteed by the caller.
        result = device::scratch_bytes(unsafe { array(blocks, count)? })?;
        Ok(())
    });
    result
}

/// Queues the decoding of blocks in device memory on `cu_stream`, and does not
/// wait for it. `failures` in device memory gets a number for each block, which
/// is not 0 if the block is corrupted or of another type.
///
/// It needs no selected device, and runs at the same time as other calls.
///
/// # Safety
///
/// `blocks` points to `count` blocks in host memory, with addresses in device
/// memory. `cu_stream` is a stream of the primary context of the device
/// `index`. The device memory belongs to that context, has the sizes that the
/// arguments tell, does not overlap, and is valid until the work queued on
/// `cu_stream` when this returns is done. `error` is null or points to
/// writable memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_decode_on_device(
    index: i32,
    blocks: *const te_encoded_block,
    count: u64,
    scratch: *mut c_void,
    scratch_len: u64,
    failures: *mut u32,
    cu_stream: *mut c_void,
    error: *mut te_error,
) -> i32 {
    let outcome = catch(|| {
        let index = usize::try_from(index).map_err(|_| invalid("the device index is negative"))?;
        if cu_stream.is_null() {
            return Err(invalid("the stream is null"));
        }
        // SAFETY: guaranteed by the caller.
        unsafe {
            let blocks = array(blocks, count)?;
            if scratch_len < device::scratch_bytes(blocks)? {
                return Err(invalid("the scratch memory is too small"));
            }
            device::decode(index, blocks, scratch, failures, cu_stream)
        }
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

#[cfg(all(any(feature = "cuda", feature = "rocm"), target_os = "linux"))]
mod device {
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::sync::{Arc, Mutex};

    use crate::accelerator::{Decoder, EncodedBlock};
    use tensor_engine_core::{DType, TensorError};

    use super::super::size;
    use super::te_encoded_block;

    /// One for each device that decoded a block.
    static DECODERS: Mutex<Option<HashMap<usize, Arc<Decoder>>>> = Mutex::new(None);

    fn decoder(index: usize) -> Result<Arc<Decoder>, TensorError> {
        let mut decoders = DECODERS.lock().unwrap_or_else(|error| error.into_inner());
        let decoders = decoders.get_or_insert_default();
        if let Some(decoder) = decoders.get(&index) {
            return Ok(decoder.clone());
        }
        let decoder = Arc::new(Decoder::new(index)?);
        decoders.insert(index, decoder.clone());
        Ok(decoder)
    }

    fn blocks_of(blocks: &[te_encoded_block]) -> Result<Vec<EncodedBlock>, TensorError> {
        let block = |block: &te_encoded_block| {
            Ok(EncodedBlock {
                data: block.data as u64,
                bytes: size(block.byte_len)?,
                output: block.output as u64,
                output_bytes: size(block.output_len)?,
                dtype: DType::try_from(block.dtype)?,
            })
        };
        blocks.iter().map(block).collect()
    }

    pub fn scratch_bytes(blocks: &[te_encoded_block]) -> Result<u64, TensorError> {
        Ok(Decoder::scratch_bytes(&blocks_of(blocks)?)? as u64)
    }

    /// # Safety
    ///
    /// As for `te_decode_on_device`.
    pub unsafe fn decode(
        index: usize,
        blocks: &[te_encoded_block],
        scratch: *mut c_void,
        failures: *mut u32,
        cu_stream: *mut c_void,
    ) -> Result<(), TensorError> {
        let blocks = blocks_of(blocks)?;
        // SAFETY: guaranteed by the caller.
        unsafe { decoder(index)?.decode(&blocks, scratch as u64, failures as u64, cu_stream as _) }
    }
}

#[cfg(not(all(any(feature = "cuda", feature = "rocm"), target_os = "linux")))]
mod device {
    use std::ffi::c_void;

    use tensor_engine_core::{ErrorCode, TensorError};

    use super::te_encoded_block;

    fn unsupported() -> TensorError {
        TensorError::new(
            ErrorCode::ResourceExhausted,
            "this build has no GPU support",
        )
    }

    pub fn scratch_bytes(_: &[te_encoded_block]) -> Result<u64, TensorError> {
        Err(unsupported())
    }

    pub unsafe fn decode(
        _: usize,
        _: &[te_encoded_block],
        _: *mut c_void,
        _: *mut u32,
        _: *mut c_void,
    ) -> Result<(), TensorError> {
        Err(unsupported())
    }
}
