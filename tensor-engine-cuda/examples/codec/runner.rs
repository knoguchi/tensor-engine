use cudarc::driver::{CudaContext, DevicePtr, DevicePtrMut};
use std::time::Instant;
use tensor_engine_core::{DType, codec::BlockSummary};
use tensor_engine_cuda::{Decoder, EncodedBlock};

pub type Input<'a> = (&'a [u8], DType, usize);
pub fn run(
    decoder: &Decoder,
    blocks: &[Input<'_>],
    direct: bool,
    trials: usize,
    mut measure: impl FnMut(usize, u128, usize, usize, usize),
) -> Vec<Option<BlockSummary>> {
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let mut data = Vec::new();
    for (block, _, _) in blocks {
        data.extend_from_slice(block);
    }
    data.resize(data.len().next_multiple_of(8), 0);
    let count = blocks.len();
    let mut input = stream.alloc_zeros::<u8>(data.len()).unwrap();
    let plain_bytes = if direct {
        0
    } else {
        blocks.iter().map(|v| v.2).sum::<usize>()
    };
    let mut plain = if direct {
        None
    } else {
        Some(stream.alloc_zeros::<u8>(plain_bytes).unwrap())
    };
    let mut summaries = stream.alloc_zeros::<u64>(4 * count).unwrap();
    let mut failures = stream.alloc_zeros::<u32>(count).unwrap();
    let mut result = vec![0u64; 4 * count];
    let mut flags = vec![0u32; count];
    let size = |v: &Input<'_>| EncodedBlock {
        bytes: v.0.len(),
        dtype: v.1,
        output_bytes: v.2,
        data: 0,
        output: 0,
    };
    let mut args: Vec<_> = blocks.iter().map(size).collect();
    let bytes = Decoder::summary_scratch_bytes(&args).unwrap();
    let mut scratch = stream.alloc_zeros::<u64>(bytes.div_ceil(8)).unwrap();
    let down = count * (size_of::<BlockSummary>() + 4);
    let up = data.len() + count * Decoder::BLOCK_DESCRIPTOR_BYTES;
    let peak = bytes + data.len() + plain_bytes + down;
    stream.synchronize().unwrap();
    for trial in 0..trials {
        let start = Instant::now();
        stream.memcpy_htod(&data, &mut input).unwrap();
        {
            let (mut from, _a) = input.device_ptr(&stream);
            let decoded = plain.as_mut().map(|v| v.device_ptr_mut(&stream));
            let mut to = decoded.as_ref().map_or(0, |v| v.0);
            for arg in &mut args {
                arg.data = from;
                arg.output = to;
                from += arg.bytes as u64;
                if !direct {
                    to += arg.output_bytes as u64;
                }
            }
            let (out, _b) = summaries.device_ptr_mut(&stream);
            let (errors, _c) = failures.device_ptr_mut(&stream);
            let (tmp, _d) = scratch.device_ptr_mut(&stream);
            // SAFETY: all pointers are disjoint, sized above and valid until
            // the stream completes. Only direct calls omit decoded storage.
            unsafe { decoder.summarize(&args, tmp, errors, out, stream.cu_stream()) }.unwrap();
        }
        stream.memcpy_dtoh(&summaries, &mut result).unwrap();
        stream.memcpy_dtoh(&failures, &mut flags).unwrap();
        stream.synchronize().unwrap();
        measure(trial, start.elapsed().as_nanos(), up, down, peak);
    }
    result
        .as_chunks::<4>()
        .0
        .iter()
        .zip(flags)
        .map(|(v, f)| {
            (f == 0).then_some(BlockSummary {
                min_bits: v[0],
                max_bits: v[1],
                valid: v[2],
                nonzero: v[3],
            })
        })
        .collect()
}
