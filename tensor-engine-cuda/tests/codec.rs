#![cfg(any(target_os = "linux", te_rocm))]
//! Decodes blocks that ClickHouse wrote in device memory, compared with the CPU.
#[path = "../../tensor-engine-cpu/tests/data/mod.rs"]
mod data;

use cudarc::driver::{CudaContext, DevicePtr, DevicePtrMut};
use data::{blocks, corrupt, hash, with_every_type, with_prefix};
use tensor_engine_core::DType;
use tensor_engine_cuda::{Decoder, EncodedBlock};

/// Decodes the blocks, each of so many bytes of values, with one call. The
/// blocks and the outputs follow one another without alignment. Returns the
/// output of each block, or `None` if it is corrupted.
fn decode(blocks: &[(Vec<u8>, DType, usize)]) -> Vec<Option<Vec<u8>>> {
    // Bytes between the outputs, to notice writes outside of them.
    const GUARD: usize = 3;
    let decoder = Decoder::new(0).unwrap();
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let data = blocks.iter().flat_map(|(block, _, _)| block).copied();
    let data = stream.clone_htod(&data.collect::<Vec<_>>()).unwrap();
    let total: usize = blocks.iter().map(|(_, _, bytes)| bytes + GUARD).sum();
    let mut output = stream.clone_htod(&vec![0xaau8; total]).unwrap();
    let mut failures = stream.clone_htod(&vec![7u32; blocks.len()]).unwrap();
    {
        let (mut from, _data) = data.device_ptr(&stream);
        let (mut to, _output) = output.device_ptr_mut(&stream);
        let arguments: Vec<_> = blocks
            .iter()
            .map(|(block, dtype, output_bytes)| {
                let argument = EncodedBlock {
                    data: from,
                    bytes: block.len(),
                    output: to,
                    output_bytes: *output_bytes,
                    dtype: *dtype,
                };
                from += block.len() as u64;
                to += (output_bytes + GUARD) as u64;
                argument
            })
            .collect();
        let mut scratch = stream
            .alloc_zeros::<u64>(Decoder::scratch_bytes(&arguments).unwrap().div_ceil(8))
            .unwrap();
        let (scratch, _scratch) = scratch.device_ptr_mut(&stream);
        let (failures, _failures) = failures.device_ptr_mut(&stream);
        // SAFETY: the buffers have these sizes, and outlive the wait below.
        unsafe { decoder.decode(&arguments, scratch, failures, stream.cu_stream()) }.unwrap();
        stream.synchronize().unwrap();
    }
    let output = stream.clone_dtoh(&output).unwrap();
    let failures = stream.clone_dtoh(&failures).unwrap();
    let mut rest = &output[..];
    blocks
        .iter()
        .zip(failures)
        .map(|((_, _, bytes), failure)| {
            let (values, next) = rest.split_at(*bytes);
            assert_eq!(next[..GUARD], [0xaa; GUARD], "a write after the output");
            rest = &next[GUARD..];
            (failure == 0).then(|| values.to_vec())
        })
        .collect()
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -p tensor-engine-cuda -- --ignored"]
fn blocks_of_clickhouse_decode_to_their_values() {
    let mut expected = Vec::new();
    let mut input = Vec::new();
    for encoded in blocks() {
        let dtype = encoded.dtype();
        if encoded.name.contains("Int64") {
            input.push((
                with_prefix(&encoded.block, encoded.decoded_bytes, &[1, 2, 3]),
                dtype,
                encoded.decoded_bytes + 3,
            ));
            expected.push((encoded.name.clone(), 3, encoded.hash));
        }
        input.push((encoded.block, dtype, encoded.decoded_bytes));
        expected.push((encoded.name, 0, encoded.hash));
    }
    for (output, (name, prefix, expected)) in decode(&input).iter().zip(expected) {
        let output = output
            .as_ref()
            .unwrap_or_else(|| panic!("{name} is corrupted"));
        assert_eq!(output[..prefix], [1, 2, 3][..prefix], "{name}");
        assert_eq!(hash(&output[prefix..]), expected, "{name}");
    }
    assert!(decode(&[]).is_empty());
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -p tensor-engine-cuda -- --ignored"]
fn corrupted_blocks_fail_as_on_the_cpu() {
    let mut input = Vec::new();
    for encoded in blocks() {
        let dtype = encoded.dtype();
        for block in corrupt(&encoded.block) {
            input.push((block, dtype, encoded.decoded_bytes));
        }
        for dtype in DType::ALL {
            input.push((encoded.block.clone(), dtype, encoded.decoded_bytes));
        }
        input.push((encoded.block, dtype, encoded.decoded_bytes + 1));
    }
    // With every type number, read with every width.
    for (block, bytes) in with_every_type() {
        for dtype in [DType::UInt8, DType::Int16, DType::UInt32, DType::Int64] {
            input.push((block.clone(), dtype, bytes));
        }
    }
    let mut failures = 0;
    for ((block, dtype, bytes), gpu) in input.iter().zip(decode(&input)) {
        let mut cpu = vec![0; *bytes];
        match (
            tensor_engine_cpu::codec::decode(block, *dtype, &mut cpu),
            gpu,
        ) {
            (Ok(()), Some(gpu)) => assert!(same(block, &cpu, &gpu), "{:x?}", &block[..32]),
            (Err(_), None) => failures += 1,
            (cpu, gpu) => panic!("{cpu:?}, {}, {:x?}", gpu.is_some(), &block[..32]),
        }
    }
    assert!(failures > 2000, "{failures}");
}

/// A changed block of `ALP` may have several exceptions for one value. Which
/// of them the GPU keeps is not defined.
fn same(block: &[u8], cpu: &[u8], gpu: &[u8]) -> bool {
    let different = cpu.iter().zip(gpu).filter(|(a, b)| a != b).count();
    different == 0 || block[0] == 0x9c && different <= 8
}

#[path = "../examples/codec/runner.rs"]
mod runner;
#[test]
#[ignore = "requires CUDA"]
fn compressed_summaries() {
    use tensor_engine_cpu::codec::summarize_plain;
    let mut cases = Vec::new();
    for b in blocks() {
        let ty = b.dtype();
        if b.name.contains("Int64") {
            cases.push((
                with_prefix(&b.block, b.decoded_bytes, &[7, 8, 9]),
                ty,
                b.decoded_bytes + 3,
            ));
        }
        cases.push((b.block[..b.block.len() - 1].to_vec(), ty, b.decoded_bytes));
        cases.push((b.block, ty, b.decoded_bytes));
    }
    for values in [
        vec![],
        vec![f64::NAN],
        vec![0., -0., f64::NAN],
        vec![f64::NEG_INFINITY, f64::INFINITY],
    ] {
        let bytes = values.len() * 8;
        let mut block = vec![0x9c, 0, 0, 0, 0, 0, 0, 0, 0, 1, 8, 0, 4];
        if bytes > 0 {
            block.push(255);
        }
        for v in values {
            block.extend(v.to_le_bytes());
        }
        let len = block.len() as u32;
        block[1..5].copy_from_slice(&len.to_le_bytes());
        block[5..9].copy_from_slice(&(bytes as u32).to_le_bytes());
        cases.push((block, DType::Float64, bytes));
    }
    let input: Vec<_> = cases
        .iter()
        .map(|(b, t, n)| (b.as_slice(), *t, *n))
        .collect();
    let expected: Vec<_> = input
        .iter()
        .map(|&(b, t, n)| {
            let mut plain = vec![0; n];
            tensor_engine_cpu::codec::decode(b, t, &mut plain)
                .ok()
                .map(|()| summarize_plain(&plain, t))
        })
        .collect();
    let decoder = Decoder::new(0).unwrap();
    for direct in [false, true] {
        let got = runner::run(&decoder, &input, direct, 1, |_, _, _, _, _| {});
        for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(a, b, "block {i} direct={direct}");
        }
    }
}
