//! Decodes blocks that ClickHouse wrote.
mod data;

use data::{blocks, corrupt, hash, with_every_type, with_prefix};
use tensor_engine_core::codec::T64Layout;
use tensor_engine_core::{DType, ErrorCode};
use tensor_engine_cpu::codec::decode;

#[test]
fn blocks_of_clickhouse_decode_to_their_values() {
    let blocks = blocks();
    assert!(blocks.len() > 200);
    for encoded in &blocks {
        let mut output = vec![0xaa; encoded.decoded_bytes];
        decode(&encoded.block, encoded.dtype(), &mut output)
            .unwrap_or_else(|e| panic!("{}: {e}", encoded.name));
        assert_eq!(hash(&output), encoded.hash, "{}", encoded.name);
    }
}

#[test]
fn values_after_a_part_of_one_decode() {
    for encoded in blocks().iter().filter(|b| b.name.contains("Int64")) {
        let block = with_prefix(&encoded.block, encoded.decoded_bytes, &[1, 2, 3]);
        let mut output = vec![0; encoded.decoded_bytes + 3];
        decode(&block, encoded.dtype(), &mut output).unwrap();
        assert_eq!(output[..3], [1, 2, 3]);
        assert_eq!(hash(&output[3..]), encoded.hash, "{}", encoded.name);
    }
}

#[test]
fn corrupted_blocks_do_not_panic() {
    let mut errors = 0;
    for encoded in &blocks() {
        let mut output = vec![0; encoded.decoded_bytes];
        for block in corrupt(&encoded.block) {
            errors += usize::from(decode(&block, encoded.dtype(), &mut output).is_err());
        }
        assert!(
            decode(
                &encoded.block[..encoded.block.len() - 1],
                encoded.dtype(),
                &mut output
            )
            .is_err()
        );
        output.pop();
        assert!(decode(&encoded.block, encoded.dtype(), &mut output).is_err());
    }
    assert!(errors > 2000, "{errors}");
    for block in [&[][..], &[0x93], &[0x82, 9, 0, 0, 0, 0, 0, 0, 0]] {
        assert!(decode(block, DType::UInt8, &mut []).is_err());
    }
}

#[test]
fn a_block_is_read_only_as_a_type_that_it_can_have() {
    for encoded in &blocks() {
        let mut output = vec![0; encoded.decoded_bytes];
        for dtype in DType::ALL {
            let correct = (dtype.width(), dtype.is_float())
                == (encoded.dtype().width(), encoded.dtype().is_float());
            let result = decode(&encoded.block, dtype, &mut output).map_err(|e| e.code());
            let expected = if correct {
                Ok(())
            } else {
                Err(ErrorCode::DTypeMismatch)
            };
            assert_eq!(result, expected, "{} as {dtype:?}", encoded.name);
        }
    }
}

/// ClickHouse wrote a block of every type number that has a layout.
#[test]
fn every_type_number_is_tested() {
    let numbers = blocks().into_iter().filter(|b| b.name.starts_with("t64"));
    let mut numbers: Vec<u8> = numbers.map(|b| b.block[9] & 0x3f).collect();
    numbers.sort_unstable();
    numbers.dedup();
    let known: Vec<u8> = (0..=u8::MAX)
        .filter(|&id| T64Layout::of(id).is_some())
        .collect();
    assert_eq!(numbers, known);
    for (block, bytes) in with_every_type() {
        let result = decode(&block, DType::UInt8, &mut vec![0; bytes]);
        let known = T64Layout::of(block[9] & 0x3f).is_some();
        assert!(known || result.is_err());
    }
}
