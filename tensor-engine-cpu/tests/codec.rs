//! Decodes blocks that ClickHouse wrote.
mod data;

use data::{blocks, corrupt, hash, with_prefix};
use tensor_engine_cpu::codec::decode;

#[test]
fn blocks_of_clickhouse_decode_to_their_values() {
    let blocks = blocks();
    assert!(blocks.len() > 200);
    for encoded in &blocks {
        let mut output = vec![0xaa; encoded.decoded_bytes];
        decode(&encoded.block, &mut output).unwrap_or_else(|e| panic!("{}: {e}", encoded.name));
        assert_eq!(hash(&output), encoded.hash, "{}", encoded.name);
    }
}

#[test]
fn values_after_a_part_of_one_decode() {
    for encoded in blocks().iter().filter(|b| b.name.contains("Int64")) {
        let block = with_prefix(&encoded.block, encoded.decoded_bytes, &[1, 2, 3]);
        let mut output = vec![0; encoded.decoded_bytes + 3];
        decode(&block, &mut output).unwrap();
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
            errors += usize::from(decode(&block, &mut output).is_err());
        }
        assert!(decode(&encoded.block[..encoded.block.len() - 1], &mut output).is_err());
        output.pop();
        assert!(decode(&encoded.block, &mut output).is_err());
    }
    assert!(errors > 2000, "{errors}");
    for block in [&[][..], &[0x93], &[0x82, 9, 0, 0, 0, 0, 0, 0, 0]] {
        assert!(decode(block, &mut []).is_err());
    }
}
