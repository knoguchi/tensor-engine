#![cfg(target_os = "macos")]
#[allow(dead_code)]
#[path = "../../tensor-engine-cpu/tests/data/mod.rs"]
mod data;
use tensor_engine_core::{
    DType,
    codec::{ALP, T64},
};
use tensor_engine_cpu::codec;
use tensor_engine_metal::Device;

fn compare(gpu: &Device, name: &str, block: &[u8], ty: DType, n: usize) -> u64 {
    let mut cpu = vec![0; n];
    codec::decode(block, ty, &mut cpu).unwrap();
    let mut got = vec![0xaa; n];
    let before = gpu.dispatch_count();
    gpu.decode(block, ty, &mut got).unwrap();
    let decode = gpu.dispatch_count() - before;
    assert_eq!(decode, 1);
    if let Some(i) = got.iter().zip(&cpu).position(|(a, b)| a != b) {
        panic!("{name} byte {i}: {} vs {}", got[i], cpu[i]);
    }
    let summary = gpu.summarize(block, ty, n).unwrap();
    let reduce = gpu.dispatch_count() - before - decode;
    assert_eq!(reduce, 2);
    assert_eq!(summary, codec::summarize_plain(&cpu, ty), "{name}");
    assert_eq!(summary, codec::summarize(block, ty, n).unwrap(), "{name}");
    let kind = if block[0] == T64 {
        "T64"
    } else if block[9] == 1 {
        "ALP"
    } else {
        "ALP-RD"
    };
    println!("column,{name},{kind},{ty:?},{n},{decode},{reduce},true,true");
    data::hash(&got)
}

#[test]
fn clickhouse_columns() {
    let gpu = Device::new().unwrap();
    for b in data::blocks() {
        assert_eq!(
            compare(&gpu, &b.name, &b.block, b.dtype(), b.decoded_bytes),
            b.hash
        );
        if b.block[0] == T64 && b.dtype().width() == 8 {
            let prefixed = data::with_prefix(&b.block, b.decoded_bytes, &[1, 2, 3]);
            compare(
                &gpu,
                &format!("prefix_{}", b.name),
                &prefixed,
                b.dtype(),
                b.decoded_bytes + 3,
            );
        }
        let mut truncated = b.block.clone();
        truncated.pop();
        let size = truncated.len() as u32;
        truncated[1..5].copy_from_slice(&size.to_le_bytes());
        assert!(
            gpu.summarize(&truncated, b.dtype(), b.decoded_bytes)
                .is_err()
        );
        assert!(
            gpu.decode(&truncated, b.dtype(), &mut vec![0; b.decoded_bytes])
                .is_err()
        );
    }
}

fn alp(ty: DType, count: usize, body: &[u8]) -> Vec<u8> {
    let mut block = vec![ALP];
    block.extend(((13 + body.len()) as u32).to_le_bytes());
    block.extend(((count * ty.width()) as u32).to_le_bytes());
    block.extend([1, ty.width() as u8, 0, 4]);
    block.extend(body);
    block
}

#[test]
fn decimal_rounding_and_exceptions() {
    let gpu = Device::new().unwrap();
    for ty in [DType::Float32, DType::Float64] {
        let w = ty.width();
        let max = if w == 4 { 9 } else { 18 };
        for exp in 0..=max {
            let mut body = vec![exp, max - exp, 0, 0, 64];
            body.extend(0u64.to_le_bytes());
            // 64-bit packed deltas, including halfway cases at the i64 limit.
            let mut x = 17u64;
            for i in 0..1024 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                let v = match i {
                    0 => i64::MAX as u64,
                    1 => i64::MIN as u64,
                    2 => (1 << 53) + 1,
                    3 => 1,
                    _ => x,
                };
                body.extend(v.to_le_bytes());
            }
            compare(
                &gpu,
                &format!("round_{ty:?}_{exp}"),
                &alp(ty, 1023, &body),
                ty,
                1023 * w,
            );
        }
        let sign = 1u64 << (8 * w - 1);
        let inf = if w == 4 {
            0x7f800000
        } else {
            0x7ff0000000000000
        };
        for (label, values) in [
            (
                "special",
                vec![
                    inf,
                    sign | inf,
                    inf | 123,
                    sign | inf | 1,
                    1,
                    sign | 1,
                    sign,
                    0,
                ],
            ),
            ("zeros", vec![0, sign]),
            ("nan", vec![inf | 1, sign | inf | 123]),
        ] {
            let mut body = vec![0, 0, (values.len() + 1) as u8, 0, 0];
            body.extend(0u64.to_le_bytes());
            for (i, v) in std::iter::once((0, &42u64)).chain(values.iter().enumerate()) {
                body.extend((i as u16).to_le_bytes());
                body.extend(&v.to_le_bytes()[..w]);
            }
            compare(
                &gpu,
                &format!("{label}_{ty:?}"),
                &alp(ty, values.len(), &body),
                ty,
                values.len() * w,
            );
            body[13] = 255;
            assert!(
                gpu.summarize(&alp(ty, values.len(), &body), ty, values.len() * w)
                    .is_err()
            );
        }
    }
}

#[test]
fn invalid_dictionary_and_empty_block() {
    let gpu = Device::new().unwrap();
    let ty = DType::Float32;
    // Three dictionary entries require two bits. Index 3 is invalid even
    // when a later exception overwrites the value.
    let mut body = vec![2, 3, 0, 0, 1, 0, 2, 0, 1, 0];
    body.resize(10 + 128 * (2 + 30), 0);
    body[10] = 3;
    body.extend([0; 6]);
    let mut split = alp(ty, 1, &body);
    split[9] = 0x11;
    let mut dst = [0xaa; 4];
    assert!(gpu.decode(&split, ty, &mut dst).is_err());
    assert_eq!(dst, [0xaa; 4]);
    assert!(gpu.summarize(&split, ty, 4).is_err());
    assert!(codec::summarize(&split, ty, 4).is_err());
    let before = gpu.dispatch_count();
    let empty = alp(ty, 0, &[]);
    gpu.decode(&empty, ty, &mut []).unwrap();
    assert_eq!(gpu.summarize(&empty, ty, 0).unwrap(), Default::default());
    assert_eq!(before, gpu.dispatch_count());
}
