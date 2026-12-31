//! Compare explicit GPU decode with direct block reductions, using
//! ClickHouse fixtures. Both paths return only summaries and failure flags.
#[cfg(target_os = "linux")]
#[allow(dead_code)]
#[path = "../../tensor-engine-cpu/tests/data/mod.rs"]
mod data;
#[cfg(target_os = "linux")]
#[path = "codec/runner.rs"]
mod runner;
#[cfg(not(target_os = "linux"))]
fn main() {}
#[cfg(target_os = "linux")]
fn main() {
    use std::{hint::black_box, time::Instant};
    use tensor_engine_core::DType;
    use tensor_engine_cpu::codec::{decode, summarize, summarize_plain};
    use tensor_engine_cuda::Decoder;
    let decoder = Decoder::new(0).unwrap();
    let fixtures = data::blocks();
    println!(
        "case,device,blocks,values,compressed,decoded,mode,round,trial,ns,h2d,d2h,peak,matched"
    );
    for name in [
        "alp_std_Float64_decimal",
        "alp_std_Float32_exceptions",
        "alp_rd_Float64_split",
        "alp_rd_Float32_split_exceptions",
        "t64_byte_Int64_long",
        "t64_bit_mask_UInt64_long",
        "t64_bit_Int32_small",
        "t64_byte_mask_UInt8_long",
    ] {
        let b = fixtures.iter().find(|b| b.name == name).unwrap();
        let ty = b.dtype();
        let mut plain = vec![0; b.decoded_bytes];
        decode(&b.block, ty, &mut plain).unwrap();
        assert_eq!(data::hash(&plain), b.hash);
        let reference = summarize_plain(&plain, ty);
        assert_eq!(summarize(&b.block, ty, b.decoded_bytes).unwrap(), reference);
        let values = b.decoded_bytes / ty.width();
        for count in [1, 1024] {
            let blocks = vec![(b.block.as_slice(), ty, b.decoded_bytes); count];
            let compressed = b.block.len() * count;
            let decoded = b.decoded_bytes * count;
            for round in 0..2 {
                for direct in [round == 1, round == 0] {
                    let mode = if direct { "direct" } else { "explicit" };
                    let mut times = Vec::new();
                    let results = runner::run(
                        &decoder,
                        &blocks,
                        direct,
                        10,
                        |trial, ns, h2d, d2h, peak| {
                            if trial > 0 {
                                times.push((trial, ns, h2d, d2h, peak));
                            }
                        },
                    );
                    assert!(results.iter().all(|r| *r == Some(reference)));
                    for (trial, ns, h2d, d2h, peak) in times {
                        println!(
                            "{name},cuda,{count},{values},{compressed},{decoded},{mode},{round},{trial},{ns},{h2d},{d2h},{peak},true"
                        );
                    }
                    // The CPU reuses one output buffer across all blocks.
                    let scratch = if direct {
                        match ty {
                            DType::Float32 => 4096,
                            DType::Float64 => 8192,
                            _ => 512,
                        }
                    } else {
                        plain.len()
                    };
                    for trial in 0..10 {
                        let start = Instant::now();
                        for &(src, dtype, size) in &blocks {
                            let result = if direct {
                                summarize(black_box(src), dtype, size).unwrap()
                            } else {
                                decode(black_box(src), dtype, &mut plain).unwrap();
                                summarize_plain(&plain, dtype)
                            };
                            assert_eq!(black_box(result), reference);
                        }
                        let ns = start.elapsed().as_nanos();
                        if trial > 0 {
                            println!(
                                "{name},cpu,{count},{values},{compressed},{decoded},{mode},{round},{trial},{ns},0,0,{scratch},true"
                            );
                        }
                    }
                }
            }
        }
    }
}
