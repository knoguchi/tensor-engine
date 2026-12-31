#![cfg(all(target_os = "macos", feature = "metal"))]
use tensor_engine_llm::MetalGranite;

#[test]
#[ignore = "set GRANITE_Q8 to the export.py --q8 directory on Apple silicon"]
fn interleave_cancel_and_recycle() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::path::PathBuf::from(std::env::var_os("GRANITE_Q8").unwrap());
    let mut gpu = MetalGranite::read(
        &std::fs::read_to_string(dir.join("model.txt"))?,
        std::fs::File::open(dir.join("weights.bin"))?,
        3,
        32,
    )?;
    let allocated = gpu.stats().buffer_bytes;
    let a: Vec<u32> = (0..32).map(|i| 100 + i * 17).collect();
    let b: Vec<u32> = (0..16).map(|i| 200 + i * 13).collect();
    let reference = gpu.batch(&[(0, &a)])?[0];
    assert_eq!(reference, 271);
    assert!(gpu.cancel(0));
    let other = gpu.batch(&[(1, &b)])?[0];
    assert!(gpu.cancel(1));
    gpu.batch(&[(3, &a[..16])])?;
    let both = gpu.batch(&[(4, &b), (3, &a[16..17])])?;
    assert_eq!(both[0], other);
    assert_eq!(gpu.stats().live_pages, 3);
    let launches = gpu.stats().dispatches;
    assert!(gpu.batch(&[(3, &a[17..]), (4, &[1])]).is_err());
    assert!(gpu.batch(&[(3, &[1]), (3, &[1])]).is_err());
    assert!(gpu.batch(&[(3, &[u32::MAX])]).is_err());
    assert_eq!(gpu.stats().dispatches, launches);
    assert!(gpu.cancel(4));
    assert!(!gpu.cancel(4));
    assert_eq!(gpu.stats().live_pages, 2);
    assert_eq!(gpu.batch(&[(3, &a[17..]), (5, &b)])?, [reference, other]);
    assert!(gpu.cancel(3) && gpu.cancel(5));
    assert_eq!(gpu.stats().live_pages, 0);
    assert_eq!(gpu.stats().buffer_bytes, allocated);
    Ok(())
}

// The same small matrices in the exporter's two layouts. Include both
// half scales and signed codes, with F32 normalization and router weights.
#[test]
fn compare_generated_model() -> Result<(), Box<dyn std::error::Error>> {
    use std::fmt::Write;
    let mut meta = String::from(
        "parameter layers 1
parameter embedding 128
parameter heads 2
parameter kv_heads 1
parameter experts_used 3
parameter rope_base 10000
parameter rms_epsilon 0.00001
parameter attention_scale 0.125
parameter embedding_scale 2
parameter residual_scale 0.5
parameter logit_scale 1
",
    );
    let mut packed = Vec::new();
    let mut dense = Vec::new();
    let mut seed = 42u32;
    let mut code = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as i8
    };
    for (name, dims) in [
        ("token_embd", "128 37"),
        ("output_norm", "128"),
        ("blk.0.attn_norm", "128"),
        ("blk.0.attn_q", "128 128"),
        ("blk.0.attn_k", "128 64"),
        ("blk.0.attn_v", "128 64"),
        ("blk.0.attn_output", "128 128"),
        ("blk.0.ffn_norm", "128"),
        ("blk.0.ffn_gate_inp", "128 32"),
        ("blk.0.ffn_gate_exps", "32 128 64"),
        ("blk.0.ffn_up_exps", "32 128 64"),
        ("blk.0.ffn_down_exps", "32 64 128"),
    ] {
        writeln!(meta, "tensor {name}.weight {} {dims}", dense.len() / 4)?;
        let shape = dims
            .split_whitespace()
            .map(|d| d.parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        let size = shape.iter().product::<usize>();
        if shape.len() == 1 || name.ends_with("gate_inp") {
            for _ in 0..size {
                let value = if shape.len() == 1 {
                    1f32
                } else {
                    code() as f32 / 1024.
                };
                packed.extend(value.to_le_bytes());
                dense.extend(value.to_le_bytes());
            }
        } else {
            let n = shape[shape.len() - 1];
            let k = shape[shape.len() - 2];
            let codes = (0..size).map(|_| code()).collect::<Vec<_>>();
            packed.extend(codes.iter().map(|&q| q as u8));
            for _ in 0..size / 32 {
                packed.extend(0x1400u16.to_le_bytes());
            }
            for matrix in codes.chunks_exact(k * n) {
                for i in 0..k {
                    for j in 0..n {
                        dense.extend((matrix[j * k + i] as f32 / 1024.).to_le_bytes());
                    }
                }
            }
        }
    }
    let cpu = tensor_engine_llm::Granite::read(&meta, &dense[..])?;
    let mut session = cpu.session();
    let mut gpu = MetalGranite::read(&format!("granite-q8_0-v1\n{meta}"), &packed[..], 2, 16)?;
    for tokens in [
        &[1, 3, 2, 9, 4, 11, 12, 5, 6, 7, 8, 9, 10, 11, 12, 13][..],
        &[14],
        &[15, 16],
    ] {
        assert_eq!(gpu.batch(&[(0, tokens)])?, [session.step(tokens)?]);
    }
    assert_eq!(gpu.stats().weight_bytes, packed.len());
    assert_eq!(gpu.stats().live_pages, 2);
    // The last FFN gathers from two nonadjacent rows, then scatters
    // residuals to those same rows. Reorder the requests during decode.
    assert!(gpu.cancel(0));
    let mut a = cpu.session();
    let mut b = cpu.session();
    let (first, second) = (&[4, 7, 3][..], &[9, 1, 2, 8, 5][..]);
    assert_eq!(
        gpu.batch(&[(1, first), (2, second)])?,
        [a.step(first)?, b.step(second)?]
    );
    assert_eq!(
        gpu.batch(&[(2, &[14]), (1, &[5, 6])])?,
        [b.step(&[14])?, a.step(&[5, 6])?]
    );
    Ok(())
}
