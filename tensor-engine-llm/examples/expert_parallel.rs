//! Compare a sharded batch with identical unsharded scheduling.
#[cfg(not(all(target_os = "linux", feature = "cuda")))]
fn main() {
    eprintln!("Requires Linux and --features cuda");
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{fs, io::BufReader, time::Instant};
    use tensor_engine_core::ErrorCode;
    use tensor_engine_cuda::Device;
    use tensor_engine_llm::GraniteQ8;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../model");
    let model = GraniteQ8::read(
        &fs::read_to_string(dir.join("model.txt"))?,
        BufReader::new(fs::File::open(dir.join("weights.bin"))?),
    )?;
    let ids: Vec<u32> = include_str!("../../benchmarks/granite/tokens.txt")
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .cycle()
        .take(1024)
        .collect();
    let dev = Device::new()?;
    let budget = 3usize << 30;
    let rank_budget = 1usize << 30;
    assert!(
        matches!(model.continuous_batch(&dev,rank_budget,4,64,64),Err(e) if e.code()==ErrorCode::ResourceExhausted)
    );
    let ordinals = std::env::var("TE_EXPERT_PEERS").unwrap_or_else(|_| "0,0".into());
    let peers = ordinals
        .split(',')
        .map(|s| s.parse().map(|ordinal| (ordinal, rank_budget)))
        .collect::<Result<Vec<_>, _>>()?;
    let mut reference = None;
    let mut routes = None;
    let bytes = fs::metadata(dir.join("weights.bin"))?.len();
    let err = model.expert_parallel_batch(&dev, budget, &[(0, 1)], 4, 64, 64);
    assert!(matches!(err,Err(e) if e.code()==ErrorCode::ResourceExhausted));
    println!(
        "ranks,rank,ordinal,elapsed_us,tokens,expert_bytes,shared_bytes,workspace_bytes,routes,h2d_bytes,d2h_bytes,input_bytes,output_bytes"
    );
    for n in 0..=peers.len() {
        let mut batch = if n == 0 {
            model.continuous_batch(&dev, budget, 4, 64, 64)?
        } else {
            model.expert_parallel_batch(&dev, rank_budget, &peers[..n], 4, 64, 64)?
        };
        let start = Instant::now();
        let mut tokens = Vec::new();
        batch.submit(&ids[..128], 16, None)?;
        for tick in 0..20 {
            if tick == 2 {
                batch.submit(&ids[9..26], 8, None)?;
                batch.submit(&ids[28..173], 12, None)?;
                batch.submit(&ids[2..99], 4, None)?;
            }
            if tick == 3 {
                assert!(batch.cancel(3));
                batch.submit(&ids[13..45], 5, None)?;
            }
            tokens.extend(batch.step()?);
        }
        let elapsed = start.elapsed().as_micros();
        assert_eq!(tokens.len(), 41);
        assert_eq!(batch.active(), 0);
        assert_eq!(batch.page_stats().active, 0);
        if n == 0 {
            println!("1,0,0,{elapsed},{},,,,,,,,", tokens.len());
            reference = Some(tokens);
            continue;
        }
        assert_eq!(reference.as_ref().unwrap(), &tokens);
        let stats = batch.expert_stats();
        assert_eq!(
            stats
                .iter()
                .map(|s| (s.shared_bytes + s.expert_bytes) as u64)
                .sum::<u64>(),
            bytes
        );
        let total = stats.iter().map(|s| s.routes).sum::<u64>();
        assert_eq!(*routes.get_or_insert(total), total);
        assert_eq!(
            stats.iter().map(|s| s.h2d_bytes + s.d2h_bytes).sum::<u64>(),
            12 * total
        );
        assert!(stats.iter().all(|s| s.expert_bytes > 0 && s.routes > 0));
        for (rank, s) in stats.iter().enumerate() {
            println!(
                "{},{rank},{},{elapsed},{},{},{},{},{},{},{},{},{}",
                n + 1,
                s.ordinal,
                tokens.len(),
                s.expert_bytes,
                s.shared_bytes,
                s.workspace_bytes,
                s.routes,
                s.h2d_bytes,
                s.d2h_bytes,
                s.input_bytes,
                s.output_bytes
            );
        }
    }
    Ok(())
}

#[cfg(all(test, target_os = "linux", feature = "cuda"))]
#[test]
#[ignore = "requires CUDA and exported Granite Q8 weights"]
fn compare_shards() {
    main().unwrap();
}
