//! Check staggered arrivals against independent greedy generation.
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
    let mut single = model.cuda_session_q81_ordered_down(&dev, budget)?;
    let mut generate =
        |prompt: &[u32], n: usize| -> Result<Vec<u32>, tensor_engine_core::TensorError> {
            single.reset();
            let mut tokens = vec![single.step(prompt)?];
            while tokens.len() < n {
                tokens.push(single.step(&tokens[tokens.len() - 1..])?);
            }
            Ok(tokens)
        };
    let a = &ids[..17];
    let b = &ids[11..156];
    let c = &ids[29..66];
    let expected = [generate(a, 12)?, generate(b, 4)?, vec![], generate(c, 1)?];
    let mut batch = model.continuous_batch(&dev, budget, 2, 64, 14)?;
    assert!(batch.step()?.is_empty());
    assert!(batch.submit(&[], 1, None).is_err());
    assert!(batch.submit(a, 0, None).is_err());
    assert_eq!(batch.submit(a, 12, None)?, 0);
    assert_eq!(
        batch.submit(&ids[..224], 1, None).unwrap_err().code(),
        ErrorCode::ResourceExhausted
    );
    let mut actual = [vec![], vec![], vec![], vec![]];
    for tick in 0..12 {
        match tick {
            1 => {
                assert_eq!(batch.submit(b, 4, None)?, 1);
                assert!(batch.submit(c, 1, None).is_err());
            }
            7 => {
                assert_eq!(batch.submit(&ids[8..144], 6, None)?, 2);
            }
            8 => {
                let before = batch.page_stats();
                assert!(batch.cancel(2));
                assert!(!batch.cancel(2));
                assert_eq!(before.active - batch.page_stats().active, 4);
                assert_eq!(batch.submit(c, 7, Some(expected[3][0]))?, 3);
            }
            _ => {}
        }
        for event in batch.step()? {
            let i = event.id as usize;
            actual[i].push(event.token);
            assert_eq!(event.finished, actual[i].len() == expected[i].len());
        }
    }
    assert_eq!(actual, expected);
    assert_eq!(batch.active(), 0);
    let stats = batch.page_stats();
    assert_eq!(stats.active, 0);
    assert!(stats.reused >= 7);
    eprintln!("staggered predictions matched, {stats:?}");
    drop(batch);
    let workload: Vec<_> = (0..16)
        .map(|i| {
            let p = [17, 65, 128, 31][i % 4];
            (&ids[i..i + p], [16, 32, 8, 24][i % 4])
        })
        .collect();
    let reference = workload
        .iter()
        .map(|&(prompt, n)| generate(prompt, n))
        .collect::<Result<Vec<_>, _>>()?;

    // Control for the different single-row and grouped math paths. Keep
    // one unrelated companion alive throughout each reference sequence.
    let mut isolated = Vec::new();
    let mut control = model.continuous_batch(&dev, budget, 2, 64, 24)?;
    for &(prompt, n) in &workload {
        let id = control.submit(prompt, n, None)?;
        let companion = control.submit(&ids[91..96], n + 4, None)?;
        let mut tokens = Vec::new();
        while tokens.len() < n {
            for event in control.step()? {
                if event.id == id {
                    tokens.push(event.token);
                }
            }
        }
        assert!(control.cancel(companion));
        isolated.push(tokens);
    }
    drop(control);
    println!(
        "slots,requests,generated,iterations,elapsed_us,peak_pages,reused_pages,matching_tokens,same_prefix_matches,control_matches"
    );
    for slots in [1, 2, 4, 8] {
        let mut batch = model.continuous_batch(&dev, budget, slots, 64, slots * 12)?;
        let mut submitted = 0;
        let mut iterations = 0;
        let mut outputs = vec![Vec::new(); workload.len()];
        let start = Instant::now();
        while submitted < workload.len() || batch.active() > 0 {
            while submitted < workload.len() && batch.active() < slots {
                let (prompt, n) = workload[submitted];
                assert_eq!(batch.submit(prompt, n, None)?, submitted as u64);
                submitted += 1;
            }
            for event in batch.step()? {
                outputs[event.id as usize].push(event.token);
            }
            iterations += 1;
        }
        let us = start.elapsed().as_micros();
        let generated: usize = outputs.iter().map(Vec::len).sum();
        let mut matching = 0;
        for (actual, expected) in outputs.iter().zip(&reference) {
            assert_eq!(actual.len(), expected.len());
            matching += actual.iter().zip(expected).filter(|(a, b)| a == b).count();
        }
        // Replay the actual prefix independently to distinguish a changed
        // top-1 choice from its downstream effect on greedy generation.
        let mut replay = 0;
        for ((prompt, _), actual) in workload.iter().zip(&outputs) {
            single.reset();
            let mut token = single.step(prompt)?;
            for (i, &id) in actual.iter().enumerate() {
                if token == id {
                    replay += 1;
                } else {
                    eprintln!(
                        "slots {slots} prompt {} first {} offset {i} expected {token} got {id}",
                        prompt.len(),
                        prompt[0]
                    );
                }
                if i + 1 < actual.len() {
                    token = single.step(&[id])?;
                }
            }
        }
        let control_matches = outputs
            .iter()
            .flatten()
            .zip(isolated.iter().flatten())
            .filter(|(a, b)| a == b)
            .count();
        if slots > 1 {
            assert_eq!(control_matches, generated);
        }
        assert_eq!(generated, 320);
        let stats = batch.page_stats();
        assert_eq!(stats.active, 0);
        println!(
            "{slots},{submitted},{generated},{iterations},{us},{},{},{matching},{replay},{control_matches}",
            stats.peak_active, stats.reused
        );
    }
    Ok(())
}

#[cfg(all(test, target_os = "linux", feature = "cuda"))]
#[test]
#[ignore = "requires a CUDA GPU and exported Granite Q8 weights in model/"]
fn staggered_generation() {
    main().unwrap();
}
