//! Measure direct, existing decode-only capture and full mixed graph replay.
#[cfg(not(all(target_os = "linux", feature = "cuda")))]
fn main() {}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{fs, io::BufReader, time::Instant};
    use tensor_engine_core::ErrorCode;
    use tensor_engine_cuda::Device;
    use tensor_engine_llm::GraniteQ8;
    let model = GraniteQ8::read(
        &fs::read_to_string("model/model.txt")?,
        BufReader::new(fs::File::open("model/weights.bin")?),
    )?;
    let ids: Vec<u32> = include_str!("../../benchmarks/granite/tokens.txt")
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .cycle()
        .take(4224)
        .collect();
    let dev = Device::new()?;
    let session = || model.cuda_session_q81_ordered_down(&dev, 6usize << 30);
    if std::env::args().any(|arg| arg == "--check") {
        let mut reference = session()?;
        let mut plan = session()?.prepare_replay(&[128, 32, 128], 160)?;
        assert_eq!(plan.graph_counts(), (3, 0));
        for offset in [0, 51] {
            reference.reset();
            plan.reset();
            assert_eq!(
                plan.step(&ids[..2]).unwrap_err().code(),
                ErrorCode::InvalidBuffer
            );
            assert_eq!(
                plan.step(&[u32::MAX]).unwrap_err().code(),
                ErrorCode::IndexOutOfRange
            );
            for range in [offset..offset + 32, offset + 32..offset + 160] {
                assert_eq!(
                    plan.step(&ids[range.clone()])?,
                    reference.step(&ids[range])?
                );
            }
            assert_eq!(
                plan.step(&[1]).unwrap_err().code(),
                ErrorCode::ResourceExhausted
            );
        }
        assert_eq!(plan.graph_counts(), (3, 4));
        // Two launches for each of the two exercised shapes.
        assert_eq!(plan.region_stats().replays, 2);
        drop(plan);
        let mut adaptive = session()?.prepare_adaptive(&[128, 32], 160)?;
        for (run, offset) in [0, 51, 23].into_iter().enumerate() {
            reference.reset();
            adaptive.reset();
            assert!(adaptive.step(&ids[..2]).is_err());
            assert!(adaptive.step(&[u32::MAX]).is_err());
            for range in [offset..offset + 32, offset + 32..offset + 160] {
                assert_eq!(
                    adaptive.step(&ids[range.clone()])?,
                    reference.step(&ids[range])?
                );
            }
            let stats = adaptive.region_stats();
            assert_eq!(stats.captures, if run == 0 { 0 } else { 2 });
            assert_eq!(stats.replays, if run == 2 { 2 } else { 0 });
            assert_eq!(stats.invalidations, 0);
            assert_eq!(adaptive.graph_counts(), (stats.captures as usize, 2 * run));
            assert_eq!(
                adaptive.step(&[1]).unwrap_err().code(),
                ErrorCode::ResourceExhausted
            );
        }
        drop(reference);
        drop(adaptive);
        assert!(session()?.prepare_replay(&[1], i32::MAX as usize).is_err());
        return Ok(());
    }
    println!(
        "prompt,mode,trial,prepare_ns,prefill_ns,decode_ns,peak_bytes,captures,launches,mismatches"
    );
    for prompt in [128, 512, 1024, 2048, 4096] {
        let mut expected = None;
        for mode in ["direct", "existing", "replay"] {
            let mut old = Some(session()?);
            let start = Instant::now();
            let mut plan = match mode {
                "direct" => Some(
                    old.take()
                        .unwrap()
                        .prepare_direct(&[prompt], prompt + 128)?,
                ),
                "replay" => Some(
                    old.take()
                        .unwrap()
                        .prepare_replay(&[prompt], prompt + 128)?,
                ),
                _ => None,
            };
            let setup = start.elapsed().as_nanos();
            for trial in 0..=5 {
                if let Some(s) = &mut plan {
                    s.reset()
                } else {
                    old.as_mut().unwrap().reset()
                }
                let mut step = |tokens: &[u32]| match &mut plan {
                    Some(s) => s.step(tokens),
                    None => old.as_mut().unwrap().step(tokens),
                };
                let mut predictions = Vec::with_capacity(129);
                let start = Instant::now();
                predictions.push(step(&ids[..prompt])?);
                let pp = start.elapsed().as_nanos();
                let start = Instant::now();
                for t in ids[prompt..prompt + 128].as_chunks::<1>().0 {
                    predictions.push(step(t)?);
                }
                let tg = start.elapsed().as_nanos();
                let (peak, (captures, launches)) = if let Some(s) = &plan {
                    (s.peak_bytes(), s.graph_counts())
                } else {
                    let s = old.as_ref().unwrap();
                    (s.peak_bytes(), s.graph_counts())
                };
                let correct = expected.get_or_insert_with(|| predictions.clone());
                let mismatches = correct
                    .iter()
                    .zip(&predictions)
                    .filter(|(a, b)| a != b)
                    .count();
                println!(
                    "{prompt},{mode},{trial},{setup},{pp},{tg},{peak},{captures},{launches},{mismatches}"
                );
                assert_eq!(mismatches, 0);
                if mode == "replay" {
                    assert_eq!((captures, launches), (2, 129 * (trial + 1)));
                }
            }
        }
    }
    Ok(())
}
