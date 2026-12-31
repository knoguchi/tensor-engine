//! CUDA coordinator for the Metal worker. stdout is a binary protocol.
#[cfg(not(all(target_os = "linux", feature = "cuda")))]
fn main() {
    eprintln!("Linux CUDA required");
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{
        fs,
        io::{self, BufReader, BufWriter, Read, Write},
        time::Instant,
    };
    use tensor_engine_cuda::Device;
    use tensor_engine_llm::{ExternalExperts, GraniteQ8};
    struct Wire(BufWriter<io::Stdout>);
    impl ExternalExperts for Wire {
        fn record_for_replay(&self) -> bool {
            true
        }
        fn upload(
            &mut self,
            layer: usize,
            e: usize,
            h: usize,
            n: usize,
            weights: [&[u8]; 3],
        ) -> io::Result<()> {
            for v in [1, layer, e, h, n] {
                self.0.write_all(&(v as u32).to_le_bytes())?;
            }
            for data in weights {
                self.0.write_all(data)?;
            }
            Ok(())
        }
        fn compute(
            &mut self,
            layer: usize,
            ids: &[u32],
            input: &[f32],
            out: &mut [f32],
        ) -> io::Result<()> {
            for v in [2, layer, ids.len()] {
                self.0.write_all(&(v as u32).to_le_bytes())?;
            }
            for v in ids {
                self.0.write_all(&v.to_le_bytes())?;
            }
            for v in input {
                self.0.write_all(&v.to_le_bytes())?;
            }
            self.0.flush()?;
            let mut buf = vec![0; out.len() * 4];
            io::stdin().read_exact(&mut buf)?;
            for (v, bytes) in out.iter_mut().zip(buf.as_chunks::<4>().0) {
                *v = f32::from_le_bytes(*bytes);
                if !v.is_finite() {
                    return Err(io::Error::other("non-finite Metal result"));
                }
            }
            Ok(())
        }
    }
    let model = GraniteQ8::read(
        &fs::read_to_string("model/model.txt")?,
        BufReader::new(fs::File::open("model/weights.bin")?),
    )?;
    let device = Device::new()?;
    let ids: Vec<u32> = include_str!("../../benchmarks/granite/tokens.txt")
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .cycle()
        .take(256)
        .collect();
    let mut reference: Vec<tensor_engine_llm::BatchToken> = Vec::new();
    for split in [false, true] {
        let mut batch = if split {
            model.external_expert_batch(
                &device,
                1 << 30,
                Box::new(Wire(BufWriter::new(io::stdout()))),
                2,
                64,
                24,
            )?
        } else {
            model.continuous_batch(&device, 3usize << 30, 2, 64, 24)?
        };
        let mut predictions = Vec::new();
        let start = Instant::now();
        batch.submit(&ids[..17], 12, None)?;
        for i in 0..12 {
            if i == 2 {
                batch.submit(&ids[11..84], 5, None)?;
            }
            if i == 8 {
                batch.submit(&ids[3..10], 3, None)?;
            }
            predictions.extend(batch.step()?);
        }
        assert_eq!(predictions.len(), 20);
        assert_eq!(batch.active(), 0);
        assert_eq!(batch.page_stats().active, 0);
        eprintln!(
            "split={split} elapsed={:?} tokens={:?} stats={:?}",
            start.elapsed(),
            predictions.iter().map(|p| p.token).collect::<Vec<_>>(),
            batch.expert_stats()
        );
        if split {
            let matched = reference
                .iter()
                .zip(&predictions)
                .filter(|(a, b)| a == b)
                .count();
            eprintln!("matches {matched}/{}", predictions.len());
            io::stdout().write_all(&0u32.to_le_bytes())?;
            io::stdout().flush()?;
            for (a, b) in reference.iter().zip(&predictions) {
                assert_eq!((a.id, a.finished), (b.id, b.finished));
                if a.token != b.token {
                    eprintln!("difference {:?} vs {:?}", a, b);
                }
            }
            let local = batch.expert_stats()[0].routes;
            let (n, rel, worst) = batch.replay_external(&model, &device)?;
            eprintln!(
                "CUDA routes={local} Metal routes={n} relative_l2={rel} worst_route_l2={worst}"
            );
            assert_eq!(local + n as u64, 21760);
            assert!(rel.is_finite() && worst.is_finite());
        } else {
            reference = predictions;
        }
    }
    Ok(())
}
