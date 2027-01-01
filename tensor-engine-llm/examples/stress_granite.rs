//! Fixed continuation shared by portable, Metal and prepared CUDA runs.
use std::{error::Error, fs, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn trial(prompt: usize, run: usize, mut step: impl FnMut(&[u32]) -> Result<u32>) -> Result<()> {
    let tokens: Vec<u32> = include_str!("../../benchmarks/granite/tokens.txt")
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .cycle()
        .take(prompt + 128)
        .collect();
    let mut predictions = Vec::with_capacity(129);
    let start = Instant::now();
    predictions.push(step(&tokens[..prompt])?);
    let pp = start.elapsed().as_nanos();
    let start = Instant::now();
    for token in tokens[prompt..].as_chunks::<1>().0 {
        predictions.push(step(token)?);
    }
    let tg = start.elapsed().as_nanos();
    println!(
        "{run},{pp},{tg},{}",
        predictions
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(" ")
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 {
        return Err("expected backend and prompt length".into());
    }
    let n: usize = args[2].parse()?;
    if !matches!(n, 128 | 4096) {
        return Err("expected 128 or 4096".into());
    }
    let meta = fs::read_to_string("model/model.txt")?;
    match args[1].as_str() {
        "cpu" => {
            let model = tensor_engine_llm::Granite::read(
                meta.strip_prefix("granite-q8_0-v1\n")
                    .ok_or("expected Q8 metadata")?,
                std::io::stdin().lock(),
            )?;
            for run in 0..3 {
                let mut s = model.session();
                trial(n, run, |t| Ok(s.step(t)?))?;
            }
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        "metal" => {
            let mut model = tensor_engine_llm::MetalGranite::read(
                &meta,
                fs::File::open("model/weights.bin")?,
                (n + 128).div_ceil(16),
                n,
            )?;
            for run in 0..6 {
                trial(n, run, |t| Ok(model.batch(&[(1, t)])?[0]))?;
                let s = model.stats();
                eprintln!(
                    "buffer_bytes={} input_bytes={} output_bytes={} weight_bytes={} dispatches={} allocations={}",
                    s.buffer_bytes,
                    s.input_bytes,
                    s.output_bytes,
                    s.weight_bytes,
                    s.dispatches,
                    model.buffer_allocations()
                );
                assert!(model.cancel(1));
            }
        }
        #[cfg(all(target_os = "linux", feature = "cuda"))]
        "cuda" | "direct" | "adaptive" => {
            let model = tensor_engine_llm::GraniteQ8::read(
                &meta,
                std::io::BufReader::new(fs::File::open("model/weights.bin")?),
            )?;
            let dev = tensor_engine_cuda::Device::new()?;
            let session = model.cuda_session_q81_ordered_down(&dev, 6usize << 30)?;
            let start = Instant::now();
            let mut s = if args[1] == "cuda" {
                session.prepare_replay(&[n], n + 128)?
            } else if args[1] == "adaptive" {
                session.prepare_adaptive(&[n], n + 128)?
            } else {
                session.prepare_direct(&[n], n + 128)?
            };
            eprintln!("prepare_ns={}", start.elapsed().as_nanos());
            for run in 0..6 {
                s.reset();
                trial(n, run, |t| Ok(s.step(t)?))?;
                let stats = s.region_stats();
                eprintln!(
                    "peak_bytes={} captures={} replays={} invalidations={}",
                    s.peak_bytes(),
                    stats.captures,
                    stats.replays,
                    stats.invalidations
                );
            }
        }
        _ => return Err("unsupported backend".into()),
    }
    Ok(())
}
