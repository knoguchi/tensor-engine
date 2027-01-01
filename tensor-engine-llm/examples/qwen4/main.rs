//! Native text inference with a bounded cache of decoded weights.
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};
use tensor_engine_llm::qwen4::{Result, Session, Tokenizer};

// Same fixed-continuation protocol and output as benchmarks/granite/llama.cpp.
fn benchmark(model: &mut Session, input: &[u32], prompt: usize, repeats: usize) -> Result<()> {
    use std::time::Instant;
    if prompt == 0 || prompt >= input.len() || repeats == 0 {
        return Err("expected a nonempty prompt, continuation and positive repeat count".into());
    }
    let trace = std::env::var_os("TE_QWEN4_TRACE_REGIONS").is_some();
    let trace_pool = std::env::var_os("TE_QWEN4_TRACE_POOL").is_some();
    let mut timings = Vec::with_capacity(input.len() - prompt + 1);
    for _ in 0..repeats {
        model.reset();
        let start = Instant::now();
        let next = model.prefill_greedy(&input[..prompt])?;
        timings.push((start.elapsed(), next));
        for &id in &input[prompt..] {
            let start = Instant::now();
            let next = model.step_greedy(id)?;
            timings.push((start.elapsed(), next));
        }
        if trace && let Some(stats) = model.device_stats() {
            eprintln!(
                "regions {} {} {} {} {} {}",
                stats.regions.captures,
                stats.regions.replays,
                stats.regions.invalidations,
                stats.plan_hits,
                stats.device_graphs,
                stats
                    .peak_pool_bytes
                    .ok_or("missing resident pool statistics")?,
            );
        }
        if trace_pool && let Some(s) = model.pool_stats() {
            eprintln!(
                "pool {} {} {} {} {}",
                s.allocations, s.reuses, s.reserved_bytes, s.free_bytes, s.peak_reserved_bytes
            );
        }
        for (elapsed, id) in timings.drain(..) {
            println!("{} {id}", elapsed.as_nanos());
        }
        #[cfg(target_os = "macos")]
        tensor_engine_metal::flush_timeline();
    }
    eprintln!(
        "weight bytes read {}, device {:?}",
        model.bytes_read(),
        model.device_stats()
    );
    Ok(())
}

fn predict(model: &mut Session, dump: &mut Option<BufWriter<File>>, ids: &[u32]) -> Result<u32> {
    let Some(file) = dump else {
        return model.prefill_greedy(ids);
    };
    let mut last = None;
    for &token in ids {
        let scores = model.step(token, true)?.ok_or("missing logits")?;
        for score in &scores {
            file.write_all(&score.to_le_bytes())?
        }
        last = Some(scores);
    }
    Session::greedy(&last.ok_or("empty token sequence")?)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: qwen4 MODEL PROMPT [--tokens N] [--cache-mib N] [--device cpu|metal|cuda|rocm] [--device-mib N] [--hybrid] [--cuda-replay] [--ids] [--logits FILE] [--bench PROMPT_LENGTH REPEATS]")?;
    let root = Path::new(&path);
    let prompt = args.next().ok_or("missing prompt")?;
    let mut tokens = None;
    let mut cache = 256usize;
    let mut ids = false;
    let mut logits = None;
    let mut device = String::from("cpu");
    let mut device_mib = None;
    let mut hybrid = false;
    let mut replay = false;
    let mut bench = None;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--bench" => {
                bench = Some((
                    args.next().ok_or("missing prompt length")?.parse()?,
                    args.next().ok_or("missing repeats")?.parse()?,
                ))
            }
            "--device" => device = args.next().ok_or("missing device")?,
            "--device-mib" => {
                device_mib = Some(
                    args.next()
                        .ok_or("missing device budget")?
                        .parse::<usize>()?,
                )
            }
            "--cache-mib" => cache = args.next().ok_or("missing cache size")?.parse()?,
            "--tokens" => {
                tokens = Some(args.next().ok_or("missing token count")?.parse::<usize>()?)
            }
            "--logits" => logits = Some(args.next().ok_or("missing logits file")?),
            "--ids" => ids = true,
            "--hybrid" => hybrid = true,
            "--cuda-replay" => replay = true,
            _ => return Err(format!("unknown flag {flag}").into()),
        }
    }
    if replay && (device != "cuda" || hybrid) {
        return Err("--cuda-replay requires resident CUDA execution".into());
    }
    if bench.is_some() && (!ids || logits.is_some() || tokens.is_some()) {
        return Err("--bench requires --ids and excludes --tokens and --logits".into());
    }
    let tokens = tokens.unwrap_or(8);
    if tokens == 0 {
        return Err("expected a positive token count".into());
    }
    let mut model = Session::open(root, cache.checked_mul(1 << 20).ok_or("cache too large")?)?;
    let budget = device_mib
        .unwrap_or(512)
        .checked_mul(1 << 20)
        .ok_or("device budget overflow")?;
    #[cfg(any(
        target_os = "macos",
        all(target_os = "linux", any(feature = "cuda", feature = "rocm"))
    ))]
    macro_rules! on_gpu {
        ($gpu:expr) => {{
            let gpu = $gpu;
            let packed = std::env::var("TE_QWEN4_BF16_MIB")
                .ok()
                .map(|s| s.parse::<usize>())
                .transpose()?
                .unwrap_or(0)
                .checked_mul(1 << 20)
                .ok_or("BF16 cache overflow")?;
            let budget = budget
                .checked_sub(packed)
                .ok_or("BF16 cache exceeds device budget")?;
            let gpu = if packed != 0 {
                gpu.with_bf16_cache(packed)?
            } else {
                gpu
            };
            if hybrid {
                model.with_device(gpu, budget)
            } else {
                model.with_resident_device(gpu, budget)
            }
        }};
    }
    model = match device.as_str() {
        "cpu" if device_mib.is_none() && !hybrid => model,
        "cpu" => return Err("--device-mib and --hybrid require a GPU backend".into()),
        #[cfg(target_os = "macos")]
        "metal" => on_gpu!(tensor_engine_metal::Device::new()?),
        #[cfg(all(target_os = "linux", feature = "cuda"))]
        "cuda" => {
            let gpu = tensor_engine_cuda::Device::new()?;
            on_gpu!(if replay {
                gpu.with_region_replay()
            } else {
                gpu
            })
        }
        #[cfg(all(target_os = "linux", feature = "rocm"))]
        "rocm" => on_gpu!(tensor_engine_rocm::Device::new()?),
        _ => return Err(format!("device {device} unavailable in this build").into()),
    };
    if model.device_stats().is_some() {
        eprintln!("{device} budget {budget} bytes");
    }
    let (tokenizer, input) = if ids {
        (
            None,
            prompt
                .split_whitespace()
                .map(str::parse)
                .collect::<std::result::Result<Vec<u32>, _>>()?,
        )
    } else {
        let tokenizer = Tokenizer::open(root)?;
        let input = tokenizer.encode(&prompt)?;
        (Some(tokenizer), input)
    };
    if input.is_empty() {
        return Err("empty token sequence".into());
    }
    if let Some((prompt, repeats)) = bench {
        return benchmark(&mut model, &input, prompt, repeats);
    }
    let mut dump = logits
        .map(|p| File::create_new(p).map(BufWriter::new))
        .transpose()?;
    eprintln!(
        "Checkpoint {:.2} GiB, {} prompt tokens, weight cache {cache} MiB",
        model.checkpoint_bytes() as f64 / 1073741824.,
        input.len()
    );
    let mut generated = vec![];
    let mut next = predict(&mut model, &mut dump, &input)?;
    loop {
        generated.push(next);
        if generated.len() == tokens || model.is_stop(next) {
            break;
        }
        next = predict(&mut model, &mut dump, &[next])?;
    }
    if let Some(mut file) = dump {
        file.flush()?
    }
    if let Some(t) = tokenizer {
        println!("{}", t.decode(&generated)?)
    } else {
        println!("{generated:?}")
    }
    eprintln!(
        "Peak cached weights {:.2} MiB, read {:.2} GiB",
        model.peak_cache_bytes() as f64 / 1048576.,
        model.bytes_read() as f64 / 1073741824.
    );
    if let Some(stats) = model.device_stats() {
        eprintln!("{device} {stats:?}");
    }
    Ok(())
}
