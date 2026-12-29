//! Runs a Granite MoE language model, as a test of the graph operators on a
//! complete model.
//!
//! ```text
//! python3 tensor-engine-llm/examples/granite/export.py granite-3.1-1b-a400m-instruct-Q8_0.gguf model
//! cargo run --release --example granite -- model 40 1318 18926 432 971
//! ```
//!
//! The arguments after the directory are the number of tokens to generate
//! and the tokens of the prompt. The graph is also written to `graph.txt`
//! in the directory, for `tensor-engine-llm/examples/granite.c`. The engine knows nothing about the model:
//! its structure is the graph built here. One execution computes
//! `(next token, new cache) = step(weights, tokens, cache)`.

use std::{error::Error, fs, time::Instant};
use tensor_engine_llm::Granite;

#[cfg(all(target_os = "linux", feature = "cuda"))]
mod profile;

// Replay fixed tokens so differences in predictions cannot change later inputs.
// The first pass warms the model. Every pass starts with an empty KV cache.
fn benchmark(
    directory: &str,
    repeats: usize,
    prompt: usize,
    tokens: &[String],
) -> Result<(), Box<dyn Error>> {
    let tokens = tokens
        .iter()
        .map(|x| x.parse())
        .collect::<Result<Vec<u32>, _>>()?;
    if repeats == 0 || prompt == 0 || prompt >= tokens.len() {
        return Err("expected repetitions, prompt and decode tokens".into());
    }
    let metadata = fs::read_to_string(format!("{directory}/model.txt"))?;
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    if metadata.starts_with("granite-q8_0-v1\n") {
        let model = tensor_engine_llm::GraniteQ8::read(&metadata, std::io::stdin().lock())?;
        let device = tensor_engine_cuda::Device::new()?;
        let budgets = std::env::var("GRANITE_CUDA_MIB")?;
        for mib in budgets.split(',') {
            let budget = mib
                .parse::<usize>()?
                .checked_mul(1024 * 1024)
                .ok_or("budget overflow")?;
            let mut session = if std::env::var_os("GRANITE_FUSED_DOWN").is_some() {
                model.cuda_session_q81_fused_down(&device, budget)?
            } else if std::env::var_os("GRANITE_ORDERED_DOWN").is_some() {
                model.cuda_session_q81_ordered_down(&device, budget)?
            } else if std::env::var_os("GRANITE_Q81").is_some() {
                model.cuda_session_q81(&device, budget)?
            } else {
                model.cuda_session(&device, budget)?
            };
            replay(repeats, prompt, &tokens, |reset, batch| {
                if reset {
                    session.reset();
                }
                let before = session.graph_counts();
                let start = Instant::now();
                let id = session.step(batch)?;
                let ns = start.elapsed().as_nanos();
                let after = session.graph_counts();
                Ok((
                    ns,
                    id,
                    session.cached_bytes(),
                    (after.0 - before.0, after.1 - before.1),
                ))
            })?;
        }
        return Ok(());
    }
    let model = Granite::read(&metadata, std::io::stdin().lock())?;
    let cuda_only = cfg!(all(target_os = "linux", feature = "cuda"))
        && std::env::var_os("GRANITE_CUDA_ONLY").is_some()
        && std::env::var_os("GRANITE_CUDA_MIB").is_some();
    if !cuda_only {
        let mut cpu = model.session();
        replay(repeats, prompt, &tokens, |reset, batch| {
            if reset {
                cpu = model.session();
            }
            let start = Instant::now();
            let id = cpu.step(batch)?;
            Ok((start.elapsed().as_nanos(), id, 0, (0, 0)))
        })?;
    }
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    if let Ok(budgets) = std::env::var("GRANITE_CUDA_MIB") {
        let mut device = tensor_engine_cuda::Device::new()?;
        let mut sizes = Vec::new();
        for mib in budgets.split(',') {
            let budget = mib
                .parse::<usize>()?
                .checked_mul(1024 * 1024)
                .ok_or("budget overflow")?;
            sizes.push(budget);
            let mut session = model.cuda_session(&mut device)?;
            replay(repeats, prompt, &tokens, |reset, batch| {
                if reset {
                    session.reset();
                }
                let before = session.graph_counts();
                let start = Instant::now();
                let id = session.step(batch, budget)?;
                let ns = start.elapsed().as_nanos();
                let after = session.graph_counts();
                Ok((
                    ns,
                    id,
                    session.cached_bytes(),
                    (after.0 - before.0, after.1 - before.1),
                ))
            })?;
        }
        if let Some(path) = std::env::var_os("GRANITE_PROFILE") {
            let file = fs::File::create_new(path)?;
            if !cuda_only {
                sizes.insert(0, 0);
            }
            profile::write(file, &model, &mut device, &sizes, prompt, &tokens)?;
        }
    }
    Ok(())
}

type Sample = (u128, u32, usize, (usize, usize));

fn replay(
    repeats: usize,
    prompt: usize,
    tokens: &[u32],
    mut step: impl FnMut(bool, &[u32]) -> Result<Sample, Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    for run in 0..=repeats {
        let mut samples = Vec::new();
        for (i, batch) in std::iter::once(&tokens[..prompt])
            .chain(tokens[prompt..].chunks(1))
            .enumerate()
        {
            samples.push(step(i == 0, batch)?);
        }
        if run != 0 {
            for (ns, id, cached, (captures, launches)) in samples {
                println!("{ns} {id} {cached} {captures} {launches}");
            }
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    if let [mode, directory, repeats, prompt, tokens @ ..] = arguments.as_slice()
        && mode == "--benchmark"
    {
        return benchmark(directory, repeats.parse()?, prompt.parse()?, tokens);
    }
    let (budget, args) = match arguments.as_slice() {
        [flag, mib, rest @ ..] if flag == "--cuda-mib" => {
            let bytes = mib
                .parse::<usize>()?
                .checked_mul(1024 * 1024)
                .ok_or("budget overflow")?;
            if !cfg!(all(target_os = "linux", feature = "cuda")) {
                return Err("--cuda-mib requires Linux and --features cuda".into());
            }
            (bytes, rest)
        }
        args => (0, args),
    };
    let [directory, count, prompt @ ..] = args else {
        return Err("usage: granite [--cuda-mib MiB] <directory> <count> <token>...".into());
    };
    let count: usize = count.parse()?;
    let tokens: Vec<u32> = prompt.iter().map(|x| x.parse()).collect::<Result<_, _>>()?;

    let metadata = fs::read_to_string(format!("{directory}/model.txt"))?;
    if count == 0 || tokens.is_empty() {
        return Err("count and prompt length must be positive".into());
    }
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    if metadata.starts_with("granite-q8_0-v1\n") {
        if budget == 0 {
            return Err("Q8_0 requires --cuda-mib".into());
        }
        let model = tensor_engine_llm::GraniteQ8::read(
            &metadata,
            fs::File::open(format!("{directory}/weights.bin"))?,
        )?;
        let device = tensor_engine_cuda::Device::new()?;
        let mut session = if std::env::var_os("GRANITE_FUSED_DOWN").is_some() {
            model.cuda_session_q81_fused_down(&device, budget)?
        } else if std::env::var_os("GRANITE_ORDERED_DOWN").is_some() {
            model.cuda_session_q81_ordered_down(&device, budget)?
        } else if std::env::var_os("GRANITE_Q81").is_some() {
            model.cuda_session_q81(&device, budget)?
        } else {
            model.cuda_session(&device, budget)?
        };
        return generate(tokens, count, |batch| session.step(batch));
    }
    let model = Granite::read(
        &metadata,
        fs::File::open(format!("{directory}/weights.bin"))?,
    )?;
    fs::write(format!("{directory}/graph.txt"), model.graph().to_string())?;
    if budget == 0 {
        let mut session = model.session();
        return generate(tokens, count, |batch| session.step(batch));
    }
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    {
        let mut device = tensor_engine_cuda::Device::new()?;
        let mut session = model.cuda_session(&mut device)?;
        generate(tokens, count, |batch| session.step(batch, budget))
    }
    #[cfg(not(all(target_os = "linux", feature = "cuda")))]
    unreachable!()
}

fn generate(
    mut tokens: Vec<u32>,
    count: usize,
    mut step: impl FnMut(&[u32]) -> Result<u32, tensor_engine_core::TensorError>,
) -> Result<(), Box<dyn Error>> {
    let prompt_len = tokens.len();
    let mut result = Vec::new();
    let mut times = Vec::new();
    for _ in 0..count {
        let start = Instant::now();
        let next = step(&tokens)?;
        times.push(start.elapsed().as_secs_f64());

        result.push(next);
        tokens = vec![next];
    }

    println!("{result:?}");
    if count == 1 {
        eprintln!("prompt: {:.3} s for {} tokens", times[0], prompt_len);
        return Ok(());
    }
    let decode = &times[1..];
    eprintln!(
        "prompt: {:.3} s for {} tokens; then {:.4} s per token",
        times[0],
        prompt_len,
        decode.iter().sum::<f64>() / decode.len() as f64
    );
    Ok(())
}
