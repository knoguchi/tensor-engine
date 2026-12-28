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
    let model = Granite::read(&metadata, std::io::stdin().lock())?;
    let mut cpu = model.session();
    replay(repeats, prompt, &tokens, |reset, batch| {
        if reset {
            cpu = model.session();
        }
        let start = Instant::now();
        let id = cpu.step(batch)?;
        Ok((start.elapsed().as_nanos(), id, 0))
    })?;
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    if let Ok(budgets) = std::env::var("GRANITE_CUDA_MIB") {
        let mut device = tensor_engine_cuda::Device::new()?;
        for mib in budgets.split(',') {
            let budget = mib
                .parse::<usize>()?
                .checked_mul(1024 * 1024)
                .ok_or("budget overflow")?;
            let mut session = model.device_session(&mut device);
            replay(repeats, prompt, &tokens, |reset, batch| {
                if reset {
                    session.reset();
                }
                let start = Instant::now();
                let id = session.step(batch, budget)?;
                Ok((start.elapsed().as_nanos(), id, session.cached_bytes()))
            })?;
        }
    }
    Ok(())
}

fn replay(
    repeats: usize,
    prompt: usize,
    tokens: &[u32],
    mut step: impl FnMut(bool, &[u32]) -> Result<(u128, u32, usize), Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    for run in 0..=repeats {
        let mut samples = Vec::new();
        for (i, batch) in std::iter::once(&tokens[..prompt])
            .chain(tokens[prompt..].chunks(1))
            .enumerate()
        {
            let (ns, next, cached) = step(i == 0, batch)?;
            samples.push((ns, next, cached));
        }
        if run != 0 {
            for (ns, id, cached) in samples {
                println!("{ns} {id} {cached}");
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
    let [directory, count, prompt @ ..] = arguments.as_slice() else {
        return Err("usage: granite <directory> <count> <token>...".into());
    };
    let count: usize = count.parse()?;
    let mut tokens: Vec<u32> = prompt.iter().map(|x| x.parse()).collect::<Result<_, _>>()?;

    let metadata = fs::read_to_string(format!("{directory}/model.txt"))?;
    let model = Granite::read(
        &metadata,
        fs::File::open(format!("{directory}/weights.bin"))?,
    )?;
    fs::write(format!("{directory}/graph.txt"), model.graph().to_string())?;
    let mut session = model.session();
    if count == 0 {
        return Err("count must be positive".into());
    }
    let mut result = Vec::new();
    let mut times = Vec::new();
    for _ in 0..count {
        let start = Instant::now();
        let next = session.step(&tokens)?;
        times.push(start.elapsed().as_secs_f64());

        result.push(next);
        tokens = vec![next];
    }

    println!("{result:?}");
    if count == 1 {
        eprintln!("prompt: {:.3} s for {} tokens", times[0], prompt.len());
        return Ok(());
    }
    let decode = &times[1..];
    eprintln!(
        "prompt: {:.3} s for {} tokens; then {:.4} s per token",
        times[0],
        prompt.len(),
        decode.iter().sum::<f64>() / decode.len() as f64
    );
    Ok(())
}
