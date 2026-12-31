use std::{error::Error, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn measure(n: usize, mut step: impl FnMut(&[u32]) -> Result<u32>) -> Result<()> {
    let input: Vec<_> = (0..n + 16).map(|i| (100 + i * 17 % 4000) as u32).collect();
    let start = Instant::now();
    let mut ids = vec![step(&input[..n])?];
    let prefill = start.elapsed().as_secs_f64();
    let start = Instant::now();
    for token in &input[n..] {
        ids.push(step(std::slice::from_ref(token))?);
    }
    let decode = start.elapsed().as_secs_f64();
    print!(
        "{n},{:.3},{:.3},{}",
        n as f64 / prefill,
        16. / decode,
        ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: metal_granite cpu|metal packed-directory prompt-length".into());
    }
    let meta = std::fs::read_to_string(format!("{}/model.txt", args[2]))?;
    let n: usize = args[3].parse()?;
    if n == 0 || n > u32::MAX as usize {
        return Err("invalid prompt length".into());
    }
    match args[1].as_str() {
        "cpu" => {
            let model = tensor_engine_llm::Granite::read(
                meta.strip_prefix("granite-q8_0-v1\n")
                    .ok_or("expected packed metadata")?,
                std::io::stdin().lock(),
            )?;
            let mut s = model.session();
            measure(n, |t| Ok(s.step(t)?))?;
            println!(",0,0,0,0,0");
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        "metal" => {
            let file = std::fs::File::open(format!("{}/weights.bin", args[2]))?;
            let mut model =
                tensor_engine_llm::MetalGranite::read(&meta, file, (n + 16usize).div_ceil(16), n)?;
            measure(n, |t| Ok(model.batch(&[(1, t)])?[0]))?;
            let s = model.stats();
            println!(
                ",{},{},{},{},{}",
                s.weight_bytes, s.input_bytes, s.output_bytes, s.buffer_bytes, s.dispatches
            );
        }
        _ => return Err("expected cpu or metal".into()),
    }
    Ok(())
}
