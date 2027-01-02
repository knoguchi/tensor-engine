//! Run two concurrent queries per checkpoint against a private or shared cache.
use std::{
    path::PathBuf,
    sync::{
        Barrier,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};
use tensor_engine_llm::qwen4::{Result, Session, WeightReadCache};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let first = args.next().ok_or("missing checkpoint path")?;
    let mode = args.next().ok_or("expected shared or private")?;
    let mib: usize = args
        .next()
        .ok_or("missing host cache budget in MiB")?
        .parse()?;
    let shared = match mode.as_str() {
        "shared" => true,
        "private" => false,
        _ => return Err("expected shared or private".into()),
    };
    let mut models = vec![PathBuf::from(first)];
    let mut repeats = 1;
    let mut decode = true;
    let mut device_mib = None;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--peer" => models.push(args.next().ok_or("missing peer checkpoint path")?.into()),
            "--repeats" => {
                repeats = args
                    .next()
                    .ok_or("missing repeat count")?
                    .parse::<usize>()?
            }
            "--prefill-only" => decode = false,
            "--cuda-mib" => {
                device_mib = Some(args.next().ok_or("missing CUDA budget")?.parse::<usize>()?)
            }
            _ => return Err(format!("unknown argument {flag}").into()),
        }
    }
    if repeats == 0 {
        return Err("repeats must be positive".into());
    }

    let budget = mib.checked_mul(1 << 20).ok_or("budget overflow")?;
    let clients = models.len() * 2;
    let cache = WeightReadCache::new(budget);
    let start = Barrier::new(clients);
    let failed = AtomicBool::new(false);
    println!(
        "mode,model,client,query,prefill_ns,decode_ns,first_id,next_id,logical_bytes,hits,coalesced,loads"
    );
    std::thread::scope(|scope| -> Result<()> {
        let jobs: Vec<_> = (0..clients)
            .map(|client| {
                let model = client / 2;
                let root = &models[model];
                let cache = &cache;
                let mode = &mode;
                let start = &start;
                let failed = &failed;
                scope.spawn(move || -> Result<()> {
                    let session = if shared {
                        Session::open_shared(root, cache)
                    } else {
                        Session::open(root, budget / clients)
                    };
                    let session = session.and_then(|session| configure(session, device_mib));
                    if session.is_err() {
                        failed.store(true, Ordering::Release);
                    }
                    start.wait();
                    let mut session = session?;
                    let prompt = if model.is_multiple_of(2) { 785 } else { 9625 };
                    let mut result = Ok(());
                    for query in 0..repeats {
                        if failed.load(Ordering::Acquire) {
                            break;
                        }
                        session.reset();
                        result = request(&mut session, prompt, decode).map(|r| {
                            println!(
                                "{mode},{model},{client},{query},{},{},{},{},{},{},{},{}",
                                r.prefill,
                                r.decode,
                                r.first,
                                r.next,
                                r.bytes,
                                r.hits,
                                r.coalesced,
                                r.loads,
                            );
                        });
                        if result.is_err() {
                            failed.store(true, Ordering::Release);
                        }
                        start.wait();
                    }
                    result
                })
            })
            .collect();
        for job in jobs {
            job.join().map_err(|_| "model worker panicked")??;
        }
        Ok(())
    })?;
    assert_eq!(cache.usage().bytes, 0);
    eprintln!("shared cache {:?}", cache.usage());
    Ok(())
}

fn configure(session: Session, device_mib: Option<usize>) -> Result<Session> {
    let Some(mib) = device_mib else {
        return Ok(session);
    };
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    {
        let bytes = mib.checked_mul(1 << 20).ok_or("device budget overflow")?;
        Ok(session.with_resident_device(tensor_engine_cuda::Device::new()?, bytes))
    }
    #[cfg(not(all(target_os = "linux", feature = "cuda")))]
    {
        let _ = mib;
        Err("CUDA requires a Linux build with the cuda feature".into())
    }
}

struct Request {
    prefill: u128,
    decode: u128,
    first: u32,
    next: u32,
    bytes: u64,
    hits: u64,
    coalesced: u64,
    loads: u64,
}

fn request(session: &mut Session, token: u32, decode: bool) -> Result<Request> {
    let bytes = session.bytes_read();
    let stats = session.storage_stats();
    let now = Instant::now();
    let first = session.prefill_greedy(&[token])?;
    let prefill = now.elapsed().as_nanos();
    let (decode, next) = if decode {
        let now = Instant::now();
        let next = session.step_greedy(6807)?;
        (now.elapsed().as_nanos(), next)
    } else {
        (0, 0)
    };
    let after = session.storage_stats();
    Ok(Request {
        prefill,
        decode,
        first,
        next,
        bytes: session.bytes_read() - bytes,
        hits: after.cache_hits - stats.cache_hits,
        coalesced: after.coalesced_reads - stats.coalesced_reads,
        loads: after.cache_misses - stats.cache_misses,
    })
}
