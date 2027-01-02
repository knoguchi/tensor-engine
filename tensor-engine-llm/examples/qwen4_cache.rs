//! Compare two concurrent queries on one local Qwen4 checkpoint.
use std::{path::Path, sync::Barrier, time::Instant};
use tensor_engine_llm::qwen4::{Result, Session, WeightReadCache};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let root = args.next().ok_or("missing checkpoint path")?;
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
    let budget = mib.checked_mul(1 << 20).ok_or("budget overflow")?;
    let cache = WeightReadCache::new(budget);
    let start = Barrier::new(2);
    println!(
        "mode,client,prefill_ns,decode_ns,first_id,next_id,logical_bytes,hits,coalesced,loads"
    );
    std::thread::scope(|scope| -> Result<()> {
        let jobs = (0..2)
            .map(|client| {
                let cache = &cache;
                let start = &start;
                let root = Path::new(&root);
                let mode = &mode;
                scope.spawn(move || -> Result<()> {
                    start.wait();
                    let mut session = if shared {
                        Session::open_shared(root, cache)?
                    } else {
                        Session::open(root, budget / 2)?
                    };
                    let now = Instant::now();
                    let first = session.prefill_greedy(&[785])?;
                    let prefill = now.elapsed().as_nanos();
                    let now = Instant::now();
                    let next = session.step_greedy(6807)?;
                    let decode = now.elapsed().as_nanos();
                    let stats = session.storage_stats();
                    println!(
                        "{mode},{client},{prefill},{decode},{first},{next},{},{},{},{}",
                        session.bytes_read(),
                        stats.cache_hits,
                        stats.coalesced_reads,
                        stats.cache_misses
                    );
                    Ok(())
                })
            })
            .collect::<Vec<_>>();
        for job in jobs {
            job.join().map_err(|_| "model worker panicked")??;
        }
        Ok(())
    })?;
    assert_eq!(cache.usage().bytes, 0);
    eprintln!("shared cache {:?}", cache.usage());
    Ok(())
}
