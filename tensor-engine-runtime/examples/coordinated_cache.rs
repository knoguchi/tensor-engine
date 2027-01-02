//! Replay competing model working sets against real file-backed blocks.
#[cfg(target_os = "linux")]
mod benchmark {
    use std::collections::{HashMap, HashSet};
    use std::fs::File;
    use std::io::{Result, Write};
    use std::os::unix::fs::FileExt;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Barrier};
    use std::time::Instant;

    use tensor_engine_core::{ErrorCode, TensorError};
    use tensor_engine_runtime::{ReadCacheLease, ReadOutcome, SharedReadCache};

    const BLOCK: usize = 128 << 10;
    const WORKING: usize = 128;
    const WARM: usize = 24;
    const REQUESTS: usize = 96;
    const READS: usize = 8;

    enum Cache {
        Local {
            capacity: usize,
            clock: u64,
            entries: HashMap<usize, (u64, Arc<Vec<u8>>)>,
        },
        Shared(ReadCacheLease<usize, Vec<u8>>),
    }

    impl Cache {
        fn read(
            &mut self,
            key: usize,
            mut read: impl FnMut() -> Result<Vec<u8>>,
        ) -> Result<(Arc<Vec<u8>>, ReadOutcome)> {
            match self {
                Self::Local {
                    capacity,
                    clock,
                    entries,
                } => {
                    *clock += 1;
                    if let Some((last, data)) = entries.get_mut(&key) {
                        *last = *clock;
                        return Ok((data.clone(), ReadOutcome::Hit));
                    }
                    let data = Arc::new(read()?);
                    if *capacity > 0 {
                        if entries.len() == *capacity {
                            let oldest =
                                *entries.iter().min_by_key(|(_, entry)| entry.0).unwrap().0;
                            entries.remove(&oldest);
                        }
                        entries.insert(key, (*clock, data.clone()));
                    }
                    Ok((data, ReadOutcome::Loaded))
                }
                Self::Shared(lease) => lease
                    .get_or_load(
                        &key,
                        BLOCK,
                        || false,
                        || {
                            read().map_err(|e| {
                                TensorError::new(ErrorCode::InvalidBuffer, e.to_string())
                            })
                        },
                    )
                    .map_err(std::io::Error::other),
            }
        }
    }

    #[derive(Default)]
    struct Sample {
        model: usize,
        latency: Vec<u64>,
        hits: usize,
        joined: usize,
        loaded: Vec<usize>,
    }

    fn query(model: usize, i: usize) -> impl Iterator<Item = usize> {
        let start = model * WORKING;
        (0..READS).map(move |j| {
            let block = if model == 0 && i.is_multiple_of(4) {
                // Occasional colder gate blocks of the busier model.
                32 + (i * READS + j * 7) % (WORKING - 32)
            } else {
                (i * 5 + j * 3) % 24
            };
            start + block
        })
    }

    fn worker(file: &File, mut cache: Cache, model: usize, ready: &Barrier) -> Result<Sample> {
        let mut sample = Sample {
            model,
            ..Default::default()
        };
        let mut digest = 0u8;
        ready.wait();
        for i in 0..REQUESTS + WARM {
            let start = Instant::now();
            for key in query(model, i) {
                let (data, outcome) = cache.read(key, || {
                    let mut data = vec![0u8; BLOCK];
                    file.read_exact_at(&mut data, (key * BLOCK) as u64)?;
                    Ok(data)
                })?;
                digest ^= data[(i * 131) % BLOCK];
                if i >= WARM {
                    match outcome {
                        ReadOutcome::Hit => sample.hits += 1,
                        ReadOutcome::Coalesced => sample.joined += 1,
                        ReadOutcome::Loaded | ReadOutcome::Bypassed => sample.loaded.push(key),
                    }
                }
            }
            if i >= WARM {
                sample.latency.push(start.elapsed().as_nanos() as u64);
            }
        }
        std::hint::black_box(digest);
        Ok(sample)
    }

    fn run(
        file: &File,
        models: usize,
        clients: usize,
        budget: usize,
        shared: bool,
    ) -> Result<Vec<Sample>> {
        let pool = Arc::new(SharedReadCache::new(budget));
        let ready = Barrier::new(clients);
        let models_for_workers = (0..clients)
            .map(|i| (i + models).saturating_sub(clients))
            .collect::<Vec<_>>();
        // Keep loaded models registered until every worker has finished.
        let _models: Vec<_> = (0..models)
            .filter(|_| shared)
            .map(|model| pool.register(PathBuf::from(model.to_string())))
            .collect();
        // Register all namespaces before the first query. One model can have
        // more query workers while the other models still get a byte share.
        let caches = models_for_workers
            .iter()
            .map(|&model| {
                if shared {
                    Cache::Shared(pool.register(PathBuf::from(model.to_string())))
                } else {
                    Cache::Local {
                        capacity: budget / clients / BLOCK,
                        clock: 0,
                        entries: HashMap::new(),
                    }
                }
            })
            .collect::<Vec<_>>();
        let samples = std::thread::scope(|scope| {
            let handles: Vec<_> = caches
                .into_iter()
                .zip(models_for_workers)
                .map(|(cache, model)| {
                    let ready = &ready;
                    scope.spawn(move || worker(file, cache, model, ready))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Result<Vec<_>>>()
        })?;
        assert!(pool.usage().peak_bytes <= budget);
        Ok(samples)
    }

    pub fn main() -> Result<()> {
        let mut args = std::env::args_os().skip(1);
        let fixture = args.next().expect("read-only weight file");
        let focus = args.next().is_some_and(|arg| arg == "--focus");
        let file = File::open(Path::new(&fixture))?;
        const CASES: [(usize, usize); 8] = [
            (1, 1),
            (1, 4),
            (2, 2),
            (2, 4),
            (2, 8),
            (4, 4),
            (4, 8),
            (4, 16),
        ];
        assert!(file.metadata()?.len() >= (4 * WORKING * BLOCK) as u64);
        // Warm this identical file range for both policies. Read bytes below
        // count application reads, independent of the OS page cache.
        let mut block = vec![0; BLOCK];
        for key in 0..4 * WORKING {
            file.read_exact_at(&mut block, (key * BLOCK) as u64)?;
        }
        let mut out = std::io::BufWriter::new(std::io::stdout().lock());
        writeln!(
            out,
            "models,clients,budget_mib,round,policy,model,queries,hits,coalesced,reads,unique_reads,request_ns,p95_ns"
        )?;
        for (models, clients) in CASES {
            for mib in [4, 8, 16] {
                if focus && (models, clients, mib) != (4, 16, 8) {
                    continue;
                }
                for round in 0..4 {
                    for shared in [round % 2 != 0, round % 2 == 0] {
                        let rows = run(&file, models, clients, mib << 20, shared)?;
                        for model in 0..models {
                            let workers: Vec<_> =
                                rows.iter().filter(|r| r.model == model).collect();
                            let hits = workers.iter().map(|r| r.hits).sum::<usize>();
                            let joined = workers.iter().map(|r| r.joined).sum::<usize>();
                            let reads = workers.iter().map(|r| r.loaded.len()).sum::<usize>();
                            let unique = workers
                                .iter()
                                .flat_map(|r| &r.loaded)
                                .collect::<HashSet<_>>()
                                .len();
                            let mut latency: Vec<_> =
                                workers.iter().flat_map(|r| &r.latency).copied().collect();
                            latency.sort_unstable();
                            let total = latency.iter().sum::<u64>();
                            let queries = latency.len();
                            let p95 = latency[(queries * 95).div_ceil(100) - 1];
                            assert_eq!(queries * READS, hits + joined + reads);
                            let policy = if shared { "shared" } else { "private" };
                            writeln!(
                                out,
                                "{models},{clients},{mib},{round},{policy},{model},{queries},{hits},{joined},{reads},{unique},{total},{p95}"
                            )?;
                        }
                    }
                }
                out.flush()?;
            }
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn main() -> std::io::Result<()> {
    benchmark::main()
}

#[cfg(not(target_os = "linux"))]
fn main() {}
