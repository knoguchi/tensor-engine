//! Compare concurrent independent sessions using the same teacher-forced inputs.
#[cfg(not(all(target_os = "linux", feature = "cuda")))]
fn main() {
    eprintln!("Requires Linux and --features cuda");
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{fs, io::BufReader, sync::Barrier, time::Instant};
    use tensor_engine_cuda::Device;
    use tensor_engine_llm::GraniteQ8;
    // A failed worker cannot leave its peers blocked at a phase barrier.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        hook(info);
        std::process::exit(1)
    }));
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
    let session = |d: &Device| {
        model
            .cuda_session_q81_ordered_down(d, 3usize << 30)
            .unwrap()
    };
    if std::env::args().any(|s| s == "--cancel") {
        let pool = model.kv_page_pool(&dev, 3)?;
        let mut a = session(&dev);
        let mut b = session(&dev);
        let first = b.step(&ids[..16])?;
        let next = b.step(&ids[16..17])?;
        b.reset();
        a.enable_paged_kv(&pool, 64)?;
        b.enable_paged_kv(&pool, 64)?;
        a.step(&ids[51..67])?;
        a.step(&ids[67..68])?;
        assert_eq!(a.graph_counts(), (1, 1));
        assert_eq!(b.step(&ids[..16])?, first);
        assert_eq!(
            b.step(&ids[16..17]).unwrap_err().code(),
            tensor_engine_core::ErrorCode::ResourceExhausted
        );
        println!("phase,active,free,reused,page_bytes");
        let check = |phase: &str, expected| {
            let s = pool.stats();
            assert_eq!((s.active, s.free, s.reused), expected);
            println!(
                "{phase},{},{},{},{}",
                s.active, s.free, s.reused, s.page_bytes
            );
        };
        check("full", (3, 0, 0));
        a.cancel();
        assert_eq!(a.kv_bytes(), 0);
        check("cancel_a", (1, 2, 0));
        assert_eq!(b.step(&ids[16..17])?, next);
        assert_eq!(a.step(&ids[..16])?, first);
        check("reuse", (3, 0, 2));
        drop(b);
        check("drop_b", (1, 2, 2));
        a.reset();
        check("reset_a", (0, 3, 2));
        pool.trim();
        check("trim", (0, 0, 2));
        return Ok(());
    }
    // Run the largest paged case separately on a shared GPU when the
    // simultaneous contiguous growth allocations exceed available VRAM.
    let large = std::env::args().any(|s| s == "--large-paged");
    let large_only = large || std::env::args().any(|s| s == "--large-both");
    let baseline = &if large {
        let mut q = session(&dev);
        let mut predictions = vec![q.step(&ids[..4096])?];
        for token in &ids[4096..] {
            predictions.push(q.step(std::slice::from_ref(token))?);
        }
        Some(predictions)
    } else {
        None
    };
    let smoke = std::env::args().any(|s| s == "--smoke");
    println!(
        "queries,prompt,trial,paged,worker,start_ns,prefill_end_ns,decode_start_ns,end_ns,kv_bytes,peak_bytes,captures,mismatches"
    );
    let epoch = Instant::now();
    let now = || epoch.elapsed().as_nanos();
    for n in [1, 2, 4] {
        if large_only && n != 4 {
            continue;
        }
        let barrier = &Barrier::new(n);
        let pool = &model.kv_page_pool(&dev, n * 264)?;
        let ids = &ids;
        std::thread::scope(|scope| {
            for worker in 0..n {
                scope.spawn(move || {
                    let dev = Device::new().unwrap();
                    let mut q = session(&dev);
                    q.step(&ids[..128]).unwrap();
                    q.step(&ids[128..129]).unwrap();
                    q.reset();
                    for p in [128usize, 512, 1024, 2048, 4096] {
                        if n == 4 && (p == 4096) != large_only {
                            continue;
                        }
                        let mut reference = baseline.clone();
                        for trial in 0..if smoke { 1 } else { 3 } {
                            for paged in [trial % 2 == 1, trial % 2 == 0] {
                                if large && !paged {
                                    continue;
                                }
                                if paged {
                                    q.enable_paged_kv(pool, p + 128).unwrap();
                                }
                                let mut predictions = Vec::with_capacity(129);
                                let before = q.graph_counts().0;
                                barrier.wait();
                                let start = now();
                                predictions.push(q.step(&ids[..p]).unwrap());
                                let pre = now();
                                barrier.wait();
                                let decode = now();
                                for token in &ids[p..p + 128] {
                                    predictions.push(q.step(std::slice::from_ref(token)).unwrap());
                                }
                                let end = now();
                                barrier.wait();
                                let expected = reference.get_or_insert_with(|| predictions.clone());
                                let diff = predictions
                                    .iter()
                                    .zip(expected.iter())
                                    .filter(|(x, y)| x != y)
                                    .count();
                                let kv = q.kv_bytes();
                                let peak = q.peak_bytes();
                                let captures = q.graph_counts().0 - before;
                                println!(
                                    "{n},{p},{trial},{paged},{worker},{start},{pre},{decode},\
                                     {end},{kv},{peak},{captures},{diff}"
                                );
                                q.disable_paged_kv();
                                barrier.wait();
                                if worker == 0 {
                                    let stats = pool.stats();
                                    assert_eq!(stats.active, 0);
                                    if paged {
                                        assert_eq!(stats.free, n * (p + 128) / 16);
                                    }
                                    pool.trim();
                                }
                                barrier.wait();
                            }
                        }
                        if smoke {
                            break;
                        }
                    }
                });
            }
        });
        if smoke {
            break;
        }
    }
    Ok(())
}
