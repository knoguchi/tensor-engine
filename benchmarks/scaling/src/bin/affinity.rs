//! One product of 8192 rows on all CPUs: threads made for each batch or kept,
//! free to move or pinned.

use scaling::*;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

unsafe extern "C" {
    safe fn sched_getcpu() -> i32;
}

const ROWS: usize = 8192;
const STEP: usize = 128;
const TURNS: usize = 60;

fn main() {
    let (x, w, cpus) = (data(ROWS * N, 1, 1.0), data(N * N, 2, 1.0), cpus());
    let mut y = vec![0.0; ROWS * N];
    let shared = Shared::new(&mut y);
    let work = |row: usize| {
        let lhs = batch(&[N], &x[row * N..][..STEP * N], STEP, false);
        // SAFETY: every row belongs to one call.
        let mut out = output(unsafe { shared.part(row, STEP) }, STEP);
        tensor_engine_cpu::matmul(&lhs, &batch(&[N, N], &w, STEP, true), &mut out).unwrap();
    };
    // Counts how often a thread is on another CPU than after its last call.
    let moves = AtomicU64::new(0);
    let counted = |row: usize| {
        thread_local!(static LAST: std::cell::Cell<i32> = const { std::cell::Cell::new(-1) });
        work(row);
        let (cpu, last) = (sched_getcpu(), LAST.get());
        moves.fetch_add((last >= 0 && last != cpu) as u64, Relaxed);
        LAST.set(cpu);
    };
    println!("{} threads, {STEP} rows per call", cpus.len());
    println!(
        "{:<9}{:<8}{:>9}{:>9}{:>14}",
        "threads", "pinned", "ms", "GFLOPS", "moves/batch"
    );
    for round in 0..3 {
        for (kept, pinned) in [(false, false), (false, true), (true, false), (true, true)] {
            moves.store(0, Relaxed);
            let mut times = vec![];
            if kept {
                with_threads(&cpus, pinned, ROWS, STEP, counted, |run| {
                    times.extend((0..TURNS).map(|_| run()));
                });
            } else {
                for _ in 0..TURNS {
                    let next = AtomicUsize::new(0);
                    let start = Instant::now();
                    std::thread::scope(|scope| {
                        for &cpu in &cpus {
                            let (next, counted) = (&next, &counted);
                            scope.spawn(move || {
                                if pinned {
                                    pin(cpu);
                                }
                                loop {
                                    let row = next.fetch_add(STEP, Relaxed);
                                    if row >= ROWS {
                                        break;
                                    }
                                    counted(row);
                                }
                            });
                        }
                    });
                    times.push(start.elapsed().as_secs_f64() * 1e3);
                }
            }
            let ms = median(times);
            println!(
                "{:<9}{pinned:<8}{ms:>9.1}{:>9.0}{:>14.1}",
                if kept { "kept" } else { "new" },
                2.0 * (ROWS * N * N) as f64 / ms / 1e6,
                moves.load(Relaxed) as f64 / TURNS as f64
            );
        }
        if round < 2 {
            println!();
        }
    }
}
