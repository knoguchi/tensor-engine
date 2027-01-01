//! Compare balanced and measured placement with two persistent SSH workers.
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]
mod common;
use common::{product, read, write};
use std::{
    io::{Read, Write},
    num::NonZeroU64,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};
use tensor_engine_runtime::{
    Device,
    partition::*,
    resources::*,
    streaming::{Stage, Task},
};
const M: usize = 192;
const K: usize = 128;
const N: usize = 64;
const GRID: usize = 16;
const TTL: Duration = Duration::from_secs(30);
fn word(mut src: impl Read) -> u64 {
    let mut bytes = [0; 8];
    src.read_exact(&mut bytes).unwrap();
    u64::from_le_bytes(bytes)
}
#[cfg(all(target_os = "linux", feature = "cuda", not(feature = "rocm")))]
fn worker<D: Device>(mut gpu: D, free: u64) {
    let mut src = std::io::stdin().lock();
    let mut dst = std::io::stdout().lock();
    dst.write_all(&free.to_le_bytes()).unwrap();
    dst.flush().unwrap();
    loop {
        let m = word(&mut src) as usize;
        if m == 0 {
            return;
        }
        assert!(m <= M);
        let x = read(&mut src, m * K);
        let w = read(&mut src, K * N);
        let start = Instant::now();
        let y = product(Some(&mut gpu), &x, &w, K);
        dst.write_all(&(start.elapsed().as_nanos() as u64).to_le_bytes())
            .unwrap();
        write(&mut dst, &y);
        dst.flush().unwrap();
    }
}
struct Remote(Child);
impl Remote {
    fn new(host: &str, path: &str) -> Self {
        assert!(
            path.starts_with('/')
                && path
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"/._-".contains(&b))
        );
        let pin = if host == "black" {
            "benchmarks/performance/on-black "
        } else {
            ""
        };
        Self(
            Command::new("ssh")
                .args(["-T", host, &format!("cd {path} && {pin}./place250")])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        )
    }
    fn run(&mut self, x: &[f32], w: &[f32]) -> (u64, Vec<f32>) {
        let m = x.len() / K;
        let stdin = self.0.stdin.as_mut().unwrap();
        stdin.write_all(&(m as u64).to_le_bytes()).unwrap();
        write(&mut *stdin, x);
        write(&mut *stdin, w);
        let stdout = self.0.stdout.as_mut().unwrap();
        (word(&mut *stdout), read(stdout, m * N))
    }
    fn close(&mut self) {
        self.0
            .stdin
            .take()
            .unwrap()
            .write_all(&0u64.to_le_bytes())
            .unwrap();
        assert!(self.0.wait().unwrap().success());
    }
}
fn id(i: usize) -> ResourceId {
    ResourceId {
        worker: WorkerId {
            node: i as u64,
            incarnation: 1,
        },
        local: 0,
    }
}
fn median(mut v: Vec<u64>) -> u64 {
    v.sort_unstable();
    v[v.len() / 2]
}
fn rows(p: &Part) -> u64 {
    p.key.output.end - p.key.output.start
}
fn profile<D: Device>(
    gpu: &mut D,
    local_free: u64,
    remote: &mut [Remote],
    x: &[f32],
    w: &[f32],
    reference: &[f32],
) -> ResourceGraph<u64> {
    let mut pools = vec![];
    let mut devices = vec![];
    let mut links = vec![];
    for i in 0..3 {
        let rid = id(i);
        let free = if i == 0 {
            local_free
        } else {
            word(remote[i - 1].0.stdout.as_mut().unwrap())
        };
        let pool = PoolId {
            worker: rid.worker,
            local: 0,
        };
        pools.push(MemoryPool {
            id: pool,
            capacity: free,
            budget: free,
            live: 0,
            reserved: 0,
            evictable: 0,
        });
        let mut capabilities = vec![];
        let mut bandwidth = vec![];
        for m in (GRID..=M).step_by(GRID) {
            let a = &x[..m * K];
            let mut timing = vec![];
            let mut transfer = vec![];
            for repeat in 0..6 {
                let t = Instant::now();
                let (ns, y) = if i == 0 {
                    let y = product(Some(&mut *gpu), a, w, K);
                    (t.elapsed().as_nanos() as u64, y)
                } else {
                    remote[i - 1].run(a, w)
                };
                let total = t.elapsed().as_nanos() as u64;
                assert_eq!(y, reference[..m * N]);
                if repeat > 0 {
                    timing.push(ns);
                    transfer.push(total.saturating_sub(ns));
                }
            }
            let ns = median(timing);
            let wire = if i == 0 { 0 } else { median(transfer) };
            let bytes = ((m * (K + N) + K * N) * 4) as u64;
            if i != 0 {
                bandwidth.push(bytes * 1_000_000_000 / wire.max(1));
            }
            println!("sample,{i},{m},{ns},{wire}");
            capabilities.push(Capability {
                key: m as u64,
                measured_ns: NonZeroU64::new(ns),
            });
        }
        devices.push(Resource {
            id: rid,
            pool,
            backend: if i == 0 {
                Backend::Metal
            } else {
                Backend::Cuda
            },
            available: true,
            queue_ns: 0,
            capabilities,
        });
        let rate = if i == 0 { 0 } else { median(bandwidth) };
        println!("pool,{i},{free},{rate}");
        if i != 0 {
            for (from, to) in [(id(0), rid), (rid, id(0))] {
                links.push(Link {
                    from,
                    to,
                    transport: Transport::Network,
                    cost: Some(LinkCost {
                        startup_ns: 0,
                        bytes_per_second: NonZeroU64::new(rate).unwrap(),
                    }),
                    contention_domain: None,
                });
            }
        }
    }
    ResourceGraph::new(1, pools, devices, links).unwrap()
}
struct Fixture<'a, D> {
    gpu: &'a mut D,
    remote: &'a mut [Remote],
    x: &'a [f32],
    w: &'a [f32],
    reference: &'a [f32],
}
impl<D: Device> Fixture<'_, D> {
    fn run(&mut self, book: &Reservations<u64>, plan: &Plan) -> u64 {
        let t = Instant::now();
        let lease = book.reserve(plan, &[], TTL).unwrap();
        lease.check().unwrap();
        let mut replies = vec![];
        let x = self.x;
        let w = self.w;
        let input = |p: &Part| &x[p.key.output.start as usize * K..p.key.output.end as usize * K];
        std::thread::scope(|scope| {
            let mut jobs = vec![];
            for (i, remote) in self.remote.iter_mut().enumerate() {
                if let Some(p) = plan.parts().iter().find(|p| p.worker == id(i + 1)) {
                    jobs.push(scope.spawn(move || (&p.key, remote.run(input(p), w).1)));
                }
            }
            if let Some(p) = plan.parts().iter().find(|p| p.worker == id(0)) {
                replies.push((&p.key, product(Some(&mut *self.gpu), input(p), w, K)));
            }
            for job in jobs {
                replies.push(job.join().unwrap());
            }
        });
        lease.check().unwrap();
        let mut out = vec![f32::NAN; M * N];
        plan.merge(
            replies.iter().map(|(k, y)| (*k, y.as_slice())),
            &mut out,
            |_, _| unreachable!(),
        )
        .unwrap();
        drop(lease);
        let ns = t.elapsed().as_nanos() as u64;
        assert_eq!(out, self.reference);
        ns
    }
}
fn sizes(plan: &Plan) -> [u64; 3] {
    let mut v = [0; 3];
    for p in plan.parts() {
        v[p.worker.worker.node as usize] = rows(p);
    }
    v
}
fn payload(m: u64) -> u64 {
    (m * (K + N) as u64 + (K * N) as u64) * 4
}
fn coordinate<D: Device>(mut gpu: D, free: u64) {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert_eq!(args.len(), 2);
    let mut remotes = [
        Remote::new("black", &args[0]),
        Remote::new("vostro", &args[1]),
    ];
    let x: Vec<_> = (0..M * K)
        .map(|i| ((i * 17 % 37) as f32 - 18.) / 8.)
        .collect();
    let w: Vec<_> = (0..K * N)
        .map(|i| ((i * 7 % 19) as f32 - 9.) / 16.)
        .collect();
    let reference = product::<D>(None, &x, &w, K);
    let book = Reservations::new(profile(&mut gpu, free, &mut remotes, &x, &w, &reference));
    let workers = [id(0), id(1), id(2)];
    let task = Task {
        stage: Stage {
            execution: 1,
            stage: 0,
            snapshot: 1,
        },
        start: 0,
        end: M as u64,
    };
    let spec = Partition {
        source: id(0),
        sink: id(0),
        rows: M as u64,
        columns: N as u64,
        element_bytes: 4,
        split: Split::MatMul {
            inner: K as u64,
            weights: id(0),
            split_k: false,
        },
    };
    let mut fixture = Fixture {
        gpu: &mut gpu,
        remote: &mut remotes,
        x: &x,
        w: &w,
        reference: &reference,
    };
    let grid = NonZeroU64::new(GRID as u64).unwrap();
    let mut holds = vec![];
    for (case, limits) in [
        ("open", vec![]),
        ("local96", vec![(0, 96)]),
        ("both80", vec![(0, 80), (1, 80)]),
    ] {
        holds.clear();
        for (i, limit) in limits {
            let snap = book.snapshot();
            let background = spec
                .plan(
                    &snap,
                    Task {
                        end: GRID as u64,
                        ..task
                    },
                    &[id(i)],
                    rows,
                )
                .unwrap();
            let bytes = snap
                .pool(snap.resource(id(i)).unwrap().pool)
                .unwrap()
                .remaining()
                - payload(limit)
                - payload(GRID as u64);
            holds.push(book.reserve(&background, &[(id(i), bytes)], TTL).unwrap());
        }
        let graph = book.snapshot();
        let equal = spec.plan(&graph, task, &workers, rows).unwrap();
        let t = Instant::now();
        let selected = spec.place(&graph, task, &workers, grid, rows).unwrap();
        let planning = t.elapsed().as_nanos();
        let plans = [&equal, &selected.plan];
        let mut samples = [vec![], vec![]];
        for round in 0..10 {
            for j in 0..2 {
                let i = (j + round) % 2;
                let ns = fixture.run(&book, plans[i]);
                if round > 0 {
                    samples[i].push(ns);
                }
            }
        }
        println!(
            "case,{case},equal={:?},auto={:?},predicted_ns={},plan_ns={planning},medians_ns={:?},samples={samples:?}",
            sizes(&equal),
            sizes(&selected.plan),
            selected.finish_ns,
            samples.clone().map(median)
        );
        if !holds.is_empty() {
            let first = book.reserve(&equal, &[], TTL).unwrap();
            let before = book.snapshot();
            assert!(book.reserve(&equal, &[], TTL).is_err());
            assert!(before.pools().eq(book.snapshot().pools()));
            drop(first);
            assert!(graph.pools().eq(book.snapshot().pools()));
            println!("conflict,{case},atomic");
        }
    }
    holds.truncate(1); // keep the local competing reservation during failover
    let g = book.snapshot();
    let original = spec.plan(&g, task, &workers, rows).unwrap();
    let guard = book.reserve(&original, &[], TTL).unwrap();
    fixture.remote[0].close();
    book.fail(id(1)).unwrap();
    assert!(guard.check().is_err());
    assert!(book.reserve(&original, &[], TTL).is_err());
    drop(guard);
    assert!(g.pools().eq(book.snapshot().pools()));
    let recovery = spec
        .place(&book.snapshot(), task, &workers, grid, rows)
        .unwrap();
    let ns = fixture.run(&book, &recovery.plan);
    println!(
        "loss,black,replanned={:?},ns={ns},matched={}",
        sizes(&recovery.plan),
        reference.len()
    );
    fixture.remote[1].close();
}
#[cfg(target_os = "macos")]
fn main() {
    let gpu = tensor_engine_metal::Device::new().unwrap();
    let free = gpu.working_set_headroom();
    coordinate(gpu, free);
}
#[cfg(all(target_os = "linux", feature = "cuda", not(feature = "rocm")))]
fn main() {
    let ctx = cudarc::driver::CudaContext::new(0).unwrap();
    if ctx.compute_capability().unwrap() == (6, 1) {
        let gpu = tensor_engine_cuda::PascalDevice::new().unwrap();
        worker(gpu, ctx.mem_get_info().unwrap().0 as u64);
    } else {
        let gpu = tensor_engine_cuda::Device::new().unwrap();
        worker(gpu, ctx.mem_get_info().unwrap().0 as u64);
    }
}
#[cfg(not(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
)))]
fn main() {
    panic!("requires Metal or CUDA");
}
