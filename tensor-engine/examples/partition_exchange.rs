//! Host transport fixture. SSH carries dense little-endian f32 payloads.
//! The runtime itself has no dependency on SSH or a membership service.
#![cfg_attr(
    not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
    )),
    allow(dead_code)
)]
use std::{
    io::{Read, Write},
    process::{Command, Stdio},
};
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{
    Device, DeviceSession,
    partition::*,
    resources::*,
    streaming::{Stage, Task},
};

const M: usize = 37;
const K: usize = 31;
const N: usize = 13;

fn product<D: Device>(gpu: Option<&mut D>, a: &[f32], b: &[f32], k: usize) -> Vec<f32> {
    let desc = |shape| TensorDescriptor::new(DType::Float32, shape);
    let m = a.len() / k;
    let inputs = [
        TensorBatch {
            descriptor: desc([m, k]),
            rows: 1,
            is_constant: false,
            data: BufferView::from_slice(a),
        },
        TensorBatch {
            descriptor: desc([k, N]),
            rows: 1,
            is_constant: true,
            data: BufferView::from_slice(b),
        },
    ];
    let ir: Graph = "(graph (per_row a Float32) (shared b Float32) (output (matmul a b)))"
        .parse()
        .unwrap();
    let graph = ir
        .resolve(&inputs.each_ref().map(|x| x.descriptor.clone()))
        .unwrap();
    let mut result = vec![f32::NAN; m * N];
    let mut out = [TensorBatchOutput {
        descriptor: desc([m, N]),
        rows: 1,
        data: MutableBufferView::from_slice(&mut result),
    }];
    if let Some(gpu) = gpu {
        let mut session = DeviceSession::new(gpu);
        let mut plan = session
            .prepare_backend(&graph, &inputs, 1, 1 << 20)
            .unwrap();
        plan.require_device().unwrap();
        plan.execute(&inputs, &mut out, true).unwrap();
        drop(plan);
        drop(session);
        eprintln!("{}x{k}x{N} kernel={:?}", m, gpu.last_kernel());
    } else {
        tensor_engine_runtime::execute(&graph, &inputs, &mut out).unwrap();
    }
    result
}
fn node(node: u64, local: u32) -> ResourceId {
    ResourceId {
        worker: WorkerId {
            node,
            incarnation: 1,
        },
        local,
    }
}
fn topology() -> ResourceGraph<&'static str> {
    let mut pools = vec![];
    let mut endpoints = vec![];
    let mut links = vec![];
    for i in 0..3 {
        for local in 0..2 {
            let id = node(i, local);
            let pool = PoolId {
                worker: id.worker,
                local: if i == 0 { 0 } else { local },
            };
            if i != 0 || local == 0 {
                pools.push(MemoryPool {
                    id: pool,
                    capacity: 1 << 20,
                    budget: 1 << 20,
                    live: 0,
                    reserved: 0,
                    evictable: 0,
                });
            }
            let backend = if local == 0 {
                Backend::Cpu
            } else if i == 0 {
                Backend::Metal
            } else {
                Backend::Cuda
            };
            endpoints.push(Resource {
                id,
                backend,
                pool,
                available: true,
                queue_ns: 0,
                capabilities: vec![Capability {
                    key: "f32 product",
                    measured_ns: None,
                }],
            });
        }
        for (a, b, transport) in [
            (
                node(i, 0),
                node(i, 1),
                if i == 0 {
                    Transport::Shared
                } else {
                    Transport::HostDevice
                },
            ),
            (node(0, 0), node(i, 0), Transport::Network),
        ] {
            if a != b {
                for (from, to) in [(a, b), (b, a)] {
                    links.push(Link {
                        from,
                        to,
                        transport,
                        cost: None,
                        contention_domain: None,
                    });
                }
            }
        }
    }
    ResourceGraph::new(1, pools, endpoints, links).unwrap()
}
fn pack(src: &[f32], stride: usize, region: &Region) -> Vec<f32> {
    let mut v = Vec::new();
    for i in region.rows.clone() {
        let row = i as usize * stride;
        v.extend_from_slice(
            &src[row + region.columns.start as usize..row + region.columns.end as usize],
        );
    }
    v
}
fn read(mut src: impl Read, count: usize) -> Vec<f32> {
    let mut bytes = vec![0; count * 4];
    src.read_exact(&mut bytes).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}
fn write(mut dst: impl Write, v: &[f32]) {
    dst.write_all(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
        .unwrap();
}
fn remote(host: &str, root: &str, a: &[f32], b: &[f32], k: usize) -> Vec<f32> {
    assert!(
        root.starts_with('/')
            && root
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"/._-".contains(&b))
    );
    let m = a.len() / k;
    let prefix = if host == "black" {
        "benchmarks/performance/on-black "
    } else {
        ""
    };
    let mut child = Command::new("ssh")
        .args([
            "-T",
            host,
            &format!("cd {root} && {prefix}./exchange249 worker {m} {k}"),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    write(&mut stdin, a);
    write(&mut stdin, b);
    drop(stdin);
    let result = child.wait_with_output().unwrap();
    assert!(result.status.success());
    assert_eq!(result.stdout.len(), m * N * 4);
    read(&result.stdout[..], m * N)
}
fn run<D: Device>(mut gpu: D, args: &[String]) {
    if args.first().is_some_and(|s| s == "worker") {
        let m = args[1].parse::<usize>().unwrap();
        let k = args[2].parse::<usize>().unwrap();
        assert!((1..=M).contains(&m) && (1..=K).contains(&k));
        let mut src = std::io::stdin().lock();
        let a = read(&mut src, m * k);
        let b = read(&mut src, k * N);
        write(
            std::io::stdout().lock(),
            &product(Some(&mut gpu), &a, &b, k),
        );
        return;
    }
    let a: Vec<_> = (0..M * K)
        .map(|i| ((i * 17 % 37) as f32 - 18.) / 8.)
        .collect();
    let b: Vec<_> = (0..K * N)
        .map(|i| ((i * 7 % 19) as f32 - 9.) / 16.)
        .collect();
    let reference = product::<D>(None, &a, &b, K);
    assert_eq!(product(Some(&mut gpu), &a, &b, K), reference);
    println!("single: {} values matched CPU", reference.len());
    if args.is_empty() {
        return;
    }
    assert_eq!(args.len(), 2);
    let graph = topology();
    for split_k in [false, true] {
        let host = node(0, 0);
        let spec = Partition {
            source: host,
            sink: host,
            rows: M as u64,
            columns: N as u64,
            element_bytes: 4,
            split: Split::MatMul {
                inner: K as u64,
                weights: host,
                split_k,
            },
        };
        let task = Task {
            stage: Stage {
                execution: 1,
                stage: split_k as u64,
                snapshot: 1,
            },
            start: 0,
            end: M as u64,
        };
        let plan = spec
            .plan(
                &graph,
                task,
                &[node(0, 1), node(1, 1), node(2, 1)],
                |_| "f32 product",
            )
            .unwrap();
        let mut network = [0u64; 2];
        let mut actual = [0u64; 2];
        let start = std::time::Instant::now();
        let mut replies = vec![];
        std::thread::scope(|scope| {
            let mut pending = vec![];
            for p in plan.parts().iter().rev() {
                let x = pack(&a, K, &p.inputs[0].region);
                let w = pack(&b, N, &p.inputs[1].region);
                let k = w.len() / N;
                let i = p.worker.worker.node as usize;
                for (direction, e) in p.inputs.iter().map(|x| (0, x)).chain([(1, &p.result)]) {
                    if e.route.iter().any(|h| h.transport == Transport::Network) {
                        network[direction] += e.bytes;
                    }
                }
                if i == 0 {
                    replies.push((&p.key, product(Some(&mut gpu), &x, &w, k)));
                } else {
                    actual[0] +=
                        size_of_val(x.as_slice()) as u64 + size_of_val(w.as_slice()) as u64;
                    let expected = product::<D>(None, &x, &w, k);
                    pending.push(scope.spawn(move || {
                        let y = remote(["black", "vostro"][i - 1], &args[i - 1], &x, &w, k);
                        assert_eq!(y, expected);
                        (&p.key, y)
                    }));
                }
            }
            for job in pending {
                let result = job.join().unwrap();
                actual[1] += size_of_val(result.1.as_slice()) as u64;
                replies.push(result);
            }
        });
        let mut out = vec![f32::NAN; M * N];
        plan.merge(
            replies.iter().map(|(key, y)| (*key, y.as_slice())),
            &mut out,
            |x, y| x + y,
        )
        .unwrap();
        assert_eq!(out, reference);
        assert_eq!(actual, network);
        println!("dispatch through merge {:?}", start.elapsed());
        println!(
            "split_k={split_k} network={network:?} matched={}",
            out.len()
        );
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    #[cfg(target_os = "macos")]
    run(tensor_engine_metal::Device::new().unwrap(), &args);
    #[cfg(all(target_os = "linux", feature = "cuda", not(feature = "rocm")))]
    {
        let ctx = cudarc::driver::CudaContext::new(0).unwrap();
        eprintln!("{}", ctx.name().unwrap());
        if ctx.compute_capability().unwrap() == (6, 1) {
            run(tensor_engine_cuda::PascalDevice::new().unwrap(), &args);
        } else {
            run(tensor_engine_cuda::Device::new().unwrap(), &args);
        }
    }
    #[cfg(not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
    )))]
    {
        let _ = args;
        panic!("requires Metal or CUDA");
    }
}
