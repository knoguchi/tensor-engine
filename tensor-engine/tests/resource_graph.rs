//! Probe real kernels, then advertise only verified signatures to the planner.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]
use std::{num::NonZeroU64, time::Instant};
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{Device, DeviceSession, Operation, execute, resources::*};

#[test]
#[ignore = "requires real GPU and host memory capacity"]
fn local_snapshot() {
    #[cfg(target_os = "macos")]
    {
        let device = tensor_engine_metal::Device::new().unwrap();
        assert!(device.has_unified_memory());
        probe(device, Backend::Metal, None);
    }
    #[cfg(target_os = "linux")]
    {
        let ctx = cudarc::driver::CudaContext::new(0).unwrap();
        let arch = ctx.compute_capability().unwrap();
        let capacity = ctx.total_mem().unwrap() as u64;
        println!("device={} compute={arch:?}", ctx.name().unwrap());
        if arch == (6, 1) {
            probe(
                tensor_engine_cuda::PascalDevice::new().unwrap(),
                Backend::Cuda,
                Some(capacity),
            );
        } else {
            probe(
                tensor_engine_cuda::Device::new().unwrap(),
                Backend::Cuda,
                Some(capacity),
            );
        }
    }
}

fn median(mut f: impl FnMut()) -> NonZeroU64 {
    f();
    let mut times = [0u64; 7];
    for ns in &mut times {
        let start = Instant::now();
        f();
        *ns = start.elapsed().as_nanos() as u64;
    }
    times.sort_unstable();
    NonZeroU64::new(times[3]).unwrap()
}

fn probe<D: Device>(mut gpu: D, kind: Backend, vram: Option<u64>) {
    let ram = std::env::var("TE_HOST_BYTES")
        .unwrap()
        .parse::<u64>()
        .unwrap();
    let worker = WorkerId {
        node: 0,
        incarnation: 1,
    };
    let host = ResourceId { worker, local: 0 };
    let device = ResourceId { worker, local: 1 };
    let mut pools = vec![];
    let mut resources = vec![];
    let mut links = vec![];
    let budget = 1 << 20;
    for (id, backend, capacity) in [(host, Backend::Cpu, Some(ram)), (device, kind, vram)] {
        let pool = PoolId {
            worker,
            local: if capacity.is_some() { id.local } else { 0 },
        };
        if let Some(bytes) = capacity {
            pools.push(MemoryPool {
                id: pool,
                capacity: bytes,
                budget,
                live: 0,
                reserved: 0,
                evictable: 0,
            });
        }
        resources.push(Resource {
            id,
            backend,
            pool,
            available: true,
            queue_ns: 0,
            capabilities: vec![],
        });
    }
    for (from, to) in [(host, device), (device, host)] {
        links.push(Link {
            from,
            to,
            transport: if vram.is_some() {
                Transport::HostDevice
            } else {
                Transport::Shared
            },
            cost: None,
            contention_domain: Some(0),
        });
    }
    let desc = TensorDescriptor::new(DType::Float32, [32, 32]);
    let x: Vec<_> = (0..1024)
        .map(|i| ((i * 13 % 31) as f32 - 15.) / 8.)
        .collect();
    let w: Vec<_> = (0..1024)
        .map(|i| ((i * 7 % 23) as f32 - 11.) / 16.)
        .collect();
    for (op, text) in [
        (
            Operation::Add,
            "(graph (per_row x Float32) (per_row y Float32) (output (add x y)))",
        ),
        (
            Operation::MatMul,
            "(graph (per_row x Float32) (shared y Float32) (output (matmul x y)))",
        ),
    ] {
        let ir: Graph = text.parse().unwrap();
        let inputs = [
            (x.as_slice(), false),
            (w.as_slice(), op == Operation::MatMul),
        ]
        .map(|(values, is_constant)| TensorBatch {
            descriptor: desc.clone(),
            rows: 1,
            is_constant,
            data: BufferView::from_slice(values),
        });
        let key = Kernel {
            operation: op,
            inputs: inputs
                .iter()
                .map(|v| KernelInput {
                    descriptor: v.descriptor.clone(),
                    is_constant: v.is_constant,
                })
                .collect(),
            output: desc.clone(),
            rows: 1,
            accumulator: DType::Float32,
        };
        let graph = ir.resolve(&[desc.clone(), desc.clone()]).unwrap();
        let mut reference = vec![f32::NAN; 1024];
        let mut actual = vec![f32::NAN; 1024];
        let cpu_ns = median(|| {
            execute(
                &graph,
                &inputs,
                &mut [TensorBatchOutput {
                    descriptor: desc.clone(),
                    rows: 1,
                    data: MutableBufferView::from_slice(&mut reference),
                }],
            )
            .unwrap()
        });
        let mut session = DeviceSession::new(&mut gpu);
        let mut plan = session
            .prepare_backend(&graph, &inputs, 1, budget as usize)
            .unwrap();
        plan.require_device().unwrap();
        assert_eq!(plan.steps().len(), 1);
        let peak = plan.resources().peak_bytes;
        let gpu_ns = median(|| {
            plan.execute(
                &inputs,
                &mut [TensorBatchOutput {
                    descriptor: desc.clone(),
                    rows: 1,
                    data: MutableBufferView::from_slice(&mut actual),
                }],
                true,
            )
            .unwrap()
        });
        drop(plan);
        assert_eq!(actual, reference);
        assert!(actual.iter().any(|&v| v != 0.));
        assert_eq!(session.resources().peak_bytes, peak);
        for (r, ns) in resources.iter_mut().zip([cpu_ns, gpu_ns]) {
            r.capabilities.push(Capability {
                key: key.clone(),
                measured_ns: Some(ns),
            });
        }
        println!(
            "probe,{kind:?},{op:?},{cpu_ns},{gpu_ns},{peak},{}",
            actual.len()
        );
    }
    let graph = ResourceGraph::new(1, pools, resources, links).unwrap();
    let key = &graph.resource(device).unwrap().capabilities[0].key;
    assert_eq!(graph.candidates(key, budget).count(), 2);
    let mut different = key.clone();
    different.inputs[1].is_constant = true;
    assert_eq!(graph.candidates(&different, 0).count(), 0);
    assert_eq!(graph.candidates(key, budget + 1).count(), 0);
    assert_eq!(graph.fits(&[(host, budget), (device, 1)]), vram.is_some());
    assert_eq!(graph.route(host, device).unwrap().len(), 1);
    println!(
        "snapshot,{kind:?},{ram},{},{},{}",
        vram.unwrap_or(0),
        graph.pools().count(),
        graph.resources().count()
    );
}
