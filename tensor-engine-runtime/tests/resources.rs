use std::num::NonZeroU64;
use tensor_engine_runtime::resources::*;

fn id(node: u64, local: u32) -> ResourceId {
    ResourceId {
        worker: WorkerId {
            node,
            incarnation: 1,
        },
        local,
    }
}
fn pool(r: ResourceId) -> MemoryPool {
    MemoryPool {
        id: PoolId {
            worker: r.worker,
            local: r.local,
        },
        capacity: 1024,
        budget: 900,
        live: 300,
        reserved: 100,
        evictable: 200,
    }
}
fn endpoint(id: ResourceId, backend: Backend) -> Resource<&'static str> {
    Resource {
        id,
        pool: pool(id).id,
        backend,
        available: true,
        queue_ns: 0,
        capabilities: vec![],
    }
}
fn link(from: ResourceId, to: ResourceId, transport: Transport) -> Link {
    Link {
        from,
        to,
        transport,
        cost: None,
        contention_domain: None,
    }
}

#[test]
fn two_hosts_with_two_accelerators_each_and_local_storage() {
    use Backend::*;
    use Transport::{HostDevice, Network, Peer};
    let [a, x, y, b, z, w, s] = [
        id(1, 0),
        id(1, 1),
        id(1, 2),
        id(2, 0),
        id(2, 1),
        id(2, 2),
        id(1, 3),
    ];
    let mut devices = [
        endpoint(a, Cpu),
        endpoint(x, Cuda),
        endpoint(y, Cuda),
        endpoint(b, Cpu),
        endpoint(z, Rocm),
        endpoint(w, Cuda),
        endpoint(s, Storage),
    ];
    for r in &mut devices[1..6] {
        r.capabilities.push(Capability {
            key: "add",
            measured_ns: None,
        });
    }
    devices[1].capabilities[0].measured_ns = NonZeroU64::new(100);
    devices[1].queue_ns = 200;
    devices[5].available = false;
    let links = [
        link(x, y, Peer),
        link(x, a, HostDevice),
        link(a, b, Network),
        link(b, z, HostDevice),
        link(s, a, Transport::Storage),
        link(b, w, HostDevice),
        link(y, x, Peer),
    ];
    let g = ResourceGraph::new(
        42,
        [a, x, y, b, z, w, s].map(pool),
        devices.into_iter().rev(),
        links,
    )
    .unwrap();
    assert_eq!(g.generation(), 42);
    assert_eq!(
        g.candidates(&"add", 500)
            .map(|(r, _)| r.id)
            .collect::<Vec<_>>(),
        [x, y, b, z]
    );
    assert_eq!(g.candidates(&"mul", 0).count(), 0);
    assert_eq!(g.candidates(&"add", 501).count(), 0);
    assert_eq!(
        g.route(x, z)
            .unwrap()
            .iter()
            .map(|e| e.to)
            .collect::<Vec<_>>(),
        [a, b, z]
    );
    assert_eq!(g.route(s, z).unwrap().len(), 3);
    assert_eq!(g.route(x, y).unwrap().len(), 1);
    assert!(g.route(y, z).is_none()); // cannot stage through another GPU
    assert!(g.route(z, x).is_none());
    assert!(g.route(b, w).is_none());
    assert!(!g.fits(&[(w, 0)]));
    assert!(g.fits(&[(x, 500), (z, 500)]));
}

#[test]
fn shared_pool_and_worker_restart() {
    let (a, b) = (id(1, 0), id(1, 1));
    let mut gpu = endpoint(b, Backend::Metal);
    gpu.pool = pool(a).id;
    let g = ResourceGraph::new(
        1,
        [pool(a)],
        [endpoint(a, Backend::Cpu), gpu],
        [link(a, b, Transport::Shared)],
    )
    .unwrap();
    assert!(g.fits(&[(a, 300), (b, 200)]));
    assert!(!g.fits(&[(a, 300), (b, 201)]));
    assert!(!g.fits(&[(b, 1), (a, u64::MAX)]));
    let mut fresh = a;
    fresh.worker.incarnation += 1;
    let cpu = endpoint(fresh, Backend::Cpu);
    let next = ResourceGraph::new(2, [pool(fresh)], [cpu.clone()], []).unwrap();
    assert!(next.route(fresh, fresh).unwrap().is_empty());
    assert!(!next.fits(&[(a, 0)]));
    assert!(ResourceGraph::new(2, [pool(a), pool(fresh)], [cpu], []).is_err());
}

#[test]
fn rejects_inconsistent_snapshots() {
    let (a, b) = (id(1, 0), id(2, 0));
    let cpu = endpoint(a, Backend::Cpu);
    let p = pool(a);
    for bad in [
        MemoryPool { budget: 1025, ..p },
        MemoryPool {
            reserved: u64::MAX,
            ..p
        },
        MemoryPool { live: 901, ..p },
        MemoryPool {
            evictable: 301,
            ..p
        },
    ] {
        assert!(ResourceGraph::new(1, [bad], [cpu.clone()], []).is_err());
    }
    assert!(ResourceGraph::new(1, [p, p], [cpu.clone()], []).is_err());
    assert!(ResourceGraph::new(1, [p], [cpu.clone(), cpu.clone()], []).is_err());
    let mut foreign = endpoint(b, Backend::Cuda);
    foreign.pool = p.id;
    assert!(ResourceGraph::new(1, [p], [foreign], []).is_err());
    let edge = link(a, b, Transport::Network);
    assert!(ResourceGraph::new(1, [p], [cpu.clone()], [edge]).is_err());
    let pair = [cpu, endpoint(b, Backend::Cuda)];
    assert!(ResourceGraph::new(1, [p, pool(b)], pair.clone(), [edge, edge]).is_err());
    assert!(ResourceGraph::new(1, [p, pool(b)], pair, [link(a, b, Transport::Peer)]).is_err());
}
#[test]
fn unknown_and_rounded_transfer_costs() {
    let mut edge = link(id(1, 0), id(2, 0), Transport::Network);
    assert_eq!(edge.transfer_ns(1), None);
    edge.cost = Some(LinkCost {
        startup_ns: 7,
        bytes_per_second: NonZeroU64::new(3).unwrap(),
    });
    assert_eq!(edge.transfer_ns(1), Some(333333341));
    assert!(edge.transfer_ns(u64::MAX).unwrap() > u64::MAX as u128);
}

mod partitions {
    use super::*;
    use tensor_engine_runtime::{
        partition::*,
        streaming::{Stage, Task},
    };
    fn task(start: u64, end: u64) -> Task {
        Task {
            stage: Stage {
                execution: 1,
                stage: 2,
                snapshot: 3,
            },
            start,
            end,
        }
    }
    fn fixture() -> (ResourceGraph<&'static str>, [ResourceId; 3], Partition) {
        let workers = [id(0, 0), id(1, 0), id(2, 0)];
        let cpus = workers.map(|worker| {
            let mut r = endpoint(worker, Backend::Cpu);
            r.capabilities.push(Capability {
                key: "dense",
                measured_ns: None,
            });
            r
        });
        let host = workers[0];
        let links = workers[1..].iter().flat_map(|&r| {
            [
                link(host, r, Transport::Network),
                link(r, host, Transport::Network),
            ]
        });
        let graph = ResourceGraph::new(8, workers.map(pool), cpus, links).unwrap();
        (
            graph,
            workers,
            Partition {
                source: host,
                sink: host,
                rows: 11,
                columns: 1,
                element_bytes: 4,
                split: Split::Rows {
                    width: 1,
                    before: 1,
                    after: 1,
                },
            },
        )
    }

    #[test]
    fn stencil_uses_global_halos_and_preserves_nonzero_offsets() {
        let (graph, workers, spec) = fixture();
        let input: Vec<i32> = (0..11).map(|x| x * x).collect();
        let stencil =
            |x: &[i32], i: usize| x[i.saturating_sub(1)] + 2 * x[i] + x[(i + 1).min(x.len() - 1)];
        for t in [task(0, 11), task(2, 10), task(9, 11)] {
            let plan = spec.plan(&graph, t, &workers, |_| "dense").unwrap();
            assert_eq!(plan.generation(), 8);
            assert_eq!(plan.parts().len(), 3.min((t.end - t.start) as usize));
            let replies: Vec<_> = plan
                .parts()
                .iter()
                .rev()
                .map(|p| {
                    let r = &p.inputs[0].region.rows;
                    let x = &input[r.start as usize..r.end as usize];
                    let y: Vec<_> = p
                        .result
                        .region
                        .rows
                        .clone()
                        .map(|i| stencil(x, (i - r.start) as usize))
                        .collect();
                    (&p.key, y)
                })
                .collect();
            let mut y = vec![0; (t.end - t.start) as usize];
            plan.merge(
                replies.iter().map(|(k, v)| (*k, v.as_slice())),
                &mut y,
                |_, _| unreachable!(),
            )
            .unwrap();
            assert_eq!(
                y,
                (t.start..t.end)
                    .map(|i| stencil(&input, i as usize))
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn contraction_uses_logical_order_and_rejects_bad_replies_atomically() {
        let (graph, workers, mut spec) = fixture();
        spec.split = Split::MatMul {
            inner: 7,
            weights: workers[0],
            split_k: true,
        };
        let plan = spec
            .plan(&graph, task(4, 5), &workers, |_| "dense")
            .unwrap();
        let parts = plan.parts();
        let [x, y, z] = [&parts[0].key, &parts[1].key, &parts[2].key];
        assert_eq!(
            parts
                .iter()
                .map(|p| p.inputs[1].region.rows.clone())
                .collect::<Vec<_>>(),
            [0..3, 3..5, 5..7]
        );
        let mut result = [99f32];
        let mut wrong = x.clone();
        wrong.output.stage.snapshot += 1;
        let a = &[1e20f32][..];
        let b = &[-1e20f32][..];
        let c = &[3f32][..];
        for bad in [
            vec![(x, a)],
            vec![(x, a), (y, b), (x, a)],
            vec![(&wrong, a), (y, b), (z, c)],
            vec![(x, a), (y, b), (z, &[])],
        ] {
            assert!(plan.merge(bad, &mut result, |a, b| a + b).is_err());
            assert_eq!(result, [99.]);
        }
        plan.merge([(z, c), (y, b), (x, a)], &mut result, |a, b| a + b)
            .unwrap();
        assert_eq!(result, [3.]);
    }

    #[test]
    fn placement_requires_routes_support_and_joint_headroom() {
        let (graph, workers, mut spec) = fixture();
        assert!(
            spec.plan(&graph, task(0, 1), &workers, |_| "other")
                .is_err()
        );
        assert!(
            spec.plan(&graph, task(1, 1), &workers, |_| "dense")
                .is_err()
        );
        spec.source = id(42, 0);
        assert!(
            spec.plan(&graph, task(0, 11), &workers, |_| "dense")
                .is_err()
        );
        spec.source = workers[0];
        spec.columns = 20;
        assert!(
            spec.plan(&graph, task(0, 11), &workers, |_| "dense")
                .is_ok()
        );
        assert!(
            spec.plan(&graph, task(0, 11), &[workers[0]; 3], |_| "dense")
                .is_err()
        );
        spec.columns = u64::MAX;
        assert!(
            spec.plan(&graph, task(0, 11), &workers, |_| "dense")
                .is_err()
        );
    }

    #[test]
    fn uneven_products_match_unsplit_for_each_axis() {
        let (graph, workers, mut spec) = fixture();
        spec.columns = 3;
        let lhs = |i: u64, k: u64| i as i32 - k as i32;
        let rhs = |k: u64, j: u64| k as i32 + 2 * j as i32;
        let dot =
            |i, j, range: std::ops::Range<u64>| range.map(|k| lhs(i, k) * rhs(k, j)).sum::<i32>();
        let t = task(2, 9);
        for split_k in [false, true] {
            for inner in [1, 2, 7] {
                spec.split = Split::MatMul {
                    weights: workers[0],
                    inner,
                    split_k,
                };
                let plan = spec.plan(&graph, t, &workers, |_| "dense").unwrap();
                let mut replies = vec![];
                for p in plan.parts() {
                    let (a, b) = (&p.inputs[0].region, &p.inputs[1].region);
                    assert_eq!(a.columns, b.rows);
                    let mut result = vec![];
                    for i in a.rows.clone() {
                        for j in b.columns.clone() {
                            result.push(dot(i, j, a.columns.clone()));
                        }
                    }
                    replies.push((&p.key, result));
                }
                let mut out = [0; 21];
                plan.merge(
                    replies.iter().rev().map(|(k, v)| (*k, v.as_slice())),
                    &mut out,
                    |x, y| x + y,
                )
                .unwrap();
                for (i, &v) in out.iter().enumerate() {
                    assert_eq!(v, dot(t.start + i as u64 / 3, i as u64 % 3, 0..inner));
                }
            }
        }
    }
}
