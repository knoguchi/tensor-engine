use std::{num::NonZeroU64, time::Duration};
use tensor_engine_runtime::{
    partition::*,
    resources::*,
    streaming::{Stage, Task},
};
fn id(i: u64) -> ResourceId {
    ResourceId {
        worker: WorkerId {
            node: i,
            incarnation: 1,
        },
        local: 0,
    }
}
fn pool(i: u64) -> PoolId {
    PoolId {
        worker: id(i).worker,
        local: 0,
    }
}
fn task(end: u64) -> Task {
    Task {
        start: 0,
        end,
        stage: Stage {
            execution: 10,
            stage: 3,
            snapshot: 4,
        },
    }
}
fn spec() -> Partition {
    Partition {
        source: id(0),
        sink: id(0),
        rows: 20,
        columns: 1,
        element_bytes: 4,
        split: Split::Rows {
            width: 1,
            before: 0,
            after: 0,
        },
    }
}
fn n(p: &Part) -> u64 {
    p.key.output.end - p.key.output.start
}
fn topology(limits: [u64; 3], startup: u64) -> ResourceGraph<u64> {
    let nodes = [0, 1, 2];
    let pools = nodes.map(|i| MemoryPool {
        id: pool(i),
        capacity: 256,
        budget: limits[i as usize],
        live: 0,
        reserved: 0,
        evictable: 0,
    });
    let resources = nodes.map(|i| Resource {
        id: id(i),
        pool: pool(i),
        backend: Backend::Cpu,
        available: true,
        queue_ns: i * 3,
        capabilities: (1..=20)
            .map(|m| Capability {
                key: m,
                measured_ns: NonZeroU64::new(m * [49, 7, 11][i as usize]),
            })
            .collect(),
    });
    let links = [1, 2]
        .into_iter()
        .flat_map(|i| [(id(0), id(i)), (id(i), id(0))])
        .map(|(from, to)| Link {
            from,
            to,
            transport: Transport::Network,
            cost: Some(LinkCost {
                startup_ns: startup,
                bytes_per_second: NonZeroU64::new(1_000_000_000).unwrap(),
            }),
            contention_domain: None,
        });
    ResourceGraph::new(7, pools, resources, links).unwrap()
}
fn place(g: &ResourceGraph<u64>, m: u64) -> Placement {
    spec()
        .place(g, task(m), &[id(0), id(1), id(2)], NonZeroU64::MIN, n)
        .unwrap()
}
#[test]
fn matches_exhaustive_including_skipped_workers_queue_and_links() {
    for limits in [[160; 3], [16, 56, 128], [24, 120, 8]] {
        for startup in [0, 20, 1000] {
            let g = topology(limits, startup);
            for m in 1..=16 {
                let mut best = u128::MAX;
                for a in 0..=m {
                    for b in 0..=m - a {
                        let c = m - a - b;
                        if [a, b, c].iter().zip(limits).any(|(v, limit)| v * 8 > limit) {
                            continue;
                        }
                        let remote = |v, rate, queue| {
                            if v == 0 {
                                0
                            } else {
                                2 * startup + v * 8 + rate * v + queue
                            }
                        };
                        best =
                            best.min((a * 49).max(remote(b, 7, 3)).max(remote(c, 11, 6)) as u128);
                    }
                }
                let selected = place(&g, m);
                assert_eq!(selected.finish_ns, best);
                assert_eq!(selected.plan.parts().iter().map(n).sum::<u64>(), m);
            }
        }
    }
}
#[test]
fn reservation_race_has_one_winner_and_no_partial_charges() {
    use std::sync::Barrier;
    let book = Reservations::new(topology([32, 16, 32], 0));
    let plan = spec()
        .plan(&book.snapshot(), task(6), &[id(0), id(1), id(2)], n)
        .unwrap();
    let barrier = Barrier::new(2);
    let results = std::thread::scope(|s| {
        let job = || {
            barrier.wait();
            book.reserve(&plan, &[], Duration::from_secs(1))
        };
        let other = s.spawn(job);
        [job(), other.join().unwrap()]
    });
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
    assert!(book.snapshot().pools().all(|p| p.reserved == 16));
    assert!(
        place(&book.snapshot(), 4)
            .plan
            .parts()
            .iter()
            .all(|p| p.worker != id(1))
    );
    drop(results);
    assert!(book.snapshot().pools().all(|p| p.reserved == 0));
    assert!(
        book.reserve(&plan, &[(id(1), 1)], Duration::from_secs(1))
            .is_err()
    );
    assert!(book.snapshot().pools().all(|p| p.reserved == 0));
}
#[test]
fn expired_and_failed_work_stays_charged_until_teardown() {
    let book = Reservations::new(topology([160; 3], 0));
    let plan = place(&book.snapshot(), 16).plan;
    let expired = book.reserve(&plan, &[], Duration::from_nanos(1)).unwrap();
    std::thread::sleep(Duration::from_millis(1));
    assert!(expired.check().is_err());
    assert_eq!(
        book.snapshot().pools().map(|p| p.reserved).sum::<u64>(),
        128
    );
    drop(expired);
    let active = book.reserve(&plan, &[], Duration::from_secs(5)).unwrap();
    book.fail(id(1)).unwrap();
    assert!(active.check().is_err());
    assert!(book.reserve(&plan, &[], Duration::from_secs(5)).is_err());
    assert_eq!(
        book.snapshot().pools().map(|p| p.reserved).sum::<u64>(),
        128
    );
    drop(active);
    let next = place(&book.snapshot(), 16);
    assert_eq!(next.plan.generation(), 8);
    assert!(next.plan.parts().iter().all(|p| p.worker != id(1)));
    assert!(book.snapshot().pools().all(|p| p.reserved == 0));
}

#[test]
fn shared_memory_preserves_feasible_prefixes_and_rejects_missing_measurements() {
    let cpu = id(0);
    let gpu = ResourceId { local: 1, ..cpu };
    let p = MemoryPool {
        id: pool(0),
        capacity: 160,
        budget: 80,
        live: 8,
        reserved: 8,
        evictable: 8,
    };
    let mut devices = [cpu, gpu].map(|worker| Resource {
        id: worker,
        pool: p.id,
        backend: if worker == cpu {
            Backend::Cpu
        } else {
            Backend::Metal
        },
        available: true,
        queue_ns: 0,
        capabilities: (1..=12)
            .map(|m| Capability {
                key: m,
                measured_ns: NonZeroU64::new(m * 100),
            })
            .collect(),
    });
    let links = [(cpu, gpu), (gpu, cpu)].map(|(from, to)| Link {
        from,
        to,
        transport: Transport::Shared,
        cost: Some(LinkCost {
            startup_ns: 0,
            bytes_per_second: NonZeroU64::new(1_000_000_000).unwrap(),
        }),
        contention_domain: None,
    });
    let g = ResourceGraph::new(1, [p], devices.clone(), links).unwrap();
    let choose = |graph: &ResourceGraph<u64>, len| {
        spec().place(graph, task(len), &[cpu, gpu], NonZeroU64::MIN, n)
    };
    let result = choose(&g, 8).unwrap();
    assert_eq!(result.plan.parts().len(), 2);
    assert!(choose(&g, 9).is_err());
    let authority = Reservations::new(g);
    let lease = authority
        .reserve(&result.plan, &[], Duration::from_secs(5))
        .unwrap();
    assert_eq!(authority.snapshot().pool(p.id).unwrap().remaining(), 0);
    drop(lease);
    assert_eq!(authority.snapshot().pool(p.id).unwrap().remaining(), 64);
    for device in &mut devices {
        for cap in &mut device.capabilities {
            cap.measured_ns = None;
        }
    }
    let unknown = ResourceGraph::new(2, [p], devices, links).unwrap();
    assert!(choose(&unknown, 1).is_err());
}

#[test]
fn contraction_grid_includes_tail_and_respects_memory() {
    let g = topology([128; 3], 0);
    let spec = Partition {
        split: Split::MatMul {
            inner: 11,
            weights: id(0),
            split_k: true,
        },
        ..spec()
    };
    let selected = spec
        .place(
            &g,
            task(2),
            &[id(0), id(1), id(2)],
            NonZeroU64::new(4).unwrap(),
            |p| {
                let k = p.key.reduction.as_ref().unwrap();
                k.end - k.start
            },
        )
        .unwrap();
    let ranges: Vec<_> = selected
        .plan
        .parts()
        .iter()
        .map(|p| p.key.reduction.clone().unwrap())
        .collect();
    assert_eq!(ranges[0].start, 0);
    assert_eq!(ranges.last().unwrap().end, 11);
    assert!(
        ranges
            .windows(2)
            .all(|p| p[0].end == p[1].start && p[0].end % 4 == 0)
    );
    assert!(
        selected
            .plan
            .parts()
            .iter()
            .all(|p| p.bytes().unwrap() <= 128)
    );
}

#[test]
fn one_host_splits_between_two_local_gpus_and_replans_under_pressure() {
    // One process, one CPU endpoint and two independent local VRAM pools.
    let host = id(0);
    let worker = host.worker;
    let [cpu, fast, slow] = [0, 1, 2].map(|local| ResourceId { worker, local });
    let pools = [0, 1, 2].map(|local| MemoryPool {
        id: PoolId { worker, local },
        capacity: 96,
        budget: 96,
        live: 0,
        reserved: 0,
        evictable: 0,
    });
    let resources = [cpu, fast, slow].map(|device| Resource {
        id: device,
        pool: pools[device.local as usize].id,
        backend: if device == cpu {
            Backend::Cpu
        } else {
            Backend::Cuda
        },
        available: true,
        queue_ns: 0,
        capabilities: if device == cpu {
            vec![]
        } else {
            (1..=12)
                .map(|m| Capability {
                    key: m,
                    measured_ns: NonZeroU64::new(m * if device == fast { 10 } else { 28 }),
                })
                .collect()
        },
    });
    let links = [fast, slow]
        .into_iter()
        .flat_map(|gpu| [(cpu, gpu), (gpu, cpu)])
        .map(|(from, to)| Link {
            from,
            to,
            transport: Transport::HostDevice,
            cost: Some(LinkCost {
                startup_ns: 0,
                bytes_per_second: NonZeroU64::new(1_000_000_000).unwrap(),
            }),
            contention_domain: None,
        });
    let book = Reservations::new(ResourceGraph::new(1, pools, resources, links).unwrap());
    let split = || {
        spec()
            .place(
                &book.snapshot(),
                task(12),
                &[fast, slow],
                NonZeroU64::MIN,
                n,
            )
            .unwrap()
            .plan
    };
    let shares = |plan: &Plan| {
        plan.parts()
            .iter()
            .map(|p| (p.worker, n(p)))
            .collect::<Vec<_>>()
    };
    let initial = split();
    assert_eq!(shares(&initial), [(fast, 8), (slow, 4)]);
    let background = spec().plan(&book.snapshot(), task(8), &[fast], n).unwrap();
    let lease = book
        .reserve(&background, &[], Duration::from_secs(5))
        .unwrap();
    assert!(book.reserve(&initial, &[], Duration::from_secs(5)).is_err());
    let constrained = split();
    assert_eq!(shares(&constrained), [(fast, 4), (slow, 8)]);
    let active = book
        .reserve(&constrained, &[], Duration::from_secs(5))
        .unwrap();
    book.fail(fast).unwrap();
    assert!(active.check().is_err());
    drop(active);
    drop(lease);
    assert!(book.snapshot().pools().all(|p| p.reserved == 0));
    assert_eq!(shares(&split()), [(slow, 12)]);
}
