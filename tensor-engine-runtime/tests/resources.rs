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
