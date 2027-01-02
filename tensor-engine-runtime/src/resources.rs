//! Immutable topology and availability reported by the host.
//! IDs are scoped to a worker incarnation. No discovery, reservation or RPC
//! occurs during construction or queries.
mod reservations;
use crate::Operation;
pub use reservations::{Reservation, Reservations};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::NonZeroU64;
use tensor_engine_core::{DType, ErrorCode, TensorDescriptor, TensorError};

/// A restarted worker must use a new incarnation, even at the same address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct WorkerId {
    pub node: u64,
    pub incarnation: u64,
}

/// Local endpoint numbers are unique across all backends on one worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ResourceId {
    pub worker: WorkerId,
    pub local: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PoolId {
    pub worker: WorkerId,
    pub local: u32,
}

/// Each physical pool appears once. Live bytes include evictable bytes.
/// Reserved bytes are outstanding promises excluding already live allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryPool {
    pub id: PoolId,
    pub capacity: u64,
    pub budget: u64,
    pub live: u64,
    pub reserved: u64,
    pub evictable: u64,
}

impl MemoryPool {
    /// Guaranteed budget headroom in this snapshot, before any eviction.
    pub fn remaining(&self) -> u64 {
        self.budget
            .saturating_sub(self.live)
            .saturating_sub(self.reserved)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Cuda,
    Metal,
    Rocm,
    Storage,
}

/// Shared and per-row operands can require different kernels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelInput {
    pub descriptor: TensorDescriptor,
    pub is_constant: bool,
}

/// Dense operation signature. Larger planners may supply a different
/// key type including strides, numerical policy or a whole graph identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kernel {
    pub operation: Operation,
    pub inputs: Vec<KernelInput>,
    pub output: TensorDescriptor,
    pub rows: usize,
    pub accumulator: DType,
}

/// Absence from the list means no advertised support. An unmeasured
/// implementation remains eligible and never receives a zero cost.
#[derive(Clone, Debug)]
pub struct Capability<K = Kernel> {
    pub key: K,
    pub measured_ns: Option<NonZeroU64>,
}

#[derive(Clone, Debug)]
pub struct Resource<K = Kernel> {
    pub id: ResourceId,
    pub backend: Backend,
    pub pool: PoolId,
    pub available: bool,
    pub queue_ns: u64,
    pub capabilities: Vec<Capability<K>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Shared,
    HostDevice,
    Peer,
    Network,
    Storage,
}

#[derive(Clone, Copy, Debug)]
pub struct LinkCost {
    pub startup_ns: u64,
    pub bytes_per_second: NonZeroU64,
}

#[derive(Clone, Copy, Debug)]
pub struct Link {
    pub from: ResourceId,
    pub to: ResourceId,
    pub transport: Transport,
    pub cost: Option<LinkCost>,
    /// Equal identifiers denote a shared bottleneck, e.g. the same PCIe root.
    pub contention_domain: Option<u64>,
}

impl Link {
    /// Isolated transfer estimate, rounded up. Unknown links have no estimate.
    pub fn transfer_ns(&self, bytes: u64) -> Option<u128> {
        let c = self.cost?;
        Some(
            u128::from(c.startup_ns)
                + (u128::from(bytes) * 1_000_000_000)
                    .div_ceil(u128::from(c.bytes_per_second.get())),
        )
    }
}

/// A validated snapshot. A new generation replaces it as a unit.
/// Iteration and route tie breaks use ascending resource IDs.
#[derive(Debug, Clone)]
pub struct ResourceGraph<K = Kernel> {
    generation: u64,
    pools: BTreeMap<PoolId, MemoryPool>,
    resources: BTreeMap<ResourceId, Resource<K>>,
    links: BTreeMap<ResourceId, BTreeMap<ResourceId, Link>>,
}

fn invalid(reason: &'static str) -> TensorError {
    TensorError::new(ErrorCode::InvalidGraph, reason)
}

impl<K: Eq> ResourceGraph<K> {
    pub fn new(
        generation: u64,
        pools: impl IntoIterator<Item = MemoryPool>,
        resources: impl IntoIterator<Item = Resource<K>>,
        links: impl IntoIterator<Item = Link>,
    ) -> Result<Self, TensorError> {
        let mut graph = Self {
            generation,
            pools: BTreeMap::new(),
            resources: BTreeMap::new(),
            links: BTreeMap::new(),
        };
        let mut workers = BTreeMap::new();
        for p in pools {
            if workers
                .insert(p.id.worker.node, p.id.worker.incarnation)
                .is_some_and(|old| old != p.id.worker.incarnation)
            {
                return Err(invalid("mixed worker incarnations"));
            }
            if p.budget > p.capacity
                || p.live > p.budget
                || p.reserved > p.budget - p.live
                || p.evictable > p.live
            {
                return Err(invalid("invalid pool accounting"));
            }
            if graph.pools.insert(p.id, p).is_some() {
                return Err(invalid("duplicate memory pool"));
            }
        }
        for r in resources {
            if r.id.worker != r.pool.worker || !graph.pools.contains_key(&r.pool) {
                return Err(invalid("missing or foreign pool"));
            }
            if r.backend == Backend::Storage && !r.capabilities.is_empty() {
                return Err(invalid("storage cannot execute kernels"));
            }
            for (i, c) in r.capabilities.iter().enumerate() {
                if r.capabilities[..i].iter().any(|v| v.key == c.key) {
                    return Err(invalid("duplicate capability"));
                }
            }
            if graph.resources.insert(r.id, r).is_some() {
                return Err(invalid("duplicate resource"));
            }
        }
        for link in links {
            graph.add_link(link)?;
        }
        Ok(graph)
    }

    fn add_link(&mut self, link: Link) -> Result<(), TensorError> {
        let (Some(a), Some(b)) = (self.resource(link.from), self.resource(link.to)) else {
            return Err(invalid("missing link endpoint"));
        };
        let local = a.id.worker == b.id.worker;
        let storage = a.backend == Backend::Storage || b.backend == Backend::Storage;
        let host = (a.backend == Backend::Cpu, b.backend == Backend::Cpu);
        let valid = match link.transport {
            Transport::Shared => !storage && a.pool == b.pool,
            Transport::Network => !local,
            Transport::Storage => local && storage && (host.0 || host.1),
            Transport::HostDevice => local && !storage && host.0 != host.1 && a.pool != b.pool,
            Transport::Peer => local && !storage && !host.0 && !host.1 && a.pool != b.pool,
        };
        if !valid || a.id == b.id {
            return Err(invalid("incompatible link endpoints"));
        }
        if self
            .links
            .entry(link.from)
            .or_default()
            .insert(link.to, link)
            .is_some()
        {
            return Err(invalid("duplicate directed link"));
        }
        Ok(())
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }
    pub fn resources(&self) -> impl Iterator<Item = &Resource<K>> {
        self.resources.values()
    }
    pub fn pools(&self) -> impl Iterator<Item = &MemoryPool> {
        self.pools.values()
    }
    pub fn resource(&self, id: ResourceId) -> Option<&Resource<K>> {
        self.resources.get(&id)
    }
    pub fn pool(&self, id: PoolId) -> Option<&MemoryPool> {
        self.pools.get(&id)
    }
    pub fn link(&self, from: ResourceId, to: ResourceId) -> Option<&Link> {
        self.links.get(&from)?.get(&to)
    }

    /// Check simultaneous additional allocations, combining charges to a
    /// shared pool. Supply each physical allocation once, independent of views.
    pub fn fits(&self, allocations: &[(ResourceId, u64)]) -> bool {
        let mut totals = BTreeMap::new();
        for &(id, bytes) in allocations {
            let Some(r) = self.resource(id).filter(|r| r.available) else {
                return false;
            };
            let left = totals
                .entry(r.pool)
                .or_insert_with(|| self.pools[&r.pool].remaining());
            let Some(next) = left.checked_sub(bytes) else {
                return false;
            };
            *left = next;
        }
        true
    }

    /// Match the exact operation and check additional bytes without eviction.
    pub fn candidates<'a>(
        &'a self,
        key: &'a K,
        bytes: u64,
    ) -> impl Iterator<Item = (&'a Resource<K>, &'a Capability<K>)> + 'a {
        self.resources()
            .filter(move |r| r.available && self.pools[&r.pool].remaining() >= bytes)
            .filter_map(move |r| {
                r.capabilities
                    .iter()
                    .find(|c| &c.key == key)
                    .map(|c| (r, c))
            })
    }

    /// A minimum-hop path through available endpoints. Only CPUs can stage
    /// intermediate hops. A local identity needs no link. This is a topology
    /// query, not a reservation or a latency-optimized placement decision.
    pub fn route(&self, from: ResourceId, to: ResourceId) -> Option<Vec<Link>> {
        if !self.resource(from)?.available || !self.resource(to)?.available {
            return None;
        }
        let mut queue = VecDeque::from([from]);
        let mut seen = BTreeSet::from([from]);
        let mut previous = BTreeMap::<ResourceId, Link>::new();
        while let Some(id) = queue.pop_front() {
            if id == to {
                let mut path = Vec::new();
                let mut current = id;
                while current != from {
                    let edge = previous[&current];
                    path.push(edge);
                    current = edge.from;
                }
                path.reverse();
                return Some(path);
            }
            if let Some(edges) = self.links.get(&id) {
                for (&next, &link) in edges {
                    let r = &self.resources[&next];
                    if r.available && (next == to || r.backend == Backend::Cpu) && seen.insert(next)
                    {
                        previous.insert(next, link);
                        queue.push_back(next);
                    }
                }
            }
        }
        None
    }
}
