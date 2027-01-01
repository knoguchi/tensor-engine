//! One host authority for the physical pools in a resource snapshot.
use super::*;
use crate::partition::Plan;
use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// Share this authority with every session that uses the same pools.
/// Snapshots include outstanding leases. They are advisory until admission.
#[derive(Clone, Debug)]
pub struct Reservations<K = Kernel>(Arc<Mutex<ResourceGraph<K>>>);

/// Retain until device completion or confirmed teardown. Expiry and loss
/// fence new submissions but never free memory still in use.
#[must_use]
#[derive(Debug)]
pub struct Reservation<K = Kernel> {
    authority: Arc<Mutex<ResourceGraph<K>>>,
    charges: BTreeMap<PoolId, u64>,
    generation: u64,
    expires: Instant,
}

impl<K: Eq + Clone> Reservations<K> {
    pub fn new(graph: ResourceGraph<K>) -> Self {
        Self(Arc::new(Mutex::new(graph)))
    }
    pub fn snapshot(&self) -> ResourceGraph<K> {
        self.0.lock().unwrap().clone()
    }

    /// Record device loss. Invalidate all older plans, including plans
    /// routing through this endpoint. Replan using the next snapshot.
    pub fn fail(&self, id: ResourceId) -> Result<(), TensorError> {
        let mut g = self.0.lock().unwrap();
        let next = g
            .generation
            .checked_add(1)
            .ok_or_else(|| invalid("generation exhausted"))?;
        let r = g
            .resources
            .get_mut(&id)
            .ok_or_else(|| invalid("unknown resource"))?;
        if r.available {
            r.available = false;
            g.generation = next;
        }
        Ok(())
    }

    /// Reserve all worker payloads plus caller-supplied staging and scratch
    /// allocations as one transaction. Use a plan from this authority.
    pub fn reserve(
        &self,
        plan: &Plan,
        extra: &[(ResourceId, u64)],
        ttl: Duration,
    ) -> Result<Reservation<K>, TensorError> {
        let mut g = self.0.lock().unwrap();
        if g.generation != plan.generation() {
            return Err(invalid("stale placement generation"));
        }
        let mut allocations = Vec::new();
        for part in plan.parts() {
            allocations.push((part.worker, part.bytes()?));
        }
        allocations.extend_from_slice(extra);
        if !g.fits(&allocations) {
            return Err(TensorError::new(
                ErrorCode::ResourceExhausted,
                "reservation conflict or unavailable resource",
            ));
        }
        if ttl.is_zero() {
            return Err(invalid("empty reservation lifetime"));
        }
        let expires = Instant::now()
            .checked_add(ttl)
            .ok_or_else(|| invalid("reservation lifetime overflow"))?;
        let mut charges = BTreeMap::new();
        for (id, bytes) in allocations {
            *charges.entry(g.resources[&id].pool).or_insert(0) += bytes;
        }
        for (pool, bytes) in &charges {
            g.pools.get_mut(pool).unwrap().reserved += bytes;
        }
        Ok(Reservation {
            authority: self.0.clone(),
            charges,
            generation: g.generation,
            expires,
        })
    }
}
impl<K> Reservation<K> {
    /// Check immediately before dispatch and before accepting results.
    /// The transport must also fence stale attempts at the output sink.
    pub fn check(&self) -> Result<(), TensorError> {
        let g = self.authority.lock().unwrap();
        if g.generation != self.generation || Instant::now() >= self.expires {
            return Err(invalid("expired or invalidated reservation"));
        }
        Ok(())
    }
}
impl<K> Drop for Reservation<K> {
    fn drop(&mut self) {
        let mut g = self.authority.lock().unwrap();
        for (pool, bytes) in &self.charges {
            g.pools.get_mut(pool).unwrap().reserved -= bytes;
        }
    }
}
