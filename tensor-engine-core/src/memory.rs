//! Counts the memory that a call needs besides its inputs and outputs.
//!
//! The counters belong to the thread, because a call computes on the thread of
//! its caller. Code that allocates such memory keeps a [`Held`] next to it.
use std::cell::Cell;
use std::marker::PhantomData;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Host,
    Device,
}

#[derive(Clone, Copy)]
struct Usage {
    now: usize,
    peak: usize,
}

thread_local! {
    static USAGE: [Cell<Usage>; 2] = const { [const { Cell::new(Usage { now: 0, peak: 0 }) }; 2] };
}

fn update(space: Space, change: impl FnOnce(&mut Usage)) {
    USAGE.with(|usage| {
        let cell = &usage[space as usize];
        let mut value = cell.get();
        change(&mut value);
        cell.set(value);
    });
}

/// Counts bytes as used until it is dropped.
#[derive(Debug)]
pub struct Held {
    space: Space,
    bytes: usize,
    /// It must be dropped on the thread that made it.
    not_send: PhantomData<*const ()>,
}

/// Counts `bytes` as used by this thread.
pub fn hold(space: Space, bytes: usize) -> Held {
    let mut held = Held {
        space,
        bytes: 0,
        not_send: PhantomData,
    };
    held.resize(bytes);
    held
}

impl Held {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn resize(&mut self, bytes: usize) {
        let old = std::mem::replace(&mut self.bytes, bytes);
        update(self.space, |usage| {
            usage.now = usage.now - old + bytes;
            usage.peak = usage.peak.max(usage.now);
        });
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        update(self.space, |usage| usage.now -= self.bytes);
    }
}

/// Forgets the peaks of this thread, at the start of a call.
pub fn reset_peaks() {
    for space in [Space::Host, Space::Device] {
        update(space, |usage| usage.peak = usage.now);
    }
}

/// The most bytes that this thread used at once since [`reset_peaks`].
pub fn peak(space: Space) -> usize {
    USAGE.with(|usage| usage[space as usize].get().peak)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_is_the_most_at_once() {
        reset_peaks();
        let mut a = hold(Space::Host, 10);
        drop(hold(Space::Host, 5));
        let b = hold(Space::Host, 3);
        assert_eq!((peak(Space::Host), peak(Space::Device)), (15, 0));
        a.resize(20);
        assert_eq!(peak(Space::Host), 23);
        drop(a);
        reset_peaks();
        assert_eq!(peak(Space::Host), 3);
        drop(b);
        reset_peaks();
        assert_eq!(peak(Space::Host), 0);
    }
}
