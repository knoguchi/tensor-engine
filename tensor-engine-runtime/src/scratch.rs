use tensor_engine_core::memory::{Held, Space, hold};
use tensor_engine_core::{BufferView, ErrorCode, MutableBufferView, TensorError};

/// Fully initialized memory that holds an intermediate result.
pub(crate) struct Scratch {
    /// Stored with length 0; only the capacity is used. `u64` gives an
    /// alignment that suits every dtype.
    memory: Vec<u64>,
    byte_len: usize,
    held: Held,
}

/// Memory of results that are not needed any more. New results reuse it:
/// memory from the operating system would have to be cleared every time.
#[derive(Default)]
pub(crate) struct Pool {
    free: Vec<(Vec<u64>, Held)>,
    /// Capacity of `free`, in elements.
    len: usize,
}

impl Pool {
    /// The most memory that is kept, in elements.
    const MAX_LEN: usize = (32 << 20) / size_of::<u64>();

    pub(crate) fn put(&mut self, scratch: Scratch) {
        let capacity = scratch.memory.capacity();
        if capacity > 0 && capacity <= Self::MAX_LEN - self.len {
            self.len += capacity;
            self.free.push((scratch.memory, scratch.held));
        }
    }

    /// The smallest free memory with room for `len` elements. Memory that is
    /// much larger is left for larger results.
    fn take(&mut self, len: usize) -> Option<(Vec<u64>, Held)> {
        let sizes = len..=len.saturating_mul(2);
        let (index, _) = (self
            .free
            .iter()
            .map(|(memory, _)| memory.capacity())
            .enumerate())
        .filter(|(_, capacity)| sizes.contains(capacity))
        .min_by_key(|&(_, capacity)| capacity)?;
        let (memory, held) = self.free.swap_remove(index);
        self.len -= memory.capacity();
        Some((memory, held))
    }
}

// Move only initialized storage across threads. Held is thread-local.
pub(crate) struct Transit(Vec<u64>, usize);

impl Scratch {
    pub(crate) fn send(self) -> Transit {
        Transit(self.memory, self.byte_len)
    }

    pub(crate) fn receive(Transit(memory, byte_len): Transit) -> Self {
        let held = hold(Space::Host, memory.capacity() * size_of::<u64>());
        Self {
            memory,
            byte_len,
            held,
        }
    }

    /// Gets `byte_len` bytes, from `pool` if possible, and lets `write` fill
    /// them.
    ///
    /// `write` receives uninitialized memory. As the memory contract
    /// requires of every operator, it must initialize all of it whenever it
    /// returns `Ok`.
    pub(crate) fn compute(
        pool: &mut Pool,
        byte_len: usize,
        write: impl FnOnce(MutableBufferView<'_>) -> Result<(), TensorError>,
    ) -> Result<Self, TensorError> {
        let (mut memory, held) = Self::allocate(pool, byte_len)?;
        // SAFETY: the reserved capacity covers `byte_len` bytes in one
        // allocation, which fits in `isize`. `memory` is not touched while
        // the view exists.
        write(unsafe { MutableBufferView::from_raw_parts(memory.as_mut_ptr().cast(), byte_len) })?;
        Ok(Self {
            memory,
            byte_len,
            held,
        })
    }

    fn allocate(pool: &mut Pool, byte_len: usize) -> Result<(Vec<u64>, Held), TensorError> {
        let len = byte_len.div_ceil(size_of::<u64>());
        if let Some(kept) = pool.take(len) {
            return Ok(kept);
        }
        let mut memory = Vec::new();
        memory.try_reserve_exact(len).map_err(|error| {
            TensorError::new(
                ErrorCode::ResourceExhausted,
                format!("cannot allocate {byte_len} bytes: {error}"),
            )
        })?;
        let held = hold(Space::Host, memory.capacity() * size_of::<u64>());
        Ok((memory, held))
    }

    /// A safe external device implementation can leave bytes unwritten.
    /// Initialize them before passing out a mutable byte slice.
    pub(crate) fn download(
        pool: &mut Pool,
        byte_len: usize,
        copy: impl FnOnce(&mut [u8]) -> Result<(), TensorError>,
    ) -> Result<Self, TensorError> {
        let (mut memory, held) = Self::allocate(pool, byte_len)?;
        memory.resize(byte_len.div_ceil(size_of::<u64>()), 0);
        // SAFETY: the initialized u64s cover the slice, all bit patterns are
        // valid and no other view is used while the callback runs.
        copy(unsafe { std::slice::from_raw_parts_mut(memory.as_mut_ptr().cast(), byte_len) })?;
        memory.clear();
        Ok(Self {
            memory,
            byte_len,
            held,
        })
    }

    pub(crate) fn output(&mut self) -> MutableBufferView<'_> {
        // SAFETY: the allocation contains initialized, exclusively borrowed
        // storage of this length. The writer may initialize it again.
        unsafe { MutableBufferView::from_raw_parts(self.memory.as_mut_ptr().cast(), self.byte_len) }
    }

    pub(crate) fn view(&self) -> BufferView<'_> {
        // SAFETY: both constructors initialize all `byte_len` bytes
        // before returning. They are not modified again, and
        // the result borrows `self`, which owns them.
        unsafe { BufferView::from_raw_parts(self.memory.as_ptr().cast(), self.byte_len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impossible_allocation_is_an_error() {
        let result = Scratch::compute(&mut Pool::default(), usize::MAX, |_| unreachable!());
        assert_eq!(result.err().unwrap().code(), ErrorCode::ResourceExhausted);
    }

    #[test]
    fn memory_is_reused_if_the_size_fits() {
        let mut pool = Pool::default();
        let compute = |pool: &mut Pool, len: usize| {
            Scratch::compute(pool, len * 8, |mut data| {
                // SAFETY: only initialized values are written.
                let data = unsafe { data.as_uninit_slice::<f64>()? };
                data.fill(std::mem::MaybeUninit::new(1.0));
                Ok(())
            })
            .unwrap()
        };
        let first = compute(&mut pool, 100);
        let address = first.memory.as_ptr();
        pool.put(first);
        let small = compute(&mut pool, 10);
        assert_ne!(small.memory.as_ptr(), address);
        let second = compute(&mut pool, 60);
        assert_eq!(second.memory.as_ptr(), address);
        assert_eq!(second.view().as_slice::<f64>().unwrap(), [1.0; 60]);
        assert_eq!((pool.free.len(), pool.len), (0, 0));
    }
}
