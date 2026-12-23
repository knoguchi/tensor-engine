use tensor_core::{BufferView, ErrorCode, MutableBufferView, TensorError};

/// Fully initialized memory that holds an intermediate result.
pub(crate) struct Scratch {
    /// Always has length 0; only the capacity is used. `u64` gives an
    /// alignment that suits every dtype.
    memory: Vec<u64>,
    byte_len: usize,
}

impl Scratch {
    /// Allocates `byte_len` bytes and lets `write` fill them.
    ///
    /// `write` receives uninitialized memory. As the memory contract
    /// requires of every operator, it must initialize all of it whenever it
    /// returns `Ok`.
    pub(crate) fn compute(
        byte_len: usize,
        write: impl FnOnce(MutableBufferView<'_>) -> Result<(), TensorError>,
    ) -> Result<Self, TensorError> {
        let mut memory: Vec<u64> = Vec::new();
        memory
            .try_reserve_exact(byte_len.div_ceil(size_of::<u64>()))
            .map_err(|error| {
                TensorError::new(
                    ErrorCode::ResourceExhausted,
                    format!("cannot allocate {byte_len} bytes: {error}"),
                )
            })?;
        // SAFETY: the reserved capacity covers `byte_len` bytes in one
        // allocation, which fits in `isize`. `memory` is not touched while
        // the view exists.
        write(unsafe { MutableBufferView::from_raw_parts(memory.as_mut_ptr().cast(), byte_len) })?;
        Ok(Self { memory, byte_len })
    }

    pub(crate) fn view(&self) -> BufferView<'_> {
        // SAFETY: `compute` returned this value, so `write` succeeded and
        // initialized all `byte_len` bytes. They are not modified again, and
        // the result borrows `self`, which owns them.
        unsafe { BufferView::from_raw_parts(self.memory.as_ptr().cast(), self.byte_len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impossible_allocation_is_an_error() {
        let result = Scratch::compute(usize::MAX, |_| unreachable!());
        assert_eq!(result.err().unwrap().code(), ErrorCode::ResourceExhausted);
    }
}
