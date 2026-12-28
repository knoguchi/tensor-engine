use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::slice;

use crate::{Element, ErrorCode, TensorError};

/// Borrowed, read-only host memory. Never owns the buffer.
#[derive(Clone, Copy, Debug)]
pub struct BufferView<'a> {
    ptr: *const u8,
    byte_len: usize,
    _borrow: PhantomData<&'a [u8]>,
}

// SAFETY: a `BufferView` grants the same access as `&[u8]`, which is Send.
unsafe impl Send for BufferView<'_> {}
// SAFETY: a `BufferView` grants the same access as `&[u8]`, which is Sync.
unsafe impl Sync for BufferView<'_> {}

impl<'a> BufferView<'a> {
    pub fn from_slice<T: Element>(data: &'a [T]) -> Self {
        Self {
            ptr: data.as_ptr().cast(),
            byte_len: size_of_val(data),
            _borrow: PhantomData,
        }
    }

    pub fn from_bytes(data: &'a [u8]) -> Self {
        Self {
            ptr: data.as_ptr(),
            byte_len: data.len(),
            _borrow: PhantomData,
        }
    }

    /// Creates a view of memory owned by a host application.
    ///
    /// `ptr` may be null or misaligned; operations report that as
    /// `InvalidBuffer`.
    ///
    /// # Safety
    ///
    /// If `ptr` is not null, then for all of `'a` the `byte_len` bytes at
    /// `ptr` must lie in one allocation, be initialized, and not be
    /// modified. `byte_len` must not exceed `isize::MAX`.
    pub unsafe fn from_raw_parts(ptr: *const u8, byte_len: usize) -> Self {
        Self {
            ptr,
            byte_len,
            _borrow: PhantomData,
        }
    }

    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// The `byte_len` bytes from `start` on. Panics if the buffer has fewer.
    pub fn subview(&self, start: usize, byte_len: usize) -> BufferView<'a> {
        assert!(start <= self.byte_len && byte_len <= self.byte_len - start);
        // SAFETY: the range is within this buffer, whose bytes are
        // initialized and not modified for `'a`.
        unsafe { BufferView::from_raw_parts(self.ptr.add(start), byte_len) }
    }

    /// Checks the length, and the pointer unless the buffer is empty.
    pub(crate) fn check(
        &self,
        name: &str,
        expected_len: usize,
        align: usize,
    ) -> Result<(), TensorError> {
        check(name, self.ptr, self.byte_len, expected_len, align)
    }

    /// Reinterprets the buffer as elements of `T`.
    pub fn as_slice<T: Element>(&self) -> Result<&'a [T], TensorError> {
        if self.byte_len == 0 {
            return Ok(&[]);
        }
        let len = self.byte_len / size_of::<T>();
        self.check("input", len * size_of::<T>(), align_of::<T>())?;
        // SAFETY: the pointer is non-null and aligned and the length is
        // exact, as just checked. The constructors guarantee initialized,
        // unmodified memory for 'a, and every bit pattern is a valid `T`.
        Ok(unsafe { slice::from_raw_parts(self.ptr.cast(), len) })
    }
}

/// Exclusively borrowed host memory for results. Never owns the buffer.
///
/// The memory may be uninitialized.
#[derive(Debug)]
pub struct MutableBufferView<'a> {
    ptr: *mut u8,
    byte_len: usize,
    _borrow: PhantomData<&'a mut [MaybeUninit<u8>]>,
}

// SAFETY: a `MutableBufferView` grants the same access as
// `&mut [MaybeUninit<u8>]`, which is Send.
unsafe impl Send for MutableBufferView<'_> {}
// SAFETY: a shared `MutableBufferView` gives no access to the memory.
unsafe impl Sync for MutableBufferView<'_> {}

impl<'a> MutableBufferView<'a> {
    pub fn from_slice<T: Element>(data: &'a mut [T]) -> Self {
        Self {
            byte_len: size_of_val(data),
            ptr: data.as_mut_ptr().cast(),
            _borrow: PhantomData,
        }
    }

    pub fn from_uninit_slice<T: Element>(data: &'a mut [MaybeUninit<T>]) -> Self {
        Self {
            byte_len: size_of_val(data),
            ptr: data.as_mut_ptr().cast(),
            _borrow: PhantomData,
        }
    }

    /// Creates a view of memory owned by a host application.
    ///
    /// `ptr` may be null or misaligned; operations report that as
    /// `InvalidBuffer`. The memory may be uninitialized.
    ///
    /// # Safety
    ///
    /// If `ptr` is not null, then for all of `'a` the `byte_len` bytes at
    /// `ptr` must lie in one allocation, be writable, and be accessed only
    /// through this view. In particular they must not overlap an input.
    /// `byte_len` must not exceed `isize::MAX`.
    pub unsafe fn from_raw_parts(ptr: *mut u8, byte_len: usize) -> Self {
        Self {
            ptr,
            byte_len,
            _borrow: PhantomData,
        }
    }

    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Checks the length, and the pointer unless the buffer is empty.
    pub(crate) fn check(
        &self,
        name: &str,
        expected_len: usize,
        align: usize,
    ) -> Result<(), TensorError> {
        check(name, self.ptr, self.byte_len, expected_len, align)
    }

    /// Fills the buffer with zeros and returns its bytes.
    pub fn zeroed_bytes(&mut self) -> Result<&mut [u8], TensorError> {
        if self.byte_len == 0 {
            return Ok(&mut []);
        }
        self.check("output", self.byte_len, 1)?;
        // SAFETY: the pointer is not null, as just checked, and the
        // constructors guarantee exclusive access to `byte_len` bytes for 'a.
        // They are initialized before the slice is made.
        Ok(unsafe {
            self.ptr.write_bytes(0, self.byte_len);
            slice::from_raw_parts_mut(self.ptr, self.byte_len)
        })
    }

    /// Reinterprets the buffer as possibly uninitialized elements of `T`.
    ///
    /// # Safety
    ///
    /// The caller must not write uninitialized values into the slice: the
    /// view may borrow a `&mut [T]` that its owner will read later.
    pub unsafe fn as_uninit_slice<T: Element>(
        &mut self,
    ) -> Result<&mut [MaybeUninit<T>], TensorError> {
        if self.byte_len == 0 {
            return Ok(&mut []);
        }
        let len = self.byte_len / size_of::<T>();
        self.check("output", len * size_of::<T>(), align_of::<T>())?;
        // SAFETY: the pointer is non-null and aligned and the length is
        // exact, as just checked. The constructors guarantee exclusive
        // access for 'a, and `MaybeUninit` needs no initialization.
        Ok(unsafe { slice::from_raw_parts_mut(self.ptr.cast(), len) })
    }
}

fn check(
    name: &str,
    ptr: *const u8,
    byte_len: usize,
    expected_len: usize,
    align: usize,
) -> Result<(), TensorError> {
    let problem = if byte_len != expected_len {
        format!("{name} buffer has {byte_len} bytes, expected {expected_len}")
    } else if byte_len == 0 {
        return Ok(());
    } else if ptr.is_null() {
        format!("{name} buffer is null")
    } else if !ptr.addr().is_multiple_of(align) {
        format!("{name} buffer is not aligned to {align} bytes")
    } else {
        return Ok(());
    };
    Err(TensorError::new(ErrorCode::InvalidBuffer, problem))
}
