//! Checked, zero-based Float32 sparse matrices for direct products.
use crate::{ErrorCode, TensorError};

/// Treatment of multiple entries at the same row and column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Duplicates {
    /// Add in input order with Float32 rounding. Keep even a zero sum.
    Sum,
    /// Fail with [ErrorCode::InvalidBuffer].
    Reject,
}

/// Coordinate triples in their original order, including any duplicates.
#[derive(Clone, Debug, PartialEq)]
pub struct Coo {
    rows: usize,
    cols: usize,
    row_indices: Vec<u32>,
    col_indices: Vec<u32>,
    values: Vec<f32>,
}

/// Compressed sparse rows. Column indices strictly increase within each row.
#[derive(Clone, Debug, PartialEq)]
pub struct Csr {
    rows: usize,
    cols: usize,
    offsets: Vec<u32>,
    indices: Vec<u32>,
    values: Vec<f32>,
}

fn overflow() -> TensorError {
    TensorError::new(ErrorCode::SizeOverflow, "sparse matrix size overflow")
}

fn check_shape(rows: usize, cols: usize, nnz: usize) -> Result<(), TensorError> {
    if rows == 0 || cols == 0 {
        return Err(TensorError::new(
            ErrorCode::ShapeMismatch,
            "empty sparse matrix dimension",
        ));
    }
    if [rows, cols, nnz].iter().any(|&n| n > u32::MAX as usize) {
        return Err(overflow());
    }
    Ok(())
}

fn check_indices(indices: &[u32], bound: usize, nnz: usize) -> Result<(), TensorError> {
    if indices.len() != nnz {
        return Err(TensorError::new(
            ErrorCode::InvalidBuffer,
            "expected one index per sparse entry",
        ));
    }
    if indices.iter().any(|&i| i as usize >= bound) {
        return Err(TensorError::new(
            ErrorCode::IndexOutOfRange,
            "sparse index outside matrix",
        ));
    }
    Ok(())
}

impl Coo {
    /// Validate and copy all three arrays. Rows and columns may be unsorted.
    pub fn new(
        rows: usize,
        cols: usize,
        row_indices: &[u32],
        col_indices: &[u32],
        values: &[f32],
    ) -> Result<Self, TensorError> {
        check_shape(rows, cols, values.len())?;
        check_indices(row_indices, rows, values.len())?;
        check_indices(col_indices, cols, values.len())?;
        values.len().checked_mul(12).ok_or_else(overflow)?;
        Ok(Self {
            rows,
            cols,
            row_indices: row_indices.to_vec(),
            col_indices: col_indices.to_vec(),
            values: values.to_vec(),
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    pub fn nnz(&self) -> usize {
        self.values.len()
    }
    pub fn row_indices(&self) -> &[u32] {
        &self.row_indices
    }
    pub fn col_indices(&self) -> &[u32] {
        &self.col_indices
    }
    pub fn values(&self) -> &[f32] {
        &self.values
    }
    /// Logical payload in bytes before merging duplicates.
    pub fn storage_bytes(&self) -> usize {
        self.nnz() * 12
    }

    /// Group entries by row without allocating a dense matrix. Convert once
    /// and reuse the returned matrix for subsequent products.
    pub fn to_csr(&self, policy: Duplicates) -> Result<Csr, TensorError> {
        let count = self.rows.checked_add(1).ok_or_else(overflow)?;
        check_csr_bytes(count, self.nnz())?;
        let mut offsets = vec![0u32; count];
        for &r in &self.row_indices {
            offsets[r as usize + 1] += 1;
        }
        let mut total = 0;
        for end in &mut offsets[1..] {
            total += *end;
            *end = total;
        }
        let (indices, values) = if self.row_indices.is_sorted() {
            (self.col_indices.clone(), self.values.clone())
        } else {
            // Fill backwards from the row ends to keep ties in input order.
            // The decremented ends become row starts, including empty rows.
            let mut indices = vec![0u32; self.nnz()];
            let mut values = vec![0f32; self.nnz()];
            for i in (0..self.nnz()).rev() {
                let end = &mut offsets[self.row_indices[i] as usize + 1];
                *end -= 1;
                indices[*end as usize] = self.col_indices[i];
                values[*end as usize] = self.values[i];
            }
            offsets.copy_within(1.., 0);
            offsets[self.rows] = total;
            (indices, values)
        };
        Csr {
            rows: self.rows,
            cols: self.cols,
            offsets,
            indices,
            values,
        }
        .canonicalize(policy)
    }
}

fn check_csr_bytes(count: usize, nnz: usize) -> Result<(), TensorError> {
    count
        .checked_mul(4)
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .and_then(|n| n.checked_add(nnz.checked_mul(8)?))
        .ok_or_else(overflow)?;
    Ok(())
}

impl Csr {
    /// Validate row boundaries, sort each row and apply the duplicate policy.
    /// Equal successive offsets represent an empty row.
    pub fn new(
        rows: usize,
        cols: usize,
        offsets: &[u32],
        indices: &[u32],
        values: &[f32],
        policy: Duplicates,
    ) -> Result<Self, TensorError> {
        check_shape(rows, cols, values.len())?;
        if offsets.len() != rows.checked_add(1).ok_or_else(overflow)?
            || offsets[0] != 0
            || offsets[rows] as usize != values.len()
            || !offsets.is_sorted()
        {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "invalid CSR row offsets",
            ));
        }
        check_indices(indices, cols, values.len())?;
        check_csr_bytes(offsets.len(), values.len())?;
        Self {
            rows,
            cols,
            offsets: offsets.to_vec(),
            indices: indices.to_vec(),
            values: values.to_vec(),
        }
        .canonicalize(policy)
    }

    fn canonicalize(mut self, policy: Duplicates) -> Result<Self, TensorError> {
        let mut scratch = Vec::new();
        let mut start = 0;
        let mut write = 0;
        for boundary in &mut self.offsets[1..] {
            let end = *boundary as usize;
            if !self.indices[start..end].is_sorted() {
                scratch.clear();
                scratch.extend((start..end).map(|i| (self.indices[i], self.values[i])));
                // Stable sort preserves the order of additions at each coordinate.
                scratch.sort_by_key(|&(column, _)| column);
                for (i, &(column, value)) in (start..end).zip(&scratch) {
                    self.indices[i] = column;
                    self.values[i] = value;
                }
            }
            let row_start = write;
            for i in start..end {
                if write > row_start && self.indices[write - 1] == self.indices[i] {
                    if policy == Duplicates::Reject {
                        return Err(TensorError::new(
                            ErrorCode::InvalidBuffer,
                            "duplicate sparse coordinate",
                        ));
                    }
                    let value = self.values[i];
                    self.values[write - 1] += value;
                } else {
                    if write != i {
                        self.indices[write] = self.indices[i];
                        self.values[write] = self.values[i];
                    }
                    write += 1;
                }
            }
            start = end;
            *boundary = write as u32;
        }
        self.indices.truncate(write);
        self.values.truncate(write);
        Ok(self)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    /// Number of stored entries, including explicit zeros.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }
    pub fn values(&self) -> &[f32] {
        &self.values
    }
    /// Logical payload in bytes after merging duplicates.
    pub fn storage_bytes(&self) -> usize {
        self.offsets.len() * 4 + self.nnz() * 8
    }

    /// Check the element count of the dense right operand and return the
    /// element count of the dense result. Both are row-major Float32 matrices.
    pub fn product_len(&self, rhs_len: usize, width: usize) -> Result<usize, TensorError> {
        product_len(self.rows, self.cols, rhs_len, width)
    }
}

/// Validate a sparse product when only the dimensions of the resident sparse
/// operand are available. Lengths count Float32 elements.
pub fn product_len(
    rows: usize,
    cols: usize,
    rhs_len: usize,
    width: usize,
) -> Result<usize, TensorError> {
    check_shape(rows, cols, 0)?;
    check_shape(cols, width, 0)?;
    let elements = |rows: usize| {
        rows.checked_mul(width)
            .filter(|&n| n <= isize::MAX as usize / 4)
            .ok_or_else(overflow)
    };
    if elements(cols)? != rhs_len {
        return Err(TensorError::new(
            ErrorCode::ShapeMismatch,
            "wrong dense operand length",
        ));
    }
    elements(rows)
}
