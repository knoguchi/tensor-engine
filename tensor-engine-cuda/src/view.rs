//! Operators that move elements without arithmetic, on the device: `slice`,
//! `transpose`, `concat` and `gather`, as `tensor_engine_cpu::ops` computes
//! them. The element types are `Float32`, `Float64`, `Int8`, `UInt32` and
//! `Q8_0` blocks; the kernels copy the bytes of each element.

use cudarc::driver::{CudaSlice, PushKernelArg};
use tensor_engine_core::{
    DType, ErrorCode, Q8Block, TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError,
};

use crate::dev::{DevValue, Q8_BLOCK_BYTES, U32x8, U64x8, stored_rows};
use crate::unary::launch_config;
use crate::{Device, driver_error, error, q8_bytes};

/// Most dimensions that `transpose` takes.
const MAX_RANK: usize = 8;
/// Values in a `Q8_0` block.
const GROUP: usize = 32;

impl Device {
    /// Copies positions `start..` of `axis` of `input`, as many as `output`
    /// has along that axis, as `ops::slice` does.
    pub fn slice(
        &self,
        input: &TensorBatch<'_>,
        axis: usize,
        start: usize,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let value = self.upload_batch(input)?;
        let out = self.slice_dev(&value, axis, start, &output.descriptor, output.rows, false)?;
        self.download_to(&out, output)
    }

    /// Axis `i` of `output` is axis `permutation[i]` of `input`, as
    /// `ops::transpose` computes it.
    pub fn transpose(
        &self,
        input: &TensorBatch<'_>,
        permutation: &[usize],
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let value = self.upload_batch(input)?;
        let out =
            self.transpose_dev(&value, permutation, &output.descriptor, output.rows, false)?;
        self.download_to(&out, output)
    }

    /// Joins `lhs` and `rhs` along `axis`, as `ops::concat` does.
    pub fn concat(
        &self,
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        axis: usize,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let a = self.upload_batch(lhs)?;
        let b = self.upload_batch(rhs)?;
        let out = self.concat_dev(&a, &b, axis, &output.descriptor, output.rows, false)?;
        self.download_to(&out, output)
    }

    /// Selects the positions of `axis` that `indices` names, as `ops::gather`
    /// does. The indices are `UInt32`. An index past the axis is an error.
    pub fn gather(
        &self,
        input: &TensorBatch<'_>,
        indices: &TensorBatch<'_>,
        axis: usize,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let value = self.upload_batch(input)?;
        let idx = self.upload_batch(indices)?;
        let fault = self.new_fault()?;
        let out = self.gather_dev(
            &value,
            &idx,
            axis,
            &output.descriptor,
            output.rows,
            false,
            &fault,
        )?;
        self.check_fault(&fault, "gather")?;
        self.download_to(&out, output)
    }

    /// `slice` on device values, for `rows` rows of `desc`.
    pub(crate) fn slice_dev(
        &self,
        input: &DevValue,
        axis: usize,
        start: usize,
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<DevValue, TensorError> {
        let elem = plain_element_size(desc.dtype, "slice")?;
        if input.desc.dtype != desc.dtype {
            return Err(error(
                ErrorCode::DTypeMismatch,
                "slice keeps the element type",
            ));
        }
        let in_shape = &input.desc.shape;
        let out_shape = &desc.shape;
        if axis >= in_shape.len() || out_shape.len() != in_shape.len() {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "slice axis is out of range",
            ));
        }
        let len = out_shape[axis];
        if start + len > in_shape[axis]
            || out_shape
                .iter()
                .enumerate()
                .any(|(i, &d)| i != axis && d != in_shape[i])
        {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "slice does not fit the input",
            ));
        }
        let rows = stored_rows(rows, shared);
        let inner: usize = in_shape[axis + 1..].iter().product();
        let block = len * inner;
        let in_block = in_shape[axis] * inner;
        let per_row: usize = out_shape.iter().product();
        let total = self.total(per_row, rows)?;
        let out = self.alloc_value(desc, rows, shared)?;
        if total == 0 {
            return Ok(out);
        }
        let total_u64 = total as u64;
        let elem_u64 = elem as u64;
        let per_row_u64 = per_row as u64;
        let in_row = input.row_elements();
        let block_u64 = block as u64;
        let in_block_u64 = in_block as u64;
        let start_inner = (start * inner) as u64;
        let mut builder = self.stream.launch_builder(&self.slice_bytes);
        builder
            .arg(&*input.buf)
            .arg(&*out.buf)
            .arg(&total_u64)
            .arg(&elem_u64)
            .arg(&per_row_u64)
            .arg(&in_row)
            .arg(&block_u64)
            .arg(&in_block_u64)
            .arg(&start_inner);
        // SAFETY: the arguments match the parameters of `slice_bytes`, and the
        // grid covers every output element, which the kernel checks again.
        unsafe { builder.launch(launch_config(total)?) }
            .map_err(|e| driver_error("launch the kernel", &e))?;
        Ok(out)
    }

    /// `transpose` on device values, for `rows` rows of `desc`.
    pub(crate) fn transpose_dev(
        &self,
        input: &DevValue,
        permutation: &[usize],
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<DevValue, TensorError> {
        let elem = plain_element_size(desc.dtype, "transpose")?;
        if input.desc.dtype != desc.dtype {
            return Err(error(
                ErrorCode::DTypeMismatch,
                "transpose keeps the element type",
            ));
        }
        let in_shape = &input.desc.shape;
        let rank = in_shape.len();
        if rank > MAX_RANK || permutation.len() != rank {
            return Err(error(
                ErrorCode::UnsupportedRank,
                format!("transpose takes at most {MAX_RANK} dimensions"),
            ));
        }
        let mut sorted = permutation.to_vec();
        sorted.sort_unstable();
        if sorted.iter().enumerate().any(|(i, &axis)| i != axis) {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "permutation is not a permutation",
            ));
        }
        let permuted: Vec<usize> = permutation.iter().map(|&axis| in_shape[axis]).collect();
        if desc.shape != permuted {
            return Err(error(
                ErrorCode::OutputMismatch,
                "output has the wrong shape",
            ));
        }
        // Element steps of the input, row-major.
        let mut input_strides = vec![1u64; rank];
        for axis in (0..rank.saturating_sub(1)).rev() {
            input_strides[axis] = input_strides[axis + 1] * in_shape[axis + 1] as u64;
        }
        let strides: Vec<u64> = permutation
            .iter()
            .map(|&axis| input_strides[axis])
            .collect();

        let rows = stored_rows(rows, shared);
        let per_row: usize = permuted.iter().product();
        let total = self.total(per_row, rows)?;
        let out = self.alloc_value(desc, rows, shared)?;
        if total == 0 {
            return Ok(out);
        }
        let dims = U32x8::from_usize(&permuted)?;
        let strides = U64x8::from_u64(&strides)?;
        let total_u64 = total as u64;
        let elem_u64 = elem as u64;
        let per_row_u64 = per_row as u64;
        let in_row = input.row_elements();
        let rank_u32 = rank as u32;
        let mut builder = self.stream.launch_builder(&self.transpose_bytes);
        builder
            .arg(&*input.buf)
            .arg(&*out.buf)
            .arg(&total_u64)
            .arg(&elem_u64)
            .arg(&per_row_u64)
            .arg(&in_row)
            .arg(&rank_u32)
            .arg(&dims)
            .arg(&strides);
        // SAFETY: the arguments match the parameters of `transpose_bytes`, and
        // the grid covers every output element, which the kernel checks again.
        unsafe { builder.launch(launch_config(total)?) }
            .map_err(|e| driver_error("launch the kernel", &e))?;
        Ok(out)
    }

    /// `concat` on device values, for `rows` rows of `desc`.
    pub(crate) fn concat_dev(
        &self,
        lhs: &DevValue,
        rhs: &DevValue,
        axis: usize,
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<DevValue, TensorError> {
        let elem = plain_element_size(desc.dtype, "concat")?;
        if lhs.desc.dtype != desc.dtype || rhs.desc.dtype != desc.dtype {
            return Err(error(
                ErrorCode::DTypeMismatch,
                "concat needs one element type",
            ));
        }
        let (l, r) = (&lhs.desc.shape, &rhs.desc.shape);
        if axis >= l.len() || r.len() != l.len() {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "concat axis is out of range",
            ));
        }
        let mut expected = l.clone();
        expected[axis] = l[axis] + r[axis];
        if (0..l.len()).any(|i| i != axis && l[i] != r[i]) || desc.shape != expected {
            return Err(error(
                ErrorCode::OutputMismatch,
                "concat shapes do not match",
            ));
        }
        let rows = stored_rows(rows, shared);
        let inner: usize = l[axis + 1..].iter().product();
        let lhs_block = (l[axis] * inner) as u64;
        let rhs_block = (r[axis] * inner) as u64;
        let per_row: usize = expected.iter().product();
        let total = self.total(per_row, rows)?;
        let out = self.alloc_value(desc, rows, shared)?;
        if total == 0 {
            return Ok(out);
        }
        let total_u64 = total as u64;
        let elem_u64 = elem as u64;
        let per_row_u64 = per_row as u64;
        let lhs_row = lhs.row_elements();
        let rhs_row = rhs.row_elements();
        let mut builder = self.stream.launch_builder(&self.concat_bytes);
        builder
            .arg(&*lhs.buf)
            .arg(&*rhs.buf)
            .arg(&*out.buf)
            .arg(&total_u64)
            .arg(&elem_u64)
            .arg(&per_row_u64)
            .arg(&lhs_row)
            .arg(&rhs_row)
            .arg(&lhs_block)
            .arg(&rhs_block);
        // SAFETY: the arguments match the parameters of `concat_bytes`, and the
        // grid covers every output element, which the kernel checks again.
        unsafe { builder.launch(launch_config(total)?) }
            .map_err(|e| driver_error("launch the kernel", &e))?;
        Ok(out)
    }

    /// `gather` on device values, for `rows` rows of `desc`. An index past the
    /// axis sets `fault`, which the caller checks once its work is done.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gather_dev(
        &self,
        input: &DevValue,
        indices: &DevValue,
        axis: usize,
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
        fault: &CudaSlice<u32>,
    ) -> Result<DevValue, TensorError> {
        let elem = element_size(desc.dtype)?;
        if input.desc.dtype != desc.dtype {
            return Err(error(
                ErrorCode::DTypeMismatch,
                "gather needs the element type of its input",
            ));
        }
        if indices.desc.dtype != DType::UInt32 {
            return Err(error(
                ErrorCode::DTypeMismatch,
                "gather needs UInt32 indices",
            ));
        }
        let in_shape = &input.desc.shape;
        if axis >= in_shape.len() {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "gather axis is out of range",
            ));
        }
        let len = in_shape[axis];
        let idx_shape = &indices.desc.shape;
        let mut expected = in_shape[..axis].to_vec();
        expected.extend_from_slice(idx_shape);
        expected.extend_from_slice(&in_shape[axis + 1..]);
        if desc.shape != expected {
            return Err(error(
                ErrorCode::OutputMismatch,
                "output has the wrong shape",
            ));
        }
        let idx_len: usize = idx_shape.iter().product();
        // `Q8_0` blocks are moved whole, and the columns of a matrix are runs of
        // blocks, as `ops::gather` takes them.
        let (len, inner, unit) = if input.desc.dtype == DType::Q8_0 {
            let rank = in_shape.len();
            let inner = if axis + 1 == rank && rank >= 2 {
                in_shape[axis - 1]
            } else if axis + 2 < rank {
                in_shape[axis + 1..].iter().product()
            } else {
                return Err(error(
                    ErrorCode::UnsupportedRank,
                    "gather of Q8_0 needs a column or a matrix axis",
                ));
            };
            if inner % GROUP != 0 {
                return Err(error(
                    ErrorCode::ShapeMismatch,
                    "Q8_0 rows need a multiple of 32 values",
                ));
            }
            (len, inner / GROUP, GROUP)
        } else {
            (len, in_shape[axis + 1..].iter().product(), 1)
        };
        let rows = stored_rows(rows, shared);
        let per_row: usize = expected.iter().product::<usize>() / unit;
        let total = self.total(per_row, rows)?;
        let out = self.alloc_value(desc, rows, shared)?;
        if total == 0 || idx_len == 0 {
            return Ok(out);
        }
        let in_row = input.row_elements() / unit as u64;
        let idx_row = if indices.shared { 0 } else { idx_len as u64 };
        let total_u64 = total as u64;
        let elem_u64 = elem as u64;
        let per_row_u64 = per_row as u64;
        let idx_len_u64 = idx_len as u64;
        let len_u64 = len as u64;
        let inner_u64 = inner as u64;
        let mut builder = self.stream.launch_builder(&self.gather_bytes);
        builder
            .arg(&*input.buf)
            .arg(&*indices.buf)
            .arg(&*out.buf)
            .arg(fault)
            .arg(&total_u64)
            .arg(&elem_u64)
            .arg(&per_row_u64)
            .arg(&in_row)
            .arg(&idx_row)
            .arg(&idx_len_u64)
            .arg(&len_u64)
            .arg(&inner_u64);
        // SAFETY: the arguments match the parameters of `gather_bytes`, and the
        // grid covers every output element, which the kernel checks again.
        unsafe { builder.launch(launch_config(total)?) }
            .map_err(|e| driver_error("launch the kernel", &e))?;
        Ok(out)
    }

    /// A zeroed flag that kernels set when they meet a bad index.
    pub(crate) fn new_fault(&self) -> Result<CudaSlice<u32>, TensorError> {
        self.stream
            .alloc_zeros::<u32>(1)
            .map_err(|e| driver_error("allocate a flag", &e))
    }

    /// Fails if a kernel that used `fault` met a bad index.
    pub(crate) fn check_fault(
        &self,
        fault: &CudaSlice<u32>,
        what: &str,
    ) -> Result<(), TensorError> {
        let flag = self
            .stream
            .clone_dtoh(fault)
            .map_err(|e| driver_error("read a flag", &e))?;
        if flag[0] != 0 {
            return Err(error(
                ErrorCode::IndexOutOfRange,
                format!("{what} has an index past its axis"),
            ));
        }
        Ok(())
    }

    /// Elements of the output over all rows, checked to fit the kernels.
    pub(crate) fn total(&self, per_row: usize, rows: usize) -> Result<usize, TensorError> {
        per_row
            .checked_mul(rows)
            .ok_or_else(|| error(ErrorCode::SizeOverflow, "output is too large"))
    }
}

/// Bytes of one element of `dtype`, for the types these operators take. A
/// `Q8_0` element is a block of 32 values.
pub(crate) fn element_size(dtype: DType) -> Result<usize, TensorError> {
    match dtype {
        DType::Float32 | DType::UInt32 => Ok(4),
        DType::Float64 => Ok(8),
        DType::Int8 => Ok(1),
        DType::Q8_0 => Ok(Q8_BLOCK_BYTES),
        other => Err(error(
            ErrorCode::UnsupportedDType,
            format!("operator does not support {other:?}"),
        )),
    }
}

/// `element_size` for the operators that do not take `Q8_0` blocks: their
/// shapes count values, not blocks.
fn plain_element_size(dtype: DType, operator: &str) -> Result<usize, TensorError> {
    if dtype == DType::Q8_0 {
        return Err(error(
            ErrorCode::UnsupportedDType,
            format!("{operator} does not support Q8_0"),
        ));
    }
    element_size(dtype)
}

/// The bytes of an operand's elements, for the element types of `element_size`.
pub(crate) fn input_bytes<'a>(operand: &TensorBatch<'a>) -> Result<&'a [u8], TensorError> {
    match operand.descriptor.dtype {
        DType::Float32 => Ok(bytes_of(operand.data.as_slice::<f32>()?)),
        DType::Float64 => Ok(bytes_of(operand.data.as_slice::<f64>()?)),
        DType::Int8 => Ok(bytes_of(operand.data.as_slice::<i8>()?)),
        DType::UInt32 => Ok(bytes_of(operand.data.as_slice::<u32>()?)),
        DType::Q8_0 => q8_bytes(operand),
        other => Err(error(
            ErrorCode::UnsupportedDType,
            format!("{other:?} is not supported"),
        )),
    }
}

/// The bytes of a slice of primitive numbers.
fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: the numbers that this module passes have no padding and every
    // byte of them is initialized, so their memory can be read as bytes.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

/// Stores `bytes`, the elements of `output` in order, as its values.
pub(crate) fn write_bytes(
    output: &mut TensorBatchOutput<'_>,
    bytes: &[u8],
) -> Result<(), TensorError> {
    // SAFETY: the uninitialized elements are only written below, through the
    // pointer, and every byte of them is written before the call returns.
    let destination: *mut u8 = unsafe {
        match output.descriptor.dtype {
            DType::Float32 => output.data.as_uninit_slice::<f32>()?.as_mut_ptr().cast(),
            DType::Float64 => output.data.as_uninit_slice::<f64>()?.as_mut_ptr().cast(),
            DType::Int8 => output.data.as_uninit_slice::<i8>()?.as_mut_ptr().cast(),
            DType::UInt32 => output.data.as_uninit_slice::<u32>()?.as_mut_ptr().cast(),
            DType::Q8_0 => output
                .data
                .as_uninit_slice::<Q8Block>()?
                .as_mut_ptr()
                .cast(),
            other => {
                return Err(error(
                    ErrorCode::UnsupportedDType,
                    format!("{other:?} is not supported"),
                ));
            }
        }
    };
    if bytes.len() != output.data.byte_len() {
        return Err(error(
            ErrorCode::InvalidBuffer,
            "the result has the wrong size",
        ));
    }
    // SAFETY: the length was checked against the output, and the copy writes
    // all of its bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), destination, bytes.len()) };
    Ok(())
}
