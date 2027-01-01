use super::{
    Arc, CudaFunction, CudaSlice, CudaStream, DType, Encoding, ErrorCode, LaunchConfig, Ptx,
    PushKernelArg, TensorError, driver_error, error, open_context,
};
use tensor_engine_core::BufferView;
use tensor_engine_ir::{BinaryOp, Node};
use tensor_engine_runtime::{Device, DeviceOp};

/// Small, synchronous driver-only backend for SM 6.1 and newer.
/// Supports contiguous Float32 addition and rank-2 products with a shared
/// right matrix. Use strict backend planning to reject unsupported operations.
pub struct PascalDevice {
    stream: Arc<CudaStream>,
    add: CudaFunction,
    matmul: CudaFunction,
    last: Option<&'static str>,
}

impl PascalDevice {
    pub fn new() -> Result<Self, TensorError> {
        Self::with_ordinal(0)
    }

    pub fn with_ordinal(ordinal: usize) -> Result<Self, TensorError> {
        let context = open_context(ordinal)?;
        let module = context
            .load_module(Ptx::from_src(include_str!("../kernels/pascal.ptx")))
            .map_err(|e| driver_error("load SM 6.1 kernels", &e))?;
        let kernel = |name| {
            module
                .load_function(name)
                .map_err(|e| driver_error(name, &e))
        };
        Ok(Self {
            stream: context.default_stream(),
            add: kernel("pascal_add")?,
            matmul: kernel("pascal_matmul")?,
            last: None,
        })
    }

    fn sync(&self) -> Result<(), TensorError> {
        self.stream
            .synchronize()
            .map_err(|e| driver_error("wait for Pascal device", &e))
    }
}

struct Call {
    bytes: [usize; 2],
    count: u32,
    matrix: Option<(u32, u32)>,
}

fn plan(op: &DeviceOp<'_>) -> Option<Call> {
    let [a, b] = op.operands else { return None };
    if op.rows == 0
        || a.offset != 0
        || b.offset != 0
        || a.is_converted
        || b.is_converted
        || (op.rows > 1 && a.is_constant)
    {
        return None;
    }
    let mut bytes = [0; 3];
    for (len, (desc, rows)) in bytes.iter_mut().zip([
        (a.descriptor, op.rows),
        (b.descriptor, if b.is_constant { 1 } else { op.rows }),
        (op.output, op.rows),
    ]) {
        if desc.dtype != DType::Float32 || desc.encoding != Encoding::Plain {
            return None;
        }
        *len = desc.byte_size(rows).ok()?;
        if *len == 0 || *len / 4 > u32::MAX as usize {
            return None;
        }
    }
    let x = a.descriptor.shape.as_slice();
    let y = b.descriptor.shape.as_slice();
    let z = op.output.shape.as_slice();
    let matrix = match op.node {
        Node::Binary {
            op: BinaryOp::Add, ..
        } if x == z && y == z && bytes[0] == bytes[1] => None,
        Node::MatMul { .. } if b.is_constant || op.rows == 1 => {
            let ([m, k], [l, n]) = (x, y) else {
                return None;
            };
            if k != l || z != [*m, *n] {
                return None;
            }
            Some((*k as u32, *n as u32))
        }
        _ => return None,
    };
    Some(Call {
        bytes: [bytes[0], bytes[1]],
        count: (bytes[2] / 4) as u32,
        matrix,
    })
}

fn invalid() -> TensorError {
    error(
        ErrorCode::InvalidBuffer,
        "unsupported Pascal operation or mismatched CUDA buffer",
    )
}

impl Device for PascalDevice {
    type Buffer = CudaSlice<u8>;
    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        plan(op).map(|_| 0)
    }
    fn last_kernel(&self) -> Option<&'static str> {
        self.last
    }

    fn upload(&mut self, data: BufferView<'_>) -> Result<Self::Buffer, TensorError> {
        let out = self
            .stream
            .clone_htod(data.as_slice::<u8>()?)
            .map_err(|e| driver_error("upload Pascal input", &e))?;
        self.sync()?;
        Ok(out)
    }
    fn download(&mut self, buffer: &Self::Buffer, data: &mut [u8]) -> Result<(), TensorError> {
        if !Arc::ptr_eq(buffer.stream(), &self.stream) || buffer.len() != data.len() {
            return Err(invalid());
        }
        self.stream
            .memcpy_dtoh(buffer, data)
            .map_err(|e| driver_error("download Pascal output", &e))?;
        self.sync()
    }
    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError> {
        self.last = None;
        let call = plan(op).ok_or_else(invalid)?;
        let &[a, b] = inputs else {
            return Err(invalid());
        };
        if [a.len(), b.len()] != call.bytes
            || inputs
                .iter()
                .any(|input| !Arc::ptr_eq(input.stream(), &self.stream))
        {
            return Err(invalid());
        }
        let (kernel, name) = if call.matrix.is_some() {
            (&self.matmul, "pascal_matmul")
        } else {
            (&self.add, "pascal_add")
        };
        let config = LaunchConfig {
            block_dim: (128, 1, 1),
            grid_dim: (call.count.div_ceil(128), 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: each in-range thread writes its entire four-byte result.
        let mut output = unsafe { self.stream.alloc::<u8>(call.count as usize * 4) }
            .map_err(|e| driver_error("allocate Pascal output", &e))?;
        let mut launch = self.stream.launch_builder(kernel);
        launch.arg(a).arg(b).arg(&mut output).arg(&call.count);
        if let Some((k, n)) = &call.matrix {
            launch.arg(k).arg(n);
        }
        // SAFETY: plan checked dense indexing, dimensions and the parameter
        // layout. All buffers are on this stream and live through completion.
        unsafe { launch.launch(config) }.map_err(|e| driver_error(name, &e))?;
        self.sync()?;
        self.last = Some(name);
        Ok(output)
    }
}
