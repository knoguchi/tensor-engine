//! Opt-in 16-bit arithmetic. These modules are independent of storage-only MatMul.
use super::*;
use tensor_engine_core::native_half::{Accumulation, HalfOp};

pub(super) struct Functions {
    binary: CudaFunction,
    native: CudaFunction,
    wide: CudaFunction,
}

impl Functions {
    fn load(context: &Arc<CudaContext>, bf16: bool) -> Result<Self, TensorError> {
        let (ptx, prefix) = if bf16 {
            if context
                .compute_capability()
                .map_err(|e| driver_error("query compute capability", &e))?
                .0
                < 8
            {
                return Err(error(
                    ErrorCode::UnsupportedDType,
                    "native BFloat16 requires SM80 or later",
                ));
            }
            (
                include_str!(concat!(env!("OUT_DIR"), "/native_bfloat.ptx")),
                "bf16",
            )
        } else {
            (
                include_str!(concat!(env!("OUT_DIR"), "/native_half.ptx")),
                "fp16",
            )
        };
        let module = context
            .load_module(Ptx::from_src(ptx))
            .map_err(|e| driver_error("load native half module", &e))?;
        let load = |name| {
            module
                .load_function(&format!("{prefix}_{name}"))
                .map_err(|e| driver_error("load native half kernel", &e))
        };
        Ok(Self {
            binary: load("binary")?,
            native: load("matmul")?,
            wide: load("matmul_f32")?,
        })
    }
}

impl Device {
    /// Enqueue arithmetic on matching contiguous 16-bit buffers. Both operands
    /// and the result use the specified encoding. No CPU fallback.
    pub fn native_half(
        &mut self,
        op: HalfOp,
        encoding: Encoding,
        lhs: &GraphBuffer,
        rhs: &GraphBuffer,
    ) -> Result<GraphBuffer, TensorError> {
        self.graph_kernel = None;
        if !lhs.is_on(self) || !rhs.is_on(self) {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "half operands belong to another stream",
            ));
        }
        let count = op.output_len(encoding, lhs.byte_len(), rhs.byte_len())?;
        let bf16 = encoding == Encoding::BFloat16;
        let slot = &mut self.half_functions[usize::from(bf16)];
        if slot.is_none() {
            *slot = Some(Functions::load(self.stream.context(), bf16)?);
        }
        let functions = slot.as_ref().unwrap();
        let mut out = GraphBuffer::uninit(&self.stream, count * 2)?;
        let name = match op {
            HalfOp::MatMul {
                m,
                k,
                n,
                accumulation,
            } => {
                let (m, k, n) = (m as u32, k as u32, n as u32);
                let wide = accumulation == Accumulation::Float32;
                let kernel = if wide {
                    &functions.wide
                } else {
                    &functions.native
                };
                let cfg = LaunchConfig {
                    grid_dim: (n.div_ceil(16), m.div_ceil(16).min(65535), 1),
                    block_dim: (16, 16, 1),
                    shared_mem_bytes: 0,
                };
                let mut args = self.stream.launch_builder(kernel);
                args.arg(lhs.values())
                    .arg(rhs.values())
                    .arg(out.values_mut())
                    .arg(&m)
                    .arg(&k)
                    .arg(&n);
                // SAFETY: output_len checked the three matrix extents. The kernel
                // bounds both tile loads and writes every output exactly once.
                unsafe { args.launch(cfg) }.map_err(|e| driver_error("native half product", &e))?;
                match (bf16, wide) {
                    (false, false) => "fp16_matmul",
                    (false, true) => "fp16_matmul_f32",
                    (true, false) => "bf16_matmul",
                    (true, true) => "bf16_matmul_f32",
                }
            }
            _ => {
                let count = count as u32;
                let code = match op {
                    HalfOp::Add => 0u32,
                    HalfOp::Sub => 1,
                    HalfOp::Mul => 2,
                    _ => unreachable!(),
                };
                let cfg = LaunchConfig {
                    grid_dim: (count.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut args = self.stream.launch_builder(&functions.binary);
                args.arg(lhs.values())
                    .arg(rhs.values())
                    .arg(out.values_mut())
                    .arg(&count)
                    .arg(&code);
                // SAFETY: output_len checked both inputs. The kernel writes all
                // count 16-bit elements and guards the last partial block.
                unsafe { args.launch(cfg) }.map_err(|e| driver_error("native half binary", &e))?;
                if bf16 { "bf16_binary" } else { "fp16_binary" }
            }
        };
        self.graph_kernel = Some(name);
        Ok(out)
    }
}
