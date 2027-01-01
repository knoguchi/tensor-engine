//! Explicit arithmetic in the storage precision, separate from Float32 graph operations.
use super::{Device, GraphBuffer, Pipeline, error, ns_error, ns_error_text, overflow, to_u32};
use objc2_foundation::NSString;
use objc2_metal::{MTLCompileOptions, MTLDevice, MTLLanguageVersion, MTLLibrary};
use tensor_engine_core::{
    Encoding, ErrorCode, TensorError,
    native_half::{Accumulation, HalfOp},
};

impl Device {
    // Keep BF16 optional. Neither Device::new nor an FP16 request should
    // require support for the bfloat type added in Metal 3.1.
    fn compile_half(&self, bfloat: bool) -> Result<Pipeline, TensorError> {
        let options = MTLCompileOptions::new();
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let mut source = String::new();
        if bfloat {
            if options.languageVersion().0 < MTLLanguageVersion::Version3_1.0 {
                return Err(error(
                    ErrorCode::UnsupportedDType,
                    "native BFloat16 needs Metal 3.1",
                ));
            }
            options.setLanguageVersion(MTLLanguageVersion::Version3_1);
            source.push_str("#define USE_BFLOAT 1\n");
        }
        source.push_str(include_str!("../kernels/native_half.metal"));
        let library = self
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
            .map_err(|e| {
                if bfloat {
                    error(
                        ErrorCode::UnsupportedDType,
                        format!("native BFloat16 unavailable: {}", ns_error_text(&e)),
                    )
                } else {
                    ns_error("compile native Float16 kernel", &e)
                }
            })?;
        let function = library
            .newFunctionWithName(&NSString::from_str("native_half"))
            .ok_or_else(|| error(ErrorCode::Internal, "missing native half kernel"))?;
        self.device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| ns_error("create native half pipeline", &e))
    }

    /// Enqueue a Float16 or BFloat16 operation with two resident operands.
    /// The output keeps the same encoding. For MatMul each product rounds
    /// before accumulation, independently of the chosen accumulator precision.
    /// BFloat16 requires Metal 3.1. Native arithmetic can flush subnormal
    /// BFloat16 operands or results to zero, including in a dot product.
    pub fn native_half(
        &mut self,
        op: HalfOp,
        encoding: Encoding,
        lhs: &GraphBuffer,
        rhs: &GraphBuffer,
    ) -> Result<GraphBuffer, TensorError> {
        if [lhs, rhs]
            .iter()
            .any(|v| !self.pool.same_queue(&v.pool) || !v.buffer.offset.is_multiple_of(2))
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid native half operand",
            ));
        }
        let len = op.output_len(encoding, lhs.len, rhs.len)?;
        let (code, m, k, n) = match op {
            HalfOp::Add => (0, 1, 0, len),
            HalfOp::Sub => (1, 1, 0, len),
            HalfOp::Mul => (2, 1, 0, len),
            HalfOp::MatMul {
                m,
                k,
                n,
                accumulation,
            } => {
                let code = match accumulation {
                    Accumulation::Native => 3,
                    Accumulation::Float32 => 4,
                };
                (code, m, k, n)
            }
        };
        to_u32(m)?;
        let args = [code, to_u32(k)?, to_u32(n)?];
        let bf = encoding == Encoding::BFloat16;
        let slot = usize::from(bf);
        if self.native_half[slot].is_none() {
            self.native_half[slot] = Some(self.compile_half(bf)?);
        }
        let kernel = self.native_half[slot].as_ref().unwrap();
        let out = self.graph_buffer(len.checked_mul(2).ok_or_else(overflow)?)?;
        self.queued(|d, q| {
            d.step(
                &*q.encoder()?,
                kernel,
                &[&lhs.buffer, &rhs.buffer, &out.buffer],
                &args,
                [n, m, 1],
            );
            Ok(())
        })?;
        Ok(out)
    }
}
