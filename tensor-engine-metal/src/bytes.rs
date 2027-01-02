//! Products with 8-bit weights, shared by direct and graph execution.
use super::{Device, Encoder, Pipeline, SharedBuffer};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLGPUFamily};
use tensor_engine_core::TensorError;
use tensor_engine_runtime::strided::Bytes;

pub(super) struct Pipelines {
    quantize: Pipeline,
    rows_i8: Pipeline,
    rows_q8: Pipeline,
    /// For `Int8` and `Q8_0`. Need the matrix instructions of Apple GPUs.
    tiles: Option<[Pipeline; 2]>,
}

impl Pipelines {
    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        pipeline: impl Fn(&str) -> Result<Pipeline, TensorError>,
    ) -> Result<Self, TensorError> {
        let tiles = if device.supportsFamily(MTLGPUFamily::Apple7) {
            let tiles = [pipeline("tiles_i8")?, pipeline("tiles_q8")?];
            let fits = |tiles: &Pipeline| {
                tiles.threadExecutionWidth() == 32 && tiles.maxTotalThreadsPerThreadgroup() >= 256
            };
            tiles.iter().all(fits).then_some(tiles)
        } else {
            None
        };
        Ok(Self {
            quantize: pipeline("quantize")?,
            rows_i8: pipeline("rows_i8")?,
            rows_q8: pipeline("rows_q8")?,
            tiles,
        })
    }
}

/// `Bytes` of the kernels.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    stored: u32,
    rows: u32,
    k: u32,
    m: u32,
    groups: u32,
    matrices: u32,
    repeat: u32,
    period: u32,
    accumulate: u32,
}

impl Device {
    /// Encodes `call`, whose operands must be inside of the buffers: the left
    /// operand, the weights, and the indices if it selects matrices.
    pub(super) fn bytes(
        &self,
        encoder: &Encoder,
        call: &Bytes,
        inputs: &[&SharedBuffer],
        out: &SharedBuffer,
        accumulate: bool,
    ) -> Result<(), TensorError> {
        let kernels = &self.byte_products;
        let params = Params {
            stored: call.stored,
            rows: call.rows,
            k: call.k,
            m: call.m,
            groups: call.groups(),
            matrices: call.matrices,
            repeat: call.repeat,
            period: call.period,
            accumulate: u32::from(accumulate),
        };
        // The left rows are rounded to 8 bits first, then multiplied.
        let quantized = self.graph_buffer(call.quantized_bytes())?;
        let scales = self.graph_buffer(call.scales() * size_of::<f32>())?;
        let (quantized, scales) = (&quantized.buffer, &scales.buffer);
        self.step(
            encoder,
            &kernels.quantize,
            &[inputs[0], quantized, scales],
            &params,
            [call.scales(), 1, 1],
        );
        // As measured. Fewer rows do not fill a tile.
        let least = if call.is_q8 { 8 } else { 4 };
        let (rows, m) = (call.rows as usize, call.m as usize);
        if let Some(tiles) = &kernels.tiles
            && call.matrices == 0
            && call.rows >= least
        {
            self.groups(
                encoder,
                &tiles[usize::from(call.is_q8)],
                &[quantized, scales, inputs[1], out],
                &params,
                rows.div_ceil(32) * m.div_ceil(64),
            );
            return Ok(());
        }
        let indices = inputs.get(2).unwrap_or(&inputs[0]);
        let buffers = [
            quantized,
            scales,
            inputs[1],
            out,
            indices,
            &self.invalid_index,
        ];
        if call.is_q8 {
            let pipeline = &kernels.rows_q8;
            let blocks = m.div_ceil(pipeline.threadExecutionWidth());
            self.groups(encoder, pipeline, &buffers, &params, rows * blocks);
        } else {
            self.step(encoder, &kernels.rows_i8, &buffers, &params, [m, rows, 1]);
        }
        Ok(())
    }
}
