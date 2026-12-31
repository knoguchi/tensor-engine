use tensor_engine_core::{BufferView, DType, Encoding, Q8Block, TensorBatch, TensorDescriptor};

pub const SHAPE: (usize, usize, usize, usize) = (32, 512, 1024, 8);
pub const ROWS: [usize; 5] = [128, 512, 1024, 2048, 4096];

pub fn blocks() -> Vec<Q8Block> {
    let (groups, k, n, _) = SHAPE;
    (0..groups * n * (k / 32))
        .map(|i| Q8Block {
            scale: if i % 3 == 0 { 0x3800u16 } else { 0xbc00u16 }.to_le_bytes(),
            values: std::array::from_fn(|j| ((i * 7 + j * 11) % 19) as i8 - 9),
        })
        .collect()
}

pub fn weights(blocks: &[Q8Block]) -> TensorBatch<'_> {
    let (groups, k, n, _) = SHAPE;
    TensorBatch {
        descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [groups, k, n]),
        data: BufferView::from_slice(blocks),
        rows: 1,
        is_constant: true,
    }
}

pub fn inputs(rows: usize) -> (Vec<f32>, Vec<u32>) {
    let (groups, k, _, selections) = SHAPE;
    // Scale one makes both quantization rules exact for this fixture.
    let x: Vec<_> = (0..rows * k)
        .map(|i| {
            if i % 32 == 0 {
                127.
            } else {
                (i % 17) as f32 - 8.
            }
        })
        .collect();
    let ids: Vec<_> = (0..rows * selections)
        .map(|i| {
            let row = (i / selections) as u32;
            (row.wrapping_mul(2654435761) >> 27).wrapping_add((i % selections) as u32 * 7)
                % groups as u32
        })
        .collect();
    (x, ids)
}
