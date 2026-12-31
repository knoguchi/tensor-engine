use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_runtime::{Device, DeviceSession, TileIo};

struct Scatter<'a> {
    inputs: &'a [TensorBatch<'a>],
    out: Vec<Vec<f32>>,
}
impl TileIo for Scatter<'_> {
    fn random_writes(&self) -> bool {
        true
    }
    fn read(&mut self, i: usize, offset: usize, dst: &mut [u8]) -> Result<(), TensorError> {
        dst.copy_from_slice(self.inputs[i].data.subview(offset, dst.len()).as_slice()?);
        Ok(())
    }
    fn write(&mut self, i: usize, offset: usize, src: &[u8]) -> Result<(), TensorError> {
        MutableBufferView::from_slice(&mut self.out[i])
            .subview(offset, src.len())
            .overwrite_bytes()?
            .copy_from_slice(src);
        Ok(())
    }
}
pub fn check(dev: &mut impl Device, native: bool) {
    let x: Vec<_> = (0..2 * 3 * 257 * 5).map(|i| (i % 11) as f32 - 5.).collect();
    let bias: Vec<_> = (0..257).map(|i| (i % 7) as f32).collect();
    let types = [
        TensorDescriptor::new(DType::Float32, [3, 257, 5]),
        TensorDescriptor::new(DType::Float32, [257]),
    ];
    let args = [&x, &bias]
        .into_iter()
        .enumerate()
        .map(|(i, v)| TensorBatch {
            descriptor: types[i].clone(),
            rows: 2,
            is_constant: i == 1,
            data: BufferView::from_slice(v),
        })
        .collect::<Vec<_>>();
    let mut s = DeviceSession::new(dev);
    for body in [
        "(output z (transpose z 2 0 1) (reduce_sum z 2) (reduce_max z 2) (reduce_min z 0))",
        "(output (add z (reduce_sum z 2)))",
    ] {
        let ir:tensor_engine_ir::Graph=format!("(graph (per_row x Float32) (shared b Float32) (let* ((z (add (transpose x 0 2 1) b))) {body}))").parse().unwrap();
        let g = ir.resolve(&types).unwrap();
        let blank = || {
            g.output_descriptors()
                .iter()
                .map(|d| vec![f32::NAN; d.byte_size(2).unwrap() / 4])
                .collect::<Vec<_>>()
        };
        fn targets<'a>(
            v: &'a mut [Vec<f32>],
            types: &[TensorDescriptor],
        ) -> Vec<TensorBatchOutput<'a>> {
            v.iter_mut()
                .zip(types)
                .map(|(v, d)| TensorBatchOutput {
                    descriptor: d.clone(),
                    rows: 2,
                    data: MutableBufferView::from_slice(v),
                })
                .collect()
        }
        let mut reference = blank();
        tensor_engine_runtime::execute(
            &g,
            &args,
            &mut targets(&mut reference, g.output_descriptors()),
        )
        .unwrap();
        for budget in [2048, 4096] {
            let mut y = blank();
            let r = s
                .execute_streaming(
                    &g,
                    &args,
                    &[None, Some([7; 16])],
                    &mut targets(&mut y, g.output_descriptors()),
                    budget,
                )
                .unwrap();
            assert!(r.tiles > 2 && r.peak_bytes <= budget, "{r:?}");
            if native {
                assert!(r.peak_bytes > 0);
            }
            assert_eq!(y, reference);
            let mut io = Scatter {
                inputs: &args,
                out: blank(),
            };
            let h = s
                .execute_host_stream(&g, 2, budget, budget, &mut io)
                .unwrap();
            assert!(h.host_reserved_peak <= budget && h.device.tiles > 2);
            assert_eq!(io.out, reference);
        }
    }
    let ir: tensor_engine_ir::Graph =
        "(graph (per_row x Float32) (output (add x (transpose x 1 0))))"
            .parse()
            .unwrap();
    assert!(
        ir.resolve(&[TensorDescriptor::new(DType::Float32, [17, 17])])
            .unwrap()
            .axis_tiles()
            .is_empty()
    );
}
