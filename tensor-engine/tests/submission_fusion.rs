//! Compare a joined graph with two independent submissions and a host update.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::{Cones, Device, Expressions};
use tensor_engine_ir::Graph;
#[cfg(target_os = "macos")]
use tensor_engine_metal::{Device, Expressions};
use tensor_engine_runtime::DeviceSession;

fn run(device: &mut Device, graph: &Graph, values: &[&[f32]]) -> (Vec<Vec<f32>>, usize) {
    let types: Vec<_> = values
        .iter()
        .map(|x| TensorDescriptor::new(DType::Float32, [x.len()]))
        .collect();
    let g = graph.resolve(&types).unwrap();
    let inputs: Vec<_> = values
        .iter()
        .zip(&types)
        .map(|(x, d)| TensorBatch {
            descriptor: d.clone(),
            rows: 1,
            is_constant: false,
            data: BufferView::from_slice(x),
        })
        .collect();
    let mut data: Vec<_> = g
        .output_descriptors()
        .iter()
        .map(|d| vec![f32::NAN; d.shape[0]])
        .collect();
    let mut outputs: Vec<_> = data
        .iter_mut()
        .zip(g.output_descriptors())
        .map(|(x, d)| TensorBatchOutput {
            descriptor: d.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(x),
        })
        .collect();
    #[cfg(target_os = "linux")]
    let cones = Cones::new(graph);
    let mut session = DeviceSession::new(device);
    #[cfg(target_os = "linux")]
    session.set_fusion(Expressions::new(&cones));
    #[cfg(target_os = "macos")]
    session.set_fusion(Expressions::new(&g, 1));
    session.set_profiling(true);
    session
        .execute(&g, &inputs, &[], &mut outputs, 1 << 24)
        .unwrap();
    let steps = session.profile();
    assert!(steps.iter().all(|s| s.on_device && s.shared_cpu_rows == 0));
    (data, steps.len())
}

#[test]
#[ignore = "requires CUDA or Metal"]
fn private_edge_fuses_and_retained_output_survives_an_update() {
    let mut gpu = Device::new().unwrap();
    let first = || {
        "(graph (per_row x Float32) (output (mul x x)))"
            .parse::<Graph>()
            .unwrap()
    };
    let second: Graph = "(graph (per_row a Float32) (per_row b Float32) (output (add a b)))"
        .parse()
        .unwrap();
    let links = [Some(0), None];
    let joined = first().fuse_submissions(&second, &links, &[]).unwrap();
    let observed = first().fuse_submissions(&second, &links, &[0]).unwrap();
    let x: Vec<_> = (0..257).map(|i| i as f32 - 100.).collect();
    let bias = [1.5];
    let (mut mid, p) = run(&mut gpu, &first(), &[&x]);
    let (expected, c) = run(&mut gpu, &second, &[&mid[0], &bias]);
    let (direct, steps) = run(&mut gpu, &joined, &[&x, &bias]);
    assert_eq!(direct, expected);
    assert_eq!((p + c, steps), (2, 1));
    let (retained, _) = run(&mut gpu, &observed, &[&x, &bias]);
    assert_eq!(retained[0], expected[0]);
    assert_eq!(retained[1], mid[0]);
    // A write requires a new submission. It cannot change the exported value.
    mid[0][0] = 3.;
    let (changed, _) = run(&mut gpu, &second, &[&mid[0], &bias]);
    assert_eq!(changed[0][0], 4.5);
    assert_eq!(retained[1][0], 10000.);
}
