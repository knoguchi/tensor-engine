//! Exercise automatic scan recognition through the ordinary resident graph API.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", any(feature = "cuda", feature = "rocm"))
))]
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
#[cfg(all(target_os = "linux", feature = "cuda"))]
use tensor_engine_cuda::Device;
use tensor_engine_ir::{
    BinaryOp::{Add, Mul},
    Cardinality, Dim, Graph, GraphBuilder, ShapeConstraint, TensorType, ValueId,
};
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device;
#[cfg(all(target_os = "linux", feature = "rocm", not(feature = "cuda")))]
use tensor_engine_rocm::Device;
use tensor_engine_runtime::{EvictionPolicy, ResidentPipeline, execute};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Case {
    Scan,
    WrongGain,
    ReversedQuery,
    ExposeState,
}

fn token(
    g: &mut GraphBuilder,
    x: ValueId,
    i: usize,
    dims: [usize; 3],
) -> Result<ValueId, TensorError> {
    let row = g.slice(x, 0, i, 1)?;
    g.reshape(row, dims.map(Dim::Fixed))
}

// Match the ordinary slice/reshape/MatMul construction used in prefill.
// An odd step count also exercises an unbalanced concat tree.
fn unroll([t, h, d, n]: [usize; 4], case: Case) -> Result<Graph, TensorError> {
    let mut g = GraphBuilder::new();
    let [initial, query, keys, values, decays, gains] = std::array::from_fn(|_| {
        g.input(
            TensorType::new(DType::Float32, ShapeConstraint::Unknown),
            Cardinality::PerRow,
        )
    });
    // Decode reads the target from the tail of a larger packed vector.
    let values = if t == 1 {
        g.slice(values, 1, 7, h * n)?
    } else {
        values
    };
    let mut projections = Vec::new();
    let mut states = vec![initial];
    for i in 0..t {
        let time = if case == Case::ReversedQuery {
            t - 1 - i
        } else {
            i
        };
        let q = token(&mut g, query, time, [h, 1, d])?;
        let key = token(&mut g, keys, i, [h, d, 1])?;
        let value = token(&mut g, values, i, [h, 1, n])?;
        let decay = token(&mut g, decays, i, [h, 1, 1])?;
        let gain_source = if case == Case::WrongGain && i == 1 {
            decays
        } else {
            gains
        };
        let gain = token(&mut g, gain_source, i, [h, 1, 1])?;

        let s = g.binary(Mul, states[i], decay)?;
        let kt = g.transpose(key, [0, 2, 1])?;
        let prediction = g.matmul(kt, s)?;
        let minus_one = g.scalar(DType::Float32, -1.)?;
        let negative = g.binary(Mul, prediction, minus_one)?;
        let difference = g.binary(Add, value, negative)?;
        let correction = g.binary(Mul, gain, difference)?;
        let update = g.matmul(key, correction)?;
        let next = g.binary(Add, s, update)?;
        projections.push(g.matmul(q, next)?);
        states.push(next);
    }

    let y = g.concat_many(&projections, 0)?;
    let y = g.reshape(y, [t * h, n].map(Dim::Fixed))?;
    let mut outputs = vec![y, states[t]];
    if case == Case::ExposeState {
        outputs.push(states[1]);
    }
    g.finish(outputs)
}

fn check(p: &mut ResidentPipeline<Device>, shape: [usize; 4], case: Case, seed: usize) {
    let [t, h, d, n] = shape;
    let types = [
        vec![h, d, n],
        vec![t, h, d],
        vec![t, h, d],
        vec![t, h * n + if t == 1 { 7 } else { 0 }],
        vec![t, h],
        vec![t, h],
    ]
    .map(|dims| TensorDescriptor::new(DType::Float32, dims));
    let data: [Vec<f32>; 6] = std::array::from_fn(|i| {
        (0..types[i].byte_size(1).unwrap() / 4)
            .map(|j| {
                let x = ((seed * 47 + 241 * i + j * 113) % 1013) as f32 / 1013.;
                match i {
                    4 => 0.7 + 0.25 * x,
                    5 => 0.1 + 0.35 * x,
                    _ => (x - 0.5) * 0.25,
                }
            })
            .collect()
    });
    let inputs: [_; 6] = std::array::from_fn(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows: 1,
        is_constant: false,
        data: BufferView::from_slice(&data[i]),
    });

    let graph = unroll(shape, case).unwrap();
    let resolved = graph.resolve(&types).unwrap();
    let descriptors = resolved.output_descriptors().to_vec();
    let mut expected: Vec<_> = descriptors
        .iter()
        .map(|ty| vec![f32::NAN; ty.byte_size(1).unwrap() / 4])
        .collect();
    let mut outputs: Vec<_> = expected
        .iter_mut()
        .zip(&descriptors)
        .map(|(v, ty)| TensorBatchOutput {
            descriptor: ty.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(v),
        })
        .collect();
    execute(&resolved, &inputs, &mut outputs).unwrap();

    let before = p.scan_dispatches();
    if case == Case::Scan && d <= 128 && seed == 1 {
        let bytes: usize = types
            .iter()
            .chain(&descriptors)
            .map(|ty| ty.byte_size(1).unwrap())
            .sum();
        p.set_budget(bytes - 1);
        let result = p.submit(
            1,
            unroll(shape, case).unwrap(),
            &inputs,
            &[const { None }; 6],
            &[],
            1,
            bytes - 1,
        );
        assert!(
            matches!(result, Err(e) if e.code() == tensor_engine_core::ErrorCode::ResourceExhausted)
        );
        p.set_budget(bytes);
    } else {
        p.set_budget(1 << 26);
    }
    let out = p
        .submit(1, graph, &inputs, &[const { None }; 6], &[], 1, 1 << 20)
        .unwrap();
    p.finish().unwrap();
    assert_eq!(
        p.scan_dispatches() - before,
        u64::from(case == Case::Scan && d <= 128),
        "{case:?}"
    );
    assert_eq!(out.descriptors, descriptors);
    assert_eq!(out.buffers.len(), expected.len());
    assert_eq!(out.resources.downloaded_bytes, 0);
    for (slot, (buffer, reference)) in out.buffers.iter().zip(expected).enumerate() {
        let mut actual = vec![f32::NAN; reference.len()];
        p.download_output(buffer, &mut MutableBufferView::from_slice(&mut actual))
            .unwrap();
        for (i, (&a, b)) in actual.iter().zip(reference).enumerate() {
            assert!(
                (a - b).abs() < 2e-6,
                "{case:?} output {slot}[{i}] got {a}, expected {b}"
            );
        }
    }
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "requires CUDA or HIP")]
fn replay_rebinds_all_inputs_and_returns_both_outputs() {
    let mut p = ResidentPipeline::new(Device::new().unwrap(), 1 << 26, EvictionPolicy::Lru, 4);
    for shape in [
        [1, 2, 17, 11],
        [3, 2, 17, 11],
        [4, 2, 32, 13],
        [3, 2, 128, 7],
        [3, 2, 128, 16],
    ] {
        check(&mut p, shape, Case::Scan, 1);
        let hits = p.plan_hits();
        check(&mut p, shape, Case::Scan, 2);
        assert!(p.plan_hits() > hits);
    }
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "requires CUDA or HIP")]
fn near_misses_do_not_replay_a_scan_from_the_same_slot() {
    let mut p = ResidentPipeline::new(Device::new().unwrap(), 1 << 26, EvictionPolicy::Lru, 4);
    check(&mut p, [3, 2, 129, 11], Case::Scan, 1);
    for case in [
        Case::Scan,
        Case::WrongGain,
        Case::ReversedQuery,
        Case::ExposeState,
        Case::Scan,
    ] {
        check(&mut p, [3, 2, 17, 11], case, 3);
    }
}
