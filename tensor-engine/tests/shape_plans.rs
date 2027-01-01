//! Alternate row counts, descriptors and budgets with one graph ID.
#![cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
use std::time::Instant;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device as Gpu;
use tensor_engine_ir::Graph;
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device as Gpu;
use tensor_engine_runtime::{EvictionPolicy, ResidentPipeline, execute};

const G: &str = "(graph (per_row x Float32) (output (add x x) (mul x x)))";
const REVERSE: &str = "(graph (per_row x Float32) (output (mul x x) (add x x)))";

fn sweep(capacity: usize, rounds: usize, report: bool) {
    let mut pipe = ResidentPipeline::new(Gpu::new().unwrap(), 0, EvictionPolicy::Lru, capacity);
    pipe.set_plan_timing(true);
    let shapes = [(1, 127), (8, 127), (8, 257), (64, 512)];
    let calls = rounds * shapes.len();
    for i in 0..calls + 2 {
        let (rows, width) = shapes[i % shapes.len()];
        let bytes = rows * width * 4;
        let budget = if (i / shapes.len()).is_multiple_of(2) {
            3 * bytes
        } else {
            8 * bytes
        };
        pipe.set_budget(budget);
        let graph: Graph = if i < calls { G } else { REVERSE }.parse().unwrap();
        let input: Vec<f32> = (0..rows * width)
            .map(|j| ((j + i) % 31) as f32 - 14.)
            .collect();
        let ty = TensorDescriptor::new(DType::Float32, [width]);
        let args = [TensorBatch {
            descriptor: ty.clone(),
            rows,
            is_constant: false,
            data: BufferView::from_slice(&input),
        }];
        let mut expected = [vec![0f32; rows * width], vec![0f32; rows * width]];
        {
            let resolved = graph.resolve(std::slice::from_ref(&ty)).unwrap();
            let mut dst = expected.each_mut().map(|v| TensorBatchOutput {
                descriptor: ty.clone(),
                rows,
                data: MutableBufferView::from_slice(v),
            });
            execute(&resolved, &args, &mut dst).unwrap();
        }
        let before = pipe.plan_stats();
        let start = Instant::now();
        let result = pipe
            .submit(7, graph, &args, &[None], &[], rows, 3 * bytes)
            .unwrap();
        pipe.finish().unwrap();
        let wall = start.elapsed();
        let after = pipe.plan_stats();
        assert_eq!(
            after.hits > before.hits,
            capacity >= shapes.len() && (shapes.len()..calls).contains(&i)
        );
        assert_eq!(after.hits + after.misses, (i + 1) as u64);
        assert!(after.entries <= capacity);
        assert_eq!(result.descriptors, [ty.clone(), ty]);
        assert_eq!(result.buffers.len(), 2);
        assert_eq!(result.resources.uploaded_bytes, bytes);
        assert_eq!(result.resources.downloaded_bytes, 0);
        assert!(result.resources.peak_bytes <= budget);
        for (buffer, reference) in result.buffers.iter().zip(expected) {
            let mut actual = vec![0f32; rows * width];
            pipe.download_output(buffer, &mut MutableBufferView::from_slice(&mut actual))
                .unwrap();
            assert_eq!(actual, reference);
        }
        if report {
            println!(
                "shape,{capacity},{i},{rows},{width},{budget},{},{},{},{},{},{},{}",
                after.hits - before.hits,
                after.misses - before.misses,
                after.evictions - before.evictions,
                after.invalidations - before.invalidations,
                (after.planning_time - before.planning_time).as_nanos(),
                wall.as_nanos(),
                result.resources.peak_bytes
            );
        }
    }
    let stats = pipe.plan_stats();
    assert_eq!(stats.invalidations, capacity.min(shapes.len()) as u64);
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "requires CUDA hardware")]
fn shape_changes_preserve_device_outputs() {
    for capacity in [0, 1, 4] {
        sweep(capacity, 3, false);
    }
}

#[test]
#[ignore = "hardware planning benchmark"]
fn measure_shapes() {
    for capacity in [0, 1, 4, 4, 1, 0] {
        sweep(capacity, 32, true);
    }
}

/// The two model slots intentionally use the same local weight key.
/// A plan hit must bind both the current model and the current route values.
#[test]
#[ignore = "requires Metal or CUDA"]
fn dynamic_indices_rebind_models_and_reject_bad_ids() {
    let mut pipe = ResidentPipeline::new(Gpu::new().unwrap(), 1 << 20, EvictionPolicy::Lru, 4)
        .with_batch_stages()
        .with_fusion();
    let mut run = |model: u64,
                   indices: &[u32]|
     -> Result<Vec<f32>, tensor_engine_core::TensorError> {
        let graph: Graph =
            "(graph (shared w Float32) (per_row ids UInt32) (output (gather w ids 0)))".parse()?;
        let w = [model as f32, 2., 3., 4.];
        let args = [
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [4, 1]),
                rows: 1,
                is_constant: true,
                data: BufferView::from_slice(&w),
            },
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::UInt32, [indices.len()]),
                rows: 1,
                is_constant: false,
                data: BufferView::from_slice(indices),
            },
        ];
        let out = pipe.submit(
            model,
            graph,
            &args,
            &[None, None],
            &[Some([7; 16]), None],
            1,
            4096,
        )?;
        let mut actual = vec![0.; indices.len()];
        pipe.download_output(
            &out.buffers[0],
            &mut MutableBufferView::from_slice(&mut actual),
        )?;
        Ok(actual)
    };
    assert_eq!(run(10, &[0, 2, 0]).unwrap(), [10., 3., 10.]);
    assert_eq!(run(20, &[3, 0, 1]).unwrap(), [4., 20., 2.]);
    assert_eq!(run(10, &[0, 1]).unwrap(), [10., 2.]);
    assert_eq!(run(10, &[3, 3, 0]).unwrap(), [4., 4., 10.]);
    assert_eq!(
        run(10, &[0, 4, 0]).unwrap_err().code(),
        tensor_engine_core::ErrorCode::IndexOutOfRange
    );
    assert_eq!(run(20, &[1, 0, 2]).unwrap(), [2., 20., 3.]);
    assert!(pipe.plan_hits() >= 3);
    assert!(pipe.resolution_hits() >= 3);
}
