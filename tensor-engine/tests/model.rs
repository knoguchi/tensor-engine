//! Calls the model functions of the C ABI from Rust, so that Miri can check
//! them.

#[cfg(all(target_os = "linux", feature = "rocm"))]
extern crate tensor_engine_rocm as cudarc;

use std::ffi::{CStr, c_char, c_void};
use std::mem::MaybeUninit;
use std::ptr::{null, null_mut};

#[cfg(any(
    all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
    all(feature = "metal", target_os = "macos")
))]
use tensor_engine::te_device_constant_bytes;
use tensor_engine::te_gpu_set_device;
use tensor_engine::{
    TE_UNKNOWN_DIM, te_batch, te_batch_output, te_descriptor, te_error, te_forget_constant,
    te_gpu_set_stream, te_graph_shared_inputs, te_last_call_memory, te_memory, te_model,
    te_model_execute, te_model_has_loop, te_model_input_count, te_model_input_dtype, te_model_load,
    te_model_output_count, te_model_output_dtype, te_model_output_shapes, te_model_release,
    te_model_resolve, te_model_result, te_model_run, te_shared, te_tensor, te_tensor_create,
    te_tensor_read, te_tensor_release, te_tensor_type,
};
#[cfg(all(any(feature = "cuda", feature = "rocm"), target_os = "linux"))]
use tensor_engine::{te_model_check_on_device, te_model_execute_on_device};

// GPU selection is process-wide, including calls that switch back to CPU.
#[cfg(any(
    all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
    all(feature = "metal", target_os = "macos")
))]
static GPU_SELECTION: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The shared inputs surround an input, to test the order of binding:
/// `x × w + b`, and the position of the largest element.
const GRAPH: &str = "(graph
  (shared w Float32 (2 3))
  (per_row x Float32)
  (shared b Float32 (3))
  (let* ((y (add (matmul x w) b)))
    (output y (top_k_indices y 1))))";
const W: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
const B: [f32; 3] = [0.0, 0.0, -100.0];

fn descriptor(dtype: u32, shape: &[u64]) -> te_descriptor {
    te_descriptor {
        dtype,
        encoding: 0,
        rank: shape.len() as u32,
        shape: shape.as_ptr(),
    }
}

fn shared_input(shape: &[u64], data: &[f32]) -> te_shared {
    te_shared {
        descriptor: descriptor(1, shape),
        data: data.as_ptr().cast(),
        byte_len: size_of_val(data) as u64,
    }
}

/// Runs `call` with uninitialized error memory and returns the code.
fn with_error(call: impl FnOnce(*mut te_error) -> i32) -> i32 {
    let mut error = MaybeUninit::<te_error>::uninit();
    let code = call(error.as_mut_ptr());
    // SAFETY: the message is always set when `error` is not null.
    let error = unsafe { error.assume_init() };
    // SAFETY: the message is always terminated.
    let message = unsafe { CStr::from_ptr(error.message.as_ptr()) };
    assert_eq!(code == 0, message.is_empty(), "{message:?}");
    code
}

struct Model(*mut te_model);

// SAFETY: the header allows use of a model by several threads.
unsafe impl Sync for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: it was loaded and is released once.
        unsafe { te_model_release(self.0) };
    }
}

fn load(graph: &[u8], shared_inputs: &[te_shared]) -> Result<Model, i32> {
    let mut model = null_mut();
    let code = with_error(|error| {
        let text = graph.as_ptr().cast::<c_char>();
        let (len, count) = (graph.len() as u64, shared_inputs.len() as u64);
        // SAFETY: all pointers are valid, and the shared inputs are constants.
        unsafe { te_model_load(text, len, shared_inputs.as_ptr(), count, &mut model, error) }
    });
    assert_eq!(code == 0, !model.is_null());
    if code == 0 {
        Ok(Model(model))
    } else {
        Err(code)
    }
}

fn valid() -> Model {
    load(
        GRAPH.as_bytes(),
        &[shared_input(&[2, 3], &W), shared_input(&[3], &B)],
    )
    .unwrap()
}

fn resolve(
    model: &Model,
    inputs: &[te_descriptor],
    rows: u64,
) -> Result<[te_model_result; 2], i32> {
    let mut results = [MaybeUninit::<te_model_result>::uninit(); 2];
    let code = with_error(|error| {
        let results = results.as_mut_ptr().cast();
        // SAFETY: all pointers are valid.
        unsafe {
            te_model_resolve(
                model.0,
                inputs.as_ptr(),
                inputs.len() as u64,
                rows,
                results,
                2,
                error,
            )
        }
    });
    if code == 0 {
        // SAFETY: the call succeeded, so the results are written.
        Ok(results.map(|result| unsafe { result.assume_init() }))
    } else {
        Err(code)
    }
}

fn check_execution(model: &Model) {
    let x = [1.0f32, 0.0, 0.0, 1.0];
    let mut sums = [MaybeUninit::<f32>::uninit(); 6];
    let mut largest = [MaybeUninit::<u32>::uninit(); 2];
    let input = te_batch {
        descriptor: descriptor(1, &[2]),
        data: x.as_ptr().cast(),
        byte_len: 16,
        rows: 2,
        is_constant: 0,
        cache_key: std::ptr::null(),
    };
    let outputs = [
        te_batch_output {
            descriptor: descriptor(1, &[3]),
            data: sums.as_mut_ptr().cast(),
            byte_len: 24,
            rows: 2,
        },
        te_batch_output {
            descriptor: descriptor(3, &[1]),
            data: largest.as_mut_ptr().cast(),
            byte_len: 8,
            rows: 2,
        },
    ];
    // SAFETY: all pointers are valid.
    let code =
        with_error(|e| unsafe { te_model_execute(model.0, &input, 1, outputs.as_ptr(), 2, e) });
    assert_eq!(code, 0);
    // SAFETY: the call succeeded, so the outputs are initialized.
    let sums = sums.map(|x| unsafe { x.assume_init() });
    // SAFETY: as above.
    let largest = largest.map(|x| unsafe { x.assume_init() });
    assert_eq!(sums, [1.0, 2.0, -97.0, 4.0, 5.0, -94.0]);
    assert_eq!(largest, [1, 1]);
}

#[test]
fn loads_resolves_executes_and_releases() {
    let model = valid();
    // SAFETY: the model is loaded.
    let counts = unsafe {
        (
            te_model_input_count(model.0),
            te_model_output_count(model.0),
        )
    };
    assert_eq!(counts, (1, 2));

    // SAFETY: the model is loaded, and null is allowed.
    unsafe {
        assert_eq!([0, 1].map(|i| te_model_input_dtype(model.0, i)), [1, 0]);
        assert_eq!(
            [0, 1, 2, u64::MAX].map(|i| te_model_output_dtype(model.0, i)),
            [1, 3, 0, 0]
        );
        assert_eq!(te_model_input_dtype(null(), 0), 0);
        assert_eq!(te_model_output_dtype(null(), 0), 0);
    }

    let result = |dtype, rank, dims: &[u64], byte_len| {
        let mut shape = [0; 8];
        shape[..dims.len()].copy_from_slice(dims);
        te_model_result {
            dtype,
            encoding: 0,
            rank,
            shape,
            byte_len,
        }
    };
    assert_eq!(
        resolve(&model, &[descriptor(1, &[2])], 5),
        Ok([result(1, 1, &[3], 60), result(3, 1, &[1], 20)])
    );
    assert_eq!(
        resolve(&model, &[descriptor(1, &[4, 2])], 0),
        Ok([result(1, 2, &[4, 3], 0), result(3, 2, &[4, 1], 0)])
    );
    check_execution(&model);
}

#[test]
fn one_model_in_many_threads() {
    let model = &valid();
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| check_execution(model));
        }
    });
}

/// With this many rows the first calls also make the copies of the weights.
#[test]
fn first_calls_with_many_rows_in_many_threads() {
    let model = &valid();
    let x: Vec<f32> = (0..40).flat_map(|i| [i as f32, 1.0]).collect();
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let (mut sums, mut largest) = ([0.0f32; 120], [9u32; 40]);
                let input = te_batch {
                    descriptor: descriptor(1, &[2]),
                    data: x.as_ptr().cast(),
                    byte_len: 320,
                    rows: 40,
                    is_constant: 0,
                    cache_key: null(),
                };
                let output = |dtype, shape, data, byte_len| te_batch_output {
                    descriptor: descriptor(dtype, shape),
                    data,
                    byte_len,
                    rows: 40,
                };
                let outputs = [
                    output(1, &[3], sums.as_mut_ptr().cast(), 480),
                    output(3, &[1], largest.as_mut_ptr().cast(), 160),
                ];
                // SAFETY: all pointers are valid.
                let code = with_error(|e| unsafe {
                    te_model_execute(model.0, &input, 1, outputs.as_ptr(), 2, e)
                });
                assert_eq!(code, 0);
                for (i, y) in sums.as_chunks::<3>().0.iter().enumerate() {
                    let i = i as f32;
                    assert_eq!(*y, [i + 4.0, 2.0 * i + 5.0, 3.0 * i - 94.0]);
                }
            });
        }
    });
}

#[test]
fn load_errors_have_the_specified_codes() {
    let (w, b) = (shared_input(&[2, 3], &W), shared_input(&[3], &B));
    let code = |graph: &[u8], shared_inputs: &[te_shared]| load(graph, shared_inputs).err();
    let graph = GRAPH.as_bytes();
    assert_eq!(code(b"", &[w, b]), Some(11));
    assert_eq!(code(b"(graph \xff", &[w, b]), Some(11));
    assert_eq!(code(graph, &[w]), Some(12));
    assert_eq!(code(graph, &[w, b, b]), Some(12));
    assert_eq!(code(graph, &[b, w]), Some(12));
    let mut short = w;
    short.byte_len = 20;
    assert_eq!(code(graph, &[short, b]), Some(8));
    let mut no_data = w;
    no_data.data = null();
    assert_eq!(code(graph, &[no_data, b]), Some(8));

    let text = GRAPH.as_ptr().cast();
    let len = GRAPH.len() as u64;
    let mut model = null_mut();
    // SAFETY: the other pointers are valid, and null is allowed.
    unsafe {
        assert_eq!(
            te_model_load(null(), len, null(), 0, &mut model, null_mut()),
            8
        );
        assert_eq!(
            te_model_load(text, len, null(), 2, &mut model, null_mut()),
            8
        );
        assert_eq!(
            te_model_load(text, len, null(), 0, null_mut(), null_mut()),
            8
        );
        assert_eq!(te_model_input_count(null()), 0);
        assert_eq!(te_model_output_count(null()), 0);
        te_model_release(null_mut());
    }
    assert!(model.is_null());
}

#[test]
fn use_errors_have_the_specified_codes() {
    let model = valid();
    let x = descriptor(1, &[2]);
    assert_eq!(resolve(&model, &[], 1), Err(12));
    assert_eq!(resolve(&model, &[x, x], 1), Err(12));
    assert_eq!(resolve(&model, &[descriptor(2, &[2])], 1), Err(12));
    assert_eq!(resolve(&model, &[descriptor(1, &[4])], 1), Err(4));
    assert_eq!(resolve(&model, &[descriptor(1, &[1; 9])], 1), Err(3));
    assert_eq!(resolve(&model, &[x], u64::MAX), Err(7));

    let data = [0.0f32; 2];
    let input = te_batch {
        descriptor: x,
        data: data.as_ptr().cast(),
        byte_len: 8,
        rows: 1,
        is_constant: 0,
        cache_key: std::ptr::null(),
    };
    let e = null_mut();
    // SAFETY: pointers are valid or null, and nothing is written on failure.
    unsafe {
        assert_eq!(te_model_resolve(model.0, &x, 1, 1, null_mut(), 1, e), 5);
        assert_eq!(te_model_resolve(model.0, &x, 1, 1, null_mut(), 2, e), 8);
        assert_eq!(te_model_resolve(null(), &x, 1, 1, null_mut(), 2, e), 8);
        assert_eq!(te_model_execute(null(), &input, 1, null(), 0, e), 8);
        assert_eq!(te_model_execute(model.0, null(), 1, null(), 0, e), 8);
        assert_eq!(te_model_execute(model.0, &input, 1, null(), 2, e), 8);
        assert_eq!(te_model_execute(model.0, &input, 1, null(), 0, e), 5);
    }
}

/// Executes the valid model on one row and returns its two outputs.
#[cfg(any(
    all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
    all(feature = "metal", target_os = "macos")
))]
fn execute_values(model: &Model) -> ([f32; 3], [u32; 1]) {
    let x = [1.0f32, 0.0];
    let mut sums = [f32::NAN; 3];
    let mut largest = [u32::MAX; 1];
    let input = te_batch {
        descriptor: descriptor(1, &[2]),
        data: x.as_ptr().cast(),
        byte_len: 8,
        rows: 1,
        is_constant: 0,
        cache_key: std::ptr::null(),
    };
    let outputs = [
        te_batch_output {
            descriptor: descriptor(1, &[3]),
            data: sums.as_mut_ptr().cast(),
            byte_len: size_of_val(&sums) as u64,
            rows: 1,
        },
        te_batch_output {
            descriptor: descriptor(3, &[1]),
            data: largest.as_mut_ptr().cast(),
            byte_len: size_of_val(&largest) as u64,
            rows: 1,
        },
    ];
    // SAFETY: all pointers are valid.
    let code =
        with_error(|e| unsafe { te_model_execute(model.0, &input, 1, outputs.as_ptr(), 2, e) });
    assert_eq!(code, 0);
    (sums, largest)
}

/// A stream of the device needs a device index and a stream; neither may be missing.
#[test]
fn gpu_stream_rejects_a_missing_stream_or_index() {
    // A valid address that is never read: the index is checked first.
    let mut placeholder = 0u8;
    let stream = (&mut placeholder as *mut u8).cast::<c_void>();
    // SAFETY: the error is null, which is allowed, and no stream is read.
    let missing_stream = unsafe { te_gpu_set_stream(0, null_mut(), null_mut()) };
    assert_ne!(missing_stream, 0);
    // SAFETY: the error is null, which is allowed, and the negative index is rejected before `stream` is read.
    let negative_index = unsafe { te_gpu_set_stream(-1, stream, null_mut()) };
    assert_ne!(negative_index, 0);
}

/// The CUDA device gives the CPU's results, also when the shared inputs are reused.
#[cfg(any(
    all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
    all(feature = "metal", target_os = "macos")
))]
#[test]
#[ignore = "requires a GPU and process-wide device selection"]
fn gpu_gives_the_cpu_results() {
    let _selection = GPU_SELECTION.lock().unwrap();
    let model = valid();
    // SAFETY: the error is null, which is allowed.
    assert_eq!(unsafe { te_gpu_set_device(-1, null_mut()) }, 0);
    let (cpu_sums, cpu_largest) = execute_values(&model);

    // SAFETY: the error is null, which is allowed.
    assert_eq!(unsafe { te_gpu_set_device(0, null_mut()) }, 0);
    for _ in 0..3 {
        let (sums, largest) = execute_values(&model);
        for (gpu, cpu) in sums.iter().zip(&cpu_sums) {
            assert!(
                (gpu - cpu).abs() <= 1e-4 * (1.0 + cpu.abs()),
                "gpu {gpu} cpu {cpu}"
            );
        }
        assert_eq!(largest, cpu_largest);
    }
    // SAFETY: the error is null, which is allowed.
    assert_eq!(unsafe { te_gpu_set_device(-1, null_mut()) }, 0);
}

#[test]
fn forget_constant_rejects_a_null_identity() {
    let identity = [0u8; 16];
    // SAFETY: the error is null, which is allowed. The identity is 16 readable bytes.
    assert_ne!(unsafe { te_forget_constant(null(), null_mut()) }, 0);
    // SAFETY: as above. Without a device, forgetting an identity has nothing to drop.
    let forgotten = unsafe { te_forget_constant(identity.as_ptr(), null_mut()) };
    assert_eq!(forgotten, 0);
}

/// Without a GPU the request fails, and the models still run on the CPU.
#[cfg(not(any(
    all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
    all(feature = "metal", target_os = "macos")
)))]
#[test]
fn gpu_request_falls_back_to_the_cpu() {
    let model = valid();
    // SAFETY: the error pointer comes from `with_error`, which is valid.
    let code = with_error(|e| unsafe { te_gpu_set_device(0, e) });
    assert_ne!(code, 0);
    check_execution(&model);
}

/// Counts how often it ran, and doubles its state.
const STEP: &str = "(graph
  (shared w Float32 (2 2))
  (per_row state Float32)
  (per_row old Float32)
  (let* ((new (matmul state w)))
    (output new (concat old new 0) (slice old 0 0 0))))";

struct Tensor(*mut te_tensor);

impl Drop for Tensor {
    fn drop(&mut self) {
        // SAFETY: it was made by the engine and is released once.
        unsafe { te_tensor_release(self.0) };
    }
}

fn tensor(shape: &[u64], data: &[f32]) -> Tensor {
    let value = te_batch {
        descriptor: descriptor(1, shape),
        data: data.as_ptr().cast(),
        byte_len: size_of_val(data) as u64,
        rows: 1,
        is_constant: 0,
        cache_key: null(),
    };
    let mut tensor = null_mut();
    // SAFETY: all pointers are valid.
    let code = with_error(|error| unsafe { te_tensor_create(&value, &mut tensor, error) });
    assert_eq!(code, 0);
    Tensor(tensor)
}

fn read(tensor: &Tensor) -> (Vec<u64>, Vec<f32>) {
    // SAFETY: the tensor is valid.
    let ty = unsafe { te_tensor_type(tensor.0) };
    assert_eq!(ty.dtype, 1);
    let mut data = vec![f32::NAN; ty.byte_len as usize / 4];
    let to = data.as_mut_ptr().cast();
    // SAFETY: the memory has the size of the tensor.
    let code = with_error(|error| unsafe { te_tensor_read(tensor.0, to, ty.byte_len, error) });
    assert_eq!(code, 0);
    (ty.shape[..ty.rank as usize].to_vec(), data)
}

fn run<const N: usize>(model: &Model, inputs: &[&Tensor]) -> Result<[Tensor; N], i32> {
    let inputs: Vec<_> = inputs.iter().map(|x| x.0.cast_const()).collect();
    let mut outputs = [null_mut(); N];
    let code = with_error(|error| {
        let (count, to) = (inputs.len() as u64, outputs.as_mut_ptr());
        // SAFETY: all pointers are valid.
        unsafe {
            te_model_run(
                model.0,
                inputs.as_ptr(),
                count,
                to,
                N as u64,
                None,
                null_mut(),
                error,
            )
        }
    });
    if code == 0 {
        Ok(outputs.map(Tensor))
    } else {
        assert!(outputs.iter().all(|output| output.is_null()));
        Err(code)
    }
}

/// Runs a few steps. `between` is called after each.
fn check_loop(mut between: impl FnMut(usize)) {
    let twice = [2.0, 0.0, 0.0, 2.0];
    let model = load(STEP.as_bytes(), &[shared_input(&[2, 2], &twice)]).unwrap();
    let mut state = tensor(&[1, 2], &[1.0, -3.0]);
    let mut history = tensor(&[0, 2], &[]);
    let mut expected = Vec::new();
    for step in 1..=5 {
        let [new, longer, empty] = run(&model, &[&state, &history]).unwrap();
        between(step);
        let scale = (1 << step) as f32;
        assert_eq!(read(&new), (vec![1, 2], vec![scale, -3.0 * scale]));
        expected.extend([scale, -3.0 * scale]);
        assert_eq!(read(&longer), (vec![step as u64, 2], expected.clone()));
        assert_eq!(read(&empty), (vec![0, 2], vec![]));
        // The inputs of a step can go before its results are used.
        (state, history) = (new, longer);
    }
    drop(model);
    assert_eq!(read(&history).1, expected);
}

#[test]
fn tensors_go_from_step_to_step() {
    check_loop(|_| ());
}

#[test]
fn tensor_errors_have_the_specified_codes() {
    let model = valid();
    let x = tensor(&[2], &[1.0, 0.0]);
    assert_eq!(run::<1>(&model, &[&x]).err(), Some(5), "output count");
    assert_eq!(run::<2>(&model, &[&x, &x]).err(), Some(12), "input count");
    let wrong = tensor(&[3], &[0.0; 3]);
    assert_eq!(run::<2>(&model, &[&wrong]).err(), Some(4), "shape");
    let missing = Tensor(null_mut());
    assert_eq!(run::<2>(&model, &[&missing]).err(), Some(8), "null input");
    let mut data = [0.0f32; 3];
    let to = data.as_mut_ptr().cast();
    // SAFETY: the memory has the size that is passed.
    let code = with_error(|error| unsafe { te_tensor_read(x.0, to, 12, error) });
    assert_eq!(code, 8, "size");
    // SAFETY: null is allowed.
    assert_eq!(unsafe { te_tensor_type(null()) }.dtype, 0);
}

/// Doubles a state until it is above a limit. It has everything that a loop can
/// have: a state that does not change, one that grows, and a changing slice.
const LOOP: &str = "(graph
  (shared w Float32 (2 2))
  (per_row x Float32)
  (per_row none Float32)
  (per_row table Float32)
  (per_row stop UInt32)
  (per_row limit UInt32)
  (loop limit ((state x) (same x) (history none))
    (let* ((new (matmul state w))
           (all (concat history new 0))
           (row (slice table 0 (size history 0) (size x 0)))
           (last (slice all 0 (sub (add (size history 0) (size x 0)) 1) 1))
           (position (reshape (top_k_indices (reshape row _) 1) _)))
      (next new same all)
      (until (contains stop position))
      (collect last (add same row) position))))";

fn indices(data: &[u32]) -> Tensor {
    let shape = [data.len() as u64];
    let value = te_batch {
        descriptor: descriptor(3, &shape),
        data: data.as_ptr().cast(),
        byte_len: size_of_val(data) as u64,
        rows: 1,
        is_constant: 0,
        cache_key: null(),
    };
    let mut tensor = null_mut();
    // SAFETY: all pointers are valid.
    let code = with_error(|error| unsafe { te_tensor_create(&value, &mut tensor, error) });
    assert_eq!(code, 0);
    Tensor(tensor)
}

fn check_graph_loop() {
    let twice = [2.0, 0.0, 0.0, 2.0];
    let model = load(LOOP.as_bytes(), &[shared_input(&[2, 2], &twice)]).unwrap();
    // SAFETY: the model is valid.
    unsafe {
        assert_eq!(te_model_has_loop(model.0), 1);
        assert_eq!(te_model_input_count(model.0), 5);
        assert_eq!(te_model_output_count(model.0), 3);
        assert_eq!(te_model_input_dtype(model.0, 5), 0);
        assert_eq!(te_model_output_dtype(model.0, 2), 3);
    }
    let x = tensor(&[1, 2], &[1.0, -3.0]);
    let none = tensor(&[0, 2], &[]);
    // The largest element is the second one in the row 3.
    let table: Vec<f32> = (0..6)
        .flat_map(|i| if i == 3 { [0.0, 1.0] } else { [1.0, 0.0] })
        .collect();
    let table = tensor(&[6, 2], &table);
    let run_with = |stop: &[u32], limit: u32| {
        let (stop, limit) = (indices(stop), indices(&[limit]));
        run::<3>(&model, &[&x, &none, &table, &stop, &limit])
    };
    let last = |steps: i32| -> Vec<f32> {
        let scales = (1..=steps).map(|step| 2f32.powi(step));
        scales.flat_map(|scale| [scale, -3.0 * scale]).collect()
    };
    for (stop, limit, steps) in [
        (&[7, 1][..], 6, 3),
        (&[7], 6, 6),
        (&[], 2, 2),
        (&[0], 6, 0),
        (&[], 0, 0),
    ] {
        let [values, sums, positions] = run_with(stop, limit).unwrap();
        let count = steps as u64;
        assert_eq!(read(&values), (vec![count, 2], last(steps)));
        let (shape, sums) = read(&sums);
        assert_eq!(shape, [count, 2]);
        assert!(sums.chunks(2).take(3).all(|row| row == [2.0, -3.0]));
        assert!(sums.chunks(2).skip(3).take(1).all(|row| row == [1.0, -2.0]));
        // SAFETY: the tensor is valid.
        let ty = unsafe { te_tensor_type(positions.0) };
        assert_eq!((ty.dtype, ty.rank, ty.shape[0]), (3, 1, count));
    }
    // The stop at step four wins both on and between sampling boundaries.
    for (stride, stop, expected) in [
        (2, &[1u32][..], vec![4.0, -12.0]),
        (3, &[1][..], vec![8.0, -24.0]),
        (5, &[1][..], vec![]),
    ] {
        let source = LOOP.replace("(collect ", &format!("(collect (every {stride} last) "));
        let sampled = load(source.as_bytes(), &[shared_input(&[2, 2], &twice)]).unwrap();
        let [values, _, _] = run(
            &sampled,
            &[&x, &none, &table, &indices(stop), &indices(&[6])],
        )
        .unwrap();
        assert_eq!(read(&values).1, expected);
    }
    // The table has no row for the step 7.
    assert_eq!(run_with(&[], 7).err(), Some(4));
}

/// The states start with nothing and with zeros, which are not inputs.
fn check_loop_from_zeros() {
    let text = "(graph (per_row x Float32) (per_row limit UInt32)
      (loop limit ((history (zeros Float32 (0 2))) (same x) (sum (zeros Float32 (1 2))))
        (let* ((all (concat history same 0)) (new (add sum same)))
          (next all same new)
          (collect new (reshape (reduce_sum all 0) 1 2)))))";
    let model = load(text.as_bytes(), &[]).unwrap();
    // SAFETY: the model is valid.
    assert_eq!(unsafe { te_model_input_count(model.0) }, 2);
    let x = tensor(&[1, 2], &[1.0, -3.0]);
    for limit in [3, 1, 0] {
        let [sums, totals] = run(&model, &[&x, &indices(&[limit])]).unwrap();
        let steps = (1..=limit).map(|step| step as f32);
        let expected: Vec<f32> = steps.flat_map(|step| [step, -3.0 * step]).collect();
        let expected = (vec![limit.into(), 2], expected);
        assert_eq!(read(&sums), expected);
        assert_eq!(read(&totals), expected);
    }
    assert_eq!(
        output_shapes(&model, &[(1, &[1, 2]), (3, &[1])]),
        Ok(vec![vec![TE_UNKNOWN_DIM, 2]; 2])
    );
    let wide = tensor(&[1, 3], &[0.0; 3]);
    assert_eq!(
        run::<2>(&model, &[&wide, &indices(&[1])]).err(),
        Some(4),
        "shape"
    );
}

#[test]
fn a_loop_runs_until_its_condition_or_limit() {
    check_graph_loop();
    check_loop_from_zeros();
}

#[test]
fn a_loop_can_be_cancelled() {
    unsafe extern "C" fn third(context: *mut std::ffi::c_void) -> i32 {
        // SAFETY: the context is the counter below.
        let calls = unsafe { &mut *context.cast::<i32>() };
        *calls += 1;
        (*calls == 3).into()
    }
    let text = "(graph (per_row x Float32) (loop 100 ((y x)) (next (exp y)) (collect (exp y))))";
    let model = load(text.as_bytes(), &[]).unwrap();
    let x = tensor(&[1], &[0.0]);
    let (inputs, mut output, mut calls) = ([x.0.cast_const()], null_mut(), 0);
    let context = (&raw mut calls).cast();
    let code = with_error(|error| {
        // SAFETY: all pointers are valid.
        unsafe {
            te_model_run(
                model.0,
                inputs.as_ptr(),
                1,
                &mut output,
                1,
                Some(third),
                context,
                error,
            )
        }
    });
    assert_eq!((code, calls), (14, 3));
    assert!(output.is_null());

    // Only te_model_run accepts it.
    let ty = descriptor(1, &[1]);
    let mut result = std::mem::MaybeUninit::uninit();
    let code = with_error(|error| {
        // SAFETY: all pointers are valid.
        unsafe { te_model_resolve(model.0, &ty, 1, 1, result.as_mut_ptr(), 1, error) }
    });
    assert_eq!(code, 11);
}

/// Tensors stay valid when the device is replaced, or when there is none.
#[cfg(any(
    all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
    all(feature = "metal", target_os = "macos")
))]
#[test]
#[ignore = "requires a GPU and process-wide device selection"]
fn tensors_go_from_step_to_step_on_any_device() {
    let _selection = GPU_SELECTION.lock().unwrap();
    // SAFETY: the error is null, which is allowed.
    let select = |index| assert_eq!(unsafe { te_gpu_set_device(index, null_mut()) }, 0);
    select(0);
    check_loop(|_| ());
    check_graph_loop();
    check_loop_from_zeros();
    select(0);
    check_loop(|step| match step {
        2 => select(-1),
        3 => select(0),
        4 => select(0),
        _ => (),
    });
    select(-1);
}

const CHAIN: &str = "(graph
  (shared w Float32 (64 64))
  (per_row x Float32)
  (output (matmul (matmul (matmul x w) w) w)))";

/// Multiplies `rows` vectors three times, and returns the memory of the call.
fn run_chain(model: &Model, rows: u64) -> te_memory {
    let x = vec![1.0f32; 64 * rows as usize];
    let mut y = vec![0.0f32; x.len()];
    let shape = [64];
    let byte_len = size_of_val(&x[..]) as u64;
    let input = te_batch {
        descriptor: descriptor(1, &shape),
        data: x.as_ptr().cast(),
        byte_len,
        rows,
        is_constant: 0,
        cache_key: null(),
    };
    let output = te_batch_output {
        descriptor: descriptor(1, &shape),
        data: y.as_mut_ptr().cast(),
        byte_len,
        rows,
    };
    // SAFETY: all pointers are valid.
    let code = with_error(|e| unsafe { te_model_execute(model.0, &input, 1, &output, 1, e) });
    assert_eq!(code, 0);
    te_last_call_memory()
}

#[test]
fn memory_is_that_of_the_intermediate_results() {
    let w = vec![0.5; 64 * 64];
    let model = load(CHAIN.as_bytes(), &[shared_input(&[64, 64], &w)]).unwrap();
    // Two results exist at once. The third is the output.
    for rows in [2, 1, 4] {
        let expected = te_memory {
            host_bytes: 2 * rows * 256,
            device_bytes: 0,
        };
        assert_eq!(run_chain(&model, rows), expected);
    }
    // Loading computes nothing, so the last call is still the same.
    let _other = load(CHAIN.as_bytes(), &[shared_input(&[64, 64], &w)]).unwrap();
    assert_eq!(te_last_call_memory().host_bytes, 2048);
}

#[test]
fn memory_of_a_loop_includes_its_states() {
    let graph = "(graph (per_row x Float32) (loop 4 ((y x))
        (let* ((z (concat y x 0))) (next z) (collect z))))";
    let model = load(graph.as_bytes(), &[]).unwrap();
    let x = tensor(&[1, 256], &[1.0; 256]);
    let _results: [Tensor; 1] = run(&model, &[&x]).unwrap();
    // The last step makes a state of 5 KiB from one of 4 KiB, after 9 KiB of
    // results.
    assert!(te_last_call_memory().host_bytes >= 18 << 10);
}

#[cfg(any(
    all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
    all(feature = "metal", target_os = "macos")
))]
#[test]
#[ignore = "requires a GPU and process-wide device selection"]
fn device_memory_is_reported() {
    let _selection = GPU_SELECTION.lock().unwrap();
    // SAFETY: the error is null, which is allowed.
    let select = |index| assert_eq!(unsafe { te_gpu_set_device(index, null_mut()) }, 0);
    select(0);
    let w = vec![0.5; 64 * 64];
    let shared_inputs = [shared_input(&[64, 64], &w)];
    let model = load(CHAIN.as_bytes(), &shared_inputs).unwrap();
    assert_eq!(te_device_constant_bytes(), 0);
    let memory = run_chain(&model, 100);
    // At least the operand and the result of a product.
    assert!(memory.device_bytes >= 2 * 25600, "{memory:?}");
    assert!(memory.device_bytes < 6 * 25600, "{memory:?}");
    assert_eq!(te_device_constant_bytes(), 16384);
    // The matrix is there already.
    assert_eq!(run_chain(&model, 100), memory);
    assert_eq!(te_device_constant_bytes(), 16384);

    let other = load(CHAIN.as_bytes(), &shared_inputs).unwrap();
    run_chain(&other, 1);
    assert_eq!(te_device_constant_bytes(), 2 * 16384);
    drop(model);
    assert_eq!(te_device_constant_bytes(), 16384);
    select(-1);
    assert_eq!(te_device_constant_bytes(), 0);
    assert_eq!(run_chain(&other, 1).device_bytes, 0);
}

fn output_shapes(model: &Model, inputs: &[(u32, &[u64])]) -> Result<Vec<Vec<u64>>, i32> {
    let inputs: Vec<_> = (inputs.iter())
        .map(|(dtype, shape)| descriptor(*dtype, shape))
        .collect();
    // SAFETY: the model is valid.
    let count = unsafe { te_model_output_count(model.0) };
    let mut results = Vec::with_capacity(count as usize);
    let code = with_error(|error| {
        // SAFETY: all pointers are valid, and there is space for the results.
        unsafe {
            te_model_output_shapes(
                model.0,
                inputs.as_ptr(),
                inputs.len() as u64,
                results.as_mut_ptr(),
                count,
                error,
            )
        }
    });
    if code != 0 {
        return Err(code);
    }
    // SAFETY: written on success.
    unsafe { results.set_len(count as usize) };
    let shape = |result: &te_model_result| result.shape[..result.rank as usize].to_vec();
    Ok(results.iter().map(shape).collect())
}

#[test]
fn output_shapes_with_unknown_dimensions() {
    const ANY: u64 = TE_UNKNOWN_DIM;
    let model = valid();
    let shapes = |shape: &[u64]| output_shapes(&model, &[(1, shape)]);
    assert_eq!(shapes(&[2]), Ok(vec![vec![3], vec![1]]));
    assert_eq!(shapes(&[ANY]), Ok(vec![vec![3], vec![1]]));
    assert_eq!(shapes(&[ANY, 2]), Ok(vec![vec![ANY, 3], vec![ANY, 1]]));
    assert_eq!(shapes(&[ANY, 5]), Err(4), "the matrix has two rows");
    assert_eq!(output_shapes(&model, &[(2, &[2])]), Err(12), "element type");
    assert_eq!(output_shapes(&model, &[]), Err(12), "input count");

    let twice = [2.0, 0.0, 0.0, 2.0];
    let model = load(LOOP.as_bytes(), &[shared_input(&[2, 2], &twice)]).unwrap();
    // The history grows, so only its columns are known.
    let inputs: [(u32, &[u64]); 5] = [
        (1, &[1, 2]),
        (1, &[0, 2]),
        (1, &[6, 2]),
        (3, &[ANY]),
        (3, &[1]),
    ];
    assert_eq!(
        output_shapes(&model, &inputs),
        Ok(vec![vec![ANY, 2], vec![ANY, 2], vec![ANY]])
    );
    let inputs: [(u32, &[u64]); 5] = [
        (1, &[1, 2]),
        (1, &[0, 2]),
        (1, &[6, 2]),
        (3, &[ANY]),
        (3, &[2]),
    ];
    assert_eq!(output_shapes(&model, &inputs), Err(4), "limit");

    let text =
        "(graph (per_row x Float32) (loop 3 ((y x)) (next (reshape y _)) (collect (exp y))))";
    let model = load(text.as_bytes(), &[]).unwrap();
    assert_eq!(output_shapes(&model, &[(1, &[4])]), Ok(vec![vec![ANY]]));
    assert_eq!(
        output_shapes(&model, &[(1, &[2, 2])]),
        Err(3),
        "the rank changes"
    );
}

#[test]
fn shapes_of_shared_inputs_come_from_the_graph() {
    let read = |text: &str| {
        let (mut count, mut results) = (0, Vec::<te_model_result>::with_capacity(2));
        let (graph, len) = (text.as_ptr().cast::<c_char>(), text.len() as u64);
        let code = with_error(|error| {
            // SAFETY: all pointers are valid or null.
            unsafe { te_graph_shared_inputs(graph, len, null_mut(), 0, &mut count, error) }
        });
        if code != 0 {
            return Err(code);
        }
        assert!(count <= 2);
        let code = with_error(|error| {
            // SAFETY: there is space for `count` results.
            unsafe {
                te_graph_shared_inputs(graph, len, results.as_mut_ptr(), count, &mut count, error)
            }
        });
        assert_eq!(code, 0);
        // SAFETY: written on success.
        unsafe { results.set_len(count as usize) };
        Ok((results.iter())
            .map(|ty| (ty.dtype, ty.shape[..ty.rank as usize].to_vec(), ty.byte_len))
            .collect::<Vec<_>>())
    };
    assert_eq!(read(GRAPH), Ok(vec![(1, vec![2, 3], 24), (1, vec![3], 12)]));
    assert_eq!(
        read("(graph (per_row x Float32) (output (exp x)))"),
        Ok(vec![])
    );
    assert_eq!(read("(graph (shared w Float32) (output (exp w)))"), Err(11));
    assert_eq!(read("(graph"), Err(11));
}

/// Runs `graph` for `rows` rows with the values of the inputs in device memory,
/// and compares with the CPU.
#[cfg(all(any(feature = "cuda", feature = "rocm"), target_os = "linux"))]
fn compare_in_device_memory(
    graph: &str,
    shared: &[te_shared],
    inputs: &[&[u64]],
    output: &[u64],
    rows: usize,
) {
    use cudarc::driver::{CudaContext, DevicePtr, DevicePtrMut};

    let model = load(graph.as_bytes(), shared).unwrap();
    let types: Vec<_> = inputs.iter().map(|shape| descriptor(1, shape)).collect();
    let size = |shape: &[u64]| rows * shape.iter().product::<u64>() as usize;
    let values: Vec<Vec<f32>> = (inputs.iter())
        .map(|shape| {
            (0..size(shape))
                .map(|i| ((i * 37 % 101) as f32 - 50.) / 50.)
                .collect()
        })
        .collect();
    let batches = |data: &[*const c_void]| -> Vec<te_batch> {
        (inputs.iter().zip(&values).zip(data))
            .map(|((shape, values), &data)| te_batch {
                descriptor: descriptor(1, shape),
                data,
                byte_len: size_of_val(&values[..]) as u64,
                rows: rows as u64,
                is_constant: 0,
                cache_key: null(),
            })
            .collect()
    };
    let result = |data: *mut c_void| te_batch_output {
        descriptor: descriptor(1, output),
        data,
        byte_len: (size(output) * 4) as u64,
        rows: rows as u64,
    };

    // SAFETY: the error is null, which is allowed.
    assert_eq!(unsafe { te_gpu_set_device(-1, null_mut()) }, 0);
    let mut cpu = vec![0f32; size(output)];
    let on_host = batches(&values.iter().map(|x| x.as_ptr().cast()).collect::<Vec<_>>());
    let count = inputs.len() as u64;
    let cpu_result = result(cpu.as_mut_ptr().cast());
    // SAFETY: all pointers are valid.
    let code = with_error(|e| unsafe {
        te_model_execute(model.0, on_host.as_ptr(), count, &cpu_result, 1, e)
    });
    assert_eq!(code, 0);
    // SAFETY: all pointers are valid. No device is selected.
    let code =
        with_error(|e| unsafe { te_model_check_on_device(model.0, types.as_ptr(), count, e) });
    assert_ne!(code, 0);

    // SAFETY: the error is null, which is allowed.
    assert_eq!(unsafe { te_gpu_set_device(0, null_mut()) }, 0);
    // SAFETY: all pointers are valid.
    let code =
        with_error(|e| unsafe { te_model_check_on_device(model.0, types.as_ptr(), count, e) });
    assert_eq!(code, 0, "{graph}");
    // Not the stream of the device.
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let buffers: Vec<_> = values
        .iter()
        .map(|x| stream.clone_htod(&x[..]).unwrap())
        .collect();
    for _ in 0..2 {
        let mut gpu = stream.alloc_zeros::<f32>(cpu.len()).unwrap();
        {
            let pointers: Vec<_> = buffers.iter().map(|x| x.device_ptr(&stream)).collect();
            let on_device = batches(
                &pointers
                    .iter()
                    .map(|x| x.0 as *const c_void)
                    .collect::<Vec<_>>(),
            );
            let (address, _guard) = gpu.device_ptr_mut(&stream);
            let gpu_result = result(address as *mut c_void);
            let cu_stream = stream.cu_stream().cast();
            // SAFETY: the buffers outlive the work of the stream, which `clone_dtoh` waits for.
            let code = with_error(|e| unsafe {
                te_model_execute_on_device(
                    model.0,
                    on_device.as_ptr(),
                    count,
                    &gpu_result,
                    1,
                    cu_stream,
                    e,
                )
            });
            assert_eq!(code, 0, "{graph}");
        }
        for (i, (gpu, cpu)) in stream
            .clone_dtoh(&gpu)
            .unwrap()
            .iter()
            .zip(&cpu)
            .enumerate()
        {
            assert!(
                (gpu - cpu).abs() <= 1e-4 * (1. + cpu.abs()),
                "{graph} {i}: {gpu} {cpu}"
            );
        }
    }
    // SAFETY: the error is null, which is allowed.
    assert_eq!(unsafe { te_gpu_set_device(-1, null_mut()) }, 0);
}

#[cfg(all(any(feature = "cuda", feature = "rocm"), target_os = "linux"))]
#[test]
#[ignore = "needs a CUDA GPU; run with cargo test --features cuda -- --ignored"]
fn graphs_in_device_memory_give_the_cpu_results() {
    let _selection = GPU_SELECTION.lock().unwrap();
    let w: Vec<f32> = (0..64).map(|i| (i % 7) as f32 / 7. - 0.4).collect();
    let b = [0.1f32, -0.2, 0.3, 0.4, 0., 0., 1., -1.];
    let shared = [shared_input(&[8, 8], &w), shared_input(&[8], &b)];
    let layer = "(graph (shared w Float32 (8 8)) (shared b Float32 (8)) (per_row x Float32) (let* (
        (h (reciprocal (add 1 (exp (mul (add (matmul x w) b) -1)))))
        (y (softmax (add (matmul h w) b)))) (output y)))";
    // 1.2 million rows do not fit in one call of a product.
    for rows in [1, 2, 1000, 1_200_000] {
        compare_in_device_memory(layer, &shared, &[&[8]], &[8], rows);
    }
    let numbers = "(graph (shared w Float32 (8 8)) (shared b Float32 (8)) (per_row x Float32) (per_row n Float32)
        (let* ((y (reshape (matmul (reshape (mul x n) 1 8) (reshape b 8 1)) 1)) (z (matmul x w))) (output y)))";
    compare_in_device_memory(numbers, &shared, &[&[8], &[]], &[1], 777);
    let matrices = "(graph (per_row a Float32) (per_row m Float32)
        (let* ((y (softmax (matmul (transpose m 1 0) a)))) (output y)))";
    compare_in_device_memory(matrices, &[], &[&[3, 4], &[3, 5]], &[5, 4], 777);
    let vector =
        "(graph (per_row a Float32) (per_row m Float32) (let* ((y (matmul a m))) (output y)))";
    compare_in_device_memory(vector, &[], &[&[3], &[3, 5]], &[5], 777);
}

#[cfg(all(any(feature = "cuda", feature = "rocm"), target_os = "linux"))]
#[test]
#[ignore = "needs a CUDA GPU"]
fn device_graph_rejects_mismatched_rows() {
    let _selection = GPU_SELECTION.lock().unwrap();
    use cudarc::driver::{CudaContext, DevicePtr, DevicePtrMut};
    use tensor_engine_core::ErrorCode;

    let model = load(
        b"(graph (per_row x Float32) (per_row y Float32)
            (let* ((a (add x y)) (b (mul x y))) (output a b)))",
        &[],
    )
    .unwrap();
    // SAFETY: a null error pointer is allowed.
    assert_eq!(unsafe { te_gpu_set_device(0, null_mut()) }, 0);
    let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
    let data = stream.alloc_zeros::<f32>(2).unwrap();
    let mut out = stream.alloc_zeros::<f32>(4).unwrap();
    let (x, _read) = data.device_ptr(&stream);
    let (a, _write) = out.device_ptr_mut(&stream);
    let constant = 1.0f32;
    let input = |rows| te_batch {
        descriptor: descriptor(1, &[1]),
        data: x as *const c_void,
        byte_len: 4 * rows,
        rows,
        is_constant: 0,
        cache_key: null(),
    };
    let output = |address: u64, rows| te_batch_output {
        descriptor: descriptor(1, &[1]),
        data: address as *mut c_void,
        byte_len: 4 * rows,
        rows,
    };
    for (first, second, rows, other) in [
        (input(1), input(2), 2, 2),
        (input(2), input(1), 2, 2),
        (input(2), input(2), 1, 1),
        (input(2), input(2), 2, 1),
        (input(1), input(1), 0, 0),
        (input(0), input(0), 1, 1),
        (
            input(2),
            te_batch {
                is_constant: 1,
                data: (&constant as *const f32).cast(),
                ..input(1)
            },
            2,
            2,
        ),
    ] {
        let inputs = [first, second];
        let outputs = [output(a, rows), output(a + 8, other)];
        // SAFETY: all buffers cover their declared rows and the outputs are disjoint.
        let code = with_error(|e| unsafe {
            te_model_execute_on_device(
                model.0,
                inputs.as_ptr(),
                2,
                outputs.as_ptr(),
                2,
                stream.cu_stream().cast(),
                e,
            )
        });
        assert_eq!(code, ErrorCode::RowCountMismatch as i32);
    }
    // SAFETY: a null error pointer is allowed.
    assert_eq!(unsafe { te_gpu_set_device(-1, null_mut()) }, 0);
}

#[cfg(all(any(feature = "cuda", feature = "rocm"), target_os = "linux"))]
#[path = "model/device_io.rs"]
mod device_io;

#[test]
fn collect_samples_steps_without_skipping_state_updates() {
    let x = tensor(&[1, 1], &[0.0]);
    for (option, limit, expected) in [
        ("(every 8)", 32, vec![8., 16., 24., 32.]),
        ("(every 8)", 19, vec![8., 16.]),
        ("(every 8)", 7, vec![]),
        ("(every 8 last)", 0, vec![]),
        ("(every 8 last)", 19, vec![8., 16., 19.]),
        ("(every 8 last)", 16, vec![8., 16.]),
        ("(every 1)", 3, vec![1., 2., 3.]),
    ] {
        let text = format!(
            "(graph (per_row x Float32) (per_row limit UInt32)
            (loop limit ((s x)) (let* ((every (add s 1.0)))
                (next every) (collect {option} every (mul every 2.0)))))"
        );
        let model = load(text.as_bytes(), &[]).unwrap();
        let [a, b] = run(&model, &[&x, &indices(&[limit])]).unwrap();
        let shape = vec![expected.len() as u64, 1];
        assert_eq!(
            read(&b),
            (shape.clone(), expected.iter().map(|v| v * 2.).collect())
        );
        assert_eq!(read(&a), (shape, expected));
    }
}

#[test]
fn paired_submissions_keep_both_state_versions_and_sample_order() {
    let graph = b"(graph (per_row x Float32) (per_row y Float32) (per_row limit UInt32)
        (loop limit ((a x) (b y))
          (let* ((next_a (add b 1.0)) (next_b (add a 2.0)))
            (next next_a next_b) (collect (every 4 last) next_b next_a))))";
    let model = load(graph, &[]).unwrap();
    let x = tensor(&[1], &[0.]);
    let y = tensor(&[1], &[10.]);
    for limit in [6, 6, 5, 6] {
        let [b, a] = run(&model, &[&x, &y, &indices(&[limit])]).unwrap();
        let last = if limit == 6 { (19., 9.) } else { (8., 17.) };
        assert_eq!(read(&b), (vec![2], vec![16., last.0]));
        assert_eq!(read(&a), (vec![2], vec![6., last.1]));
    }
    assert_eq!(read(&x).1, [0.]);
    assert_eq!(read(&y).1, [10.]);
}

#[test]
fn batch_loop_keeps_prefix_order_and_sampling() {
    let graph = b"(graph (shared w Float32 (2 2)) (per_row x Float32) (per_row limit UInt32)
        (loop limit ((tail x) (acc (zeros Float32 (1 2))))
        (let* ((p (matmul (slice tail 0 0 1) w)) (sum (add acc p)))
        (next (slice tail 0 1 (sub (size tail 0) 1)) sum)
        (collect (every 2 last) sum p))))";
    let model = load(graph, &[shared_input(&[2, 2], &[1., 2., 3., 4.])]).unwrap();
    let x = tensor(&[4, 2], &[1., 0., 0., 1., 2., 0., 0., 2.]);
    for steps in [4, 3, 3, 1, 0, 4] {
        let [s, p] = run(&model, &[&x, &indices(&[steps])]).unwrap();
        let (sums, products) = match steps {
            4 => (vec![4., 6., 12., 18.], vec![3., 4., 6., 8.]),
            3 => (vec![4., 6., 6., 10.], vec![3., 4., 2., 4.]),
            1 => (vec![1., 2.], vec![1., 2.]),
            _ => (vec![], vec![]),
        };
        let shape = vec![sums.len() as u64 / 2, 2];
        assert_eq!(read(&s), (shape.clone(), sums));
        assert_eq!(read(&p), (shape, products));
    }
}

#[cfg(any(
    all(feature = "cuda", target_os = "linux"),
    all(feature = "metal", target_os = "macos")
))]
#[test]
#[ignore = "requires exclusive GPU selection"]
fn compare_loop_batch() {
    unsafe extern "C" fn proceed(_: *mut c_void) -> i32 {
        0
    }
    let _lock = GPU_SELECTION.lock().unwrap();
    // SAFETY: null error is allowed.
    assert_eq!(unsafe { te_gpu_set_device(0, null_mut()) }, 0);
    let reps = if std::env::var_os("TE_LOOP_TRACE").is_some() {
        1
    } else {
        14
    };
    for (k, n) in [(127, 65), (256, 512), (1024, 1024)] {
        for steps in [4, 32, 128] {
            let graph = format!(
                "(graph (shared w Float32 ({k} {n})) (per_row x Float32)
                (loop {steps} ((tail x) (acc (zeros Float32 (1 {n}))))
                (let* ((p (matmul (slice tail 0 0 1) w)) (sum (add acc p)))
                (next (slice tail 0 1 (sub (size tail 0) 1)) sum)
                (collect sum))))"
            );
            let data = |len, offset| {
                (0..len)
                    .map(|i| ((i * 7919 + offset) % 1009) as f32 / 1009. - 0.5)
                    .collect::<Vec<_>>()
            };
            let w = data(k * n, 17usize);
            let x = tensor(
                &[(steps + 1) as u64, k as u64],
                &data((steps + 1) * k, 11usize),
            );
            let mut reference = Vec::new();
            for mode in ["step", "batch"] {
                let model =
                    load(graph.as_bytes(), &[shared_input(&[k as u64, n as u64], &w)]).unwrap();
                let mut times = Vec::new();
                let mut peak = 0;
                let mut err = 0f32;
                for i in 0..reps {
                    let mut out = null_mut();
                    let start = std::time::Instant::now();
                    // SAFETY: live tensor and model, one result, no callback context.
                    let code = with_error(|e| unsafe {
                        te_model_run(
                            model.0,
                            &x.0.cast_const(),
                            1,
                            &mut out,
                            1,
                            if mode == "step" { Some(proceed) } else { None },
                            null_mut(),
                            e,
                        )
                    });
                    times.push(start.elapsed().as_nanos());
                    assert_eq!(code, 0);
                    peak = peak.max(te_last_call_memory().device_bytes);
                    let out = Tensor(out);
                    if i + 1 == reps {
                        let (shape, result) = read(&out);
                        assert_eq!(shape, [steps as u64, n as u64]);
                        if mode == "step" {
                            reference = result
                        } else {
                            for (&a, &b) in reference.iter().zip(&result) {
                                let delta = (a - b).abs();
                                assert!(delta < 0.0005, "{a} vs {b}");
                                err = err.max(delta);
                            }
                        }
                    }
                }
                assert!(peak > 0);
                let cold = times[0];
                let samples = if reps == 1 {
                    &mut times[..]
                } else {
                    &mut times[3..]
                };
                samples.sort_unstable();
                println!(
                    "loop,{steps},{k},{n},{mode},{cold},{},{peak},{err}",
                    samples[samples.len() / 2]
                );
            }
        }
    }
    // SAFETY: null error is allowed.
    assert_eq!(unsafe { te_gpu_set_device(-1, null_mut()) }, 0);
}

#[cfg(any(
    all(feature = "cuda", target_os = "linux"),
    all(feature = "metal", target_os = "macos")
))]
#[test]
#[ignore = "requires exclusive GPU selection"]
fn loop_batch_variants() {
    let _lock = GPU_SELECTION.lock().unwrap();
    // SAFETY: null error is allowed.
    assert_eq!(unsafe { te_gpu_set_device(0, null_mut()) }, 0);
    batch_loop_keeps_prefix_order_and_sampling();
    let model = load(
        b"(graph (shared w Float32 (2 2)) (per_row x Float32)
        (loop 4 ((s x)) (let* ((p (matmul x w)) (sum (add s p)))
        (next sum) (collect p sum))))",
        &[shared_input(&[2, 2], &[1., 0., 0., 1.])],
    )
    .unwrap();
    let [p, s] = run(&model, &[&tensor(&[1, 2], &[1., 2.])]).unwrap();
    assert_eq!(read(&p).1, [1., 2., 1., 2., 1., 2., 1., 2.]);
    assert_eq!(read(&s).1, [2., 4., 3., 6., 4., 8., 5., 10.]);
    // SAFETY: null error is allowed.
    assert_eq!(unsafe { te_gpu_set_device(-1, null_mut()) }, 0);
}
