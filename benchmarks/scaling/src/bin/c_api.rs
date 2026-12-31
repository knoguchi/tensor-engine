//! CPU products through the C API from several threads at once. No device is
//! set.

use scaling::{N, data};
use std::ptr::{null, null_mut};
use std::time::Instant;
use tensor_engine::*;

const ROWS: usize = 128;
const CALLS: usize = 60;

#[derive(Clone, Copy)]
struct Model(*const te_model);
// SAFETY: the header allows use of a model by several threads.
unsafe impl Send for Model {}

fn descriptor(shape: &[u64]) -> te_descriptor {
    te_descriptor {
        dtype: 1,
        encoding: 0,
        rank: shape.len() as u32,
        shape: shape.as_ptr(),
    }
}

fn input(shape: &[u64], x: &[f32], is_constant: bool) -> te_batch {
    te_batch {
        descriptor: descriptor(shape),
        data: x.as_ptr().cast(),
        byte_len: size_of_val(x) as u64,
        rows: ROWS as u64,
        is_constant: is_constant.into(),
        cache_key: null(),
    }
}

fn main() {
    let (x, w) = (data(ROWS * N, 1, 1.0), data(N * N, 2, 1.0));
    let (vector, matrix) = ([N as u64], [N as u64; 2]);
    let text = "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))";
    let weights = te_shared {
        descriptor: descriptor(&matrix),
        data: w.as_ptr().cast(),
        byte_len: size_of_val(&w[..]) as u64,
    };
    let mut model = null_mut();
    // SAFETY: all pointers are valid, and `w` outlives the model.
    let code = unsafe {
        let len = text.len() as u64;
        te_model_load(
            text.as_ptr().cast(),
            len,
            &weights,
            1,
            &mut model,
            null_mut(),
        )
    };
    assert_eq!(code, 0);
    let shared = Model(model);

    for name in ["te_model_execute", "te_matmul"] {
        for threads in [1, 8, 28] {
            let start = Instant::now();
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    let (x, w, vector, matrix) = (&x, &w, &vector, &matrix);
                    scope.spawn(move || {
                        let model = shared;
                        let mut y = vec![0.0f32; ROWS * N];
                        let (lhs, rhs) = (input(vector, x, false), input(matrix, w, true));
                        let out = te_batch_output {
                            descriptor: descriptor(vector),
                            data: y.as_mut_ptr().cast(),
                            byte_len: size_of_val(&y[..]) as u64,
                            rows: ROWS as u64,
                        };
                        for _ in 0..CALLS {
                            // SAFETY: all pointers are valid, and each thread
                            // has its own output.
                            let code = unsafe {
                                if name == "te_matmul" {
                                    te_matmul(&lhs, &rhs, &out, null_mut())
                                } else {
                                    te_model_execute(model.0, &lhs, 1, &out, 1, null_mut())
                                }
                            };
                            assert_eq!(code, 0);
                        }
                    });
                }
            });
            let flops = 2.0 * (ROWS * N * N * CALLS * threads) as f64;
            let gflops = flops / start.elapsed().as_secs_f64() / 1e9;
            println!("{name:<18}{threads:>3} threads{gflops:>7.0} GFLOPS");
        }
    }
    // SAFETY: loaded above, and no call uses it any more.
    unsafe { te_model_release(model) };
}
