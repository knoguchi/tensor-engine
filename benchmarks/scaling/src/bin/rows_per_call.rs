//! CPU time of a batch of a multilayer graph, by the rows of each call. The
//! weights are packed once.
//!
//! Arguments: rows of the batch (8192), then the numbers of layers (1,4,16),
//! then the rows of each call (16,32,64,128).

use scaling::*;
use tensor_engine_runtime::{PackedInputs, execute_packed};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let list = |i: usize, default: &str| -> Vec<usize> {
        let text = args.get(i).map_or(default, |arg| arg);
        text.split(',').map(|x| x.parse().unwrap()).collect()
    };
    let (rows, layers, steps) = (
        list(0, "8192")[0],
        list(1, "1,4,16"),
        list(2, "16,32,64,128"),
    );

    let x = data(rows * N, 1, 1.0);
    let all_weights = weights(*layers.iter().max().unwrap());
    println!("median ms per batch of {rows} rows");
    println!("{:>6}{:>10}{:>10}", "layers", "rows/call", "ms");
    for &layers in &layers {
        let (graph, weights) = (graph(layers), &all_weights[..layers]);
        let packed = PackedInputs::new(&graph);
        let mut expected: Option<Vec<f32>> = None;
        for &step in &steps {
            assert!(rows.is_multiple_of(step));
            let mut y = vec![0.0; rows * N];
            let shared = Shared::new(&mut y);
            let mut times = vec![];
            let work = |row: usize| {
                let inputs = inputs(&x[row * N..][..step * N], step, weights);
                let resolved = graph.resolve(&descriptors(&inputs)).unwrap();
                // SAFETY: every row belongs to one call.
                let part = unsafe { shared.part(row, step) };
                execute_packed(
                    &resolved,
                    &inputs,
                    &[],
                    &mut [output(part, step)],
                    None,
                    &packed,
                )
                .unwrap();
            };
            with_threads(&cpus(), true, rows, step, work, |run| {
                let turns = if layers * rows > 8 * 8192 { 5 } else { 13 };
                run();
                times.extend((1..turns).map(|_| run()));
            });
            let expected = expected.get_or_insert_with(|| y.clone());
            let same = expected
                .iter()
                .zip(&y)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "the result depends on the rows per call");
            println!("{layers:>6}{step:>10}{:>10.1}", median(times));
        }
    }
}
