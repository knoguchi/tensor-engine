//! A row fingerprint and two equal-shaped, distinct branches catch permutations.
//! Export one branch twice, out of graph order. The dot product can fuse.
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::{Graph, ResolvedGraph};
use tensor_engine_runtime::execute;

pub struct Case {
    pub rows: usize,
    pub height: usize,
    pub width: usize,
    pub graph: Graph,
    pub weights: Vec<f32>,
    x: Vec<f32>,
    bias: Vec<f32>,
}

pub type Values = Vec<Vec<f32>>;

impl Case {
    pub fn new(rows: usize, height: usize, width: usize, product: bool) -> Self {
        let (shared, branch) = if product {
            ("(shared w Float32)", "(matmul x w)")
        } else {
            ("", "(add x x)")
        };
        let graph = format!(
            "(graph (per_row x Float32) (shared b Float32) {shared}
            (let* ((r (reduce_sum (mul (add x b) x) 1))
                   (a {branch}) (d (mul x b)))
            (output d r a d)))"
        )
        .parse()
        .unwrap();
        let x = (0..rows * height * width)
            .map(|i| {
                let row = i / (height * width);
                (row + 1) as f32 + (i % (height * width)) as f32 / (height * width) as f32
            })
            .collect();
        let bias = (0..width).map(|i| (i + 1) as f32 / 37.).collect();
        // Reverse the columns so the product has an exact independent oracle.
        let mut weights = vec![];
        if product {
            weights.resize(width * width, 0.);
            for i in 0..width {
                weights[i * width + width - 1 - i] = 1.;
            }
        }
        Self {
            weights,
            rows,
            height,
            width,
            graph,
            x,
            bias,
        }
    }

    pub fn run(
        &self,
        tile: usize,
        mut run: impl FnMut(&ResolvedGraph<'_>, &[TensorBatch<'_>], &mut [TensorBatchOutput<'_>]),
    ) -> Values {
        let n = self.height * self.width;
        let mut types = vec![
            TensorDescriptor::new(DType::Float32, [self.height, self.width]),
            TensorDescriptor::new(DType::Float32, [self.width]),
        ];
        if !self.weights.is_empty() {
            types.push(TensorDescriptor::new(
                DType::Float32,
                [self.width, self.width],
            ));
        }
        let g = self.graph.resolve(&types).unwrap();
        let desc = g.output_descriptors();
        assert_eq!(
            desc,
            &[
                types[0].clone(),
                TensorDescriptor::new(DType::Float32, [self.height, 1]),
                types[0].clone(),
                types[0].clone()
            ]
        );
        let mut result: Values = [n, self.height, n, n]
            .map(|stride| vec![f32::NAN; self.rows * stride])
            .into();
        for start in (0..self.rows).step_by(tile) {
            let rows = tile.min(self.rows - start);
            let mut inputs = vec![
                TensorBatch {
                    descriptor: types[0].clone(),
                    rows,
                    data: BufferView::from_slice(&self.x[start * n..(start + rows) * n]),
                    is_constant: false,
                },
                TensorBatch {
                    descriptor: types[1].clone(),
                    rows,
                    data: BufferView::from_slice(&self.bias),
                    is_constant: true,
                },
            ];
            if !self.weights.is_empty() {
                inputs.push(TensorBatch {
                    descriptor: types[2].clone(),
                    rows,
                    data: BufferView::from_slice(&self.weights),
                    is_constant: true,
                });
            }
            let mut outputs: Vec<_> = result
                .iter_mut()
                .zip(desc)
                .map(|(buf, d)| {
                    let stride = buf.len() / self.rows;
                    TensorBatchOutput {
                        descriptor: d.clone(),
                        rows,
                        data: MutableBufferView::from_slice(
                            &mut buf[start * stride..(start + rows) * stride],
                        ),
                    }
                })
                .collect();
            run(&g, &inputs, &mut outputs);
        }
        result
    }

    pub fn cpu(&self, tile: usize) -> Values {
        self.run(tile, |g, x, y| execute(g, x, y).unwrap())
    }

    pub fn reference(&self) -> Values {
        let y = self.cpu(self.rows);
        assert_eq!(y[0], y[3]);
        for (i, &x) in self.x.iter().enumerate() {
            assert_eq!(y[0][i], x * self.bias[i % self.width]);
            let a = if self.weights.is_empty() {
                x + x
            } else {
                self.x[(i / self.width + 1) * self.width - 1 - i % self.width]
            };
            assert_eq!(y[2][i], a);
        }
        for (i, line) in self.x.chunks_exact(self.width).enumerate() {
            let sum: f64 = line
                .iter()
                .zip(&self.bias)
                .map(|(&x, &b)| (f64::from(x) + f64::from(b)) * f64::from(x))
                .sum();
            assert!((f64::from(y[1][i]) - sum).abs() <= 1e-5 * (1. + sum.abs()));
        }
        y
    }

    pub fn compare(&self, mode: &str, expected: &Values, actual: &Values) {
        let mut absolute = 0_f64;
        let mut relative = 0_f64;
        assert_eq!(actual.len(), expected.len());
        for (slot, (xs, ys)) in expected.iter().zip(actual).enumerate() {
            assert_eq!(xs.len(), ys.len());
            for (i, (&x, &y)) in xs.iter().zip(ys).enumerate() {
                let delta = (f64::from(x) - f64::from(y)).abs();
                let scale = f64::from(x).abs();
                let bound = if slot == 1 { 1e-5 * (1. + scale) } else { 0. };
                assert!(
                    delta <= bound,
                    "{mode} output {slot} row {} element {i}: {x} vs {y}",
                    i / (xs.len() / self.rows)
                );
                absolute = absolute.max(delta);
                if scale > 0. {
                    relative = relative.max(delta / scale);
                }
            }
        }
        let key = format!(
            "rows={} shape={}x{} matmul={} {mode}",
            self.rows,
            self.height,
            self.width,
            !self.weights.is_empty()
        );
        println!("{key} abs={absolute:e} rel={relative:e}");
        if let Some(dir) = std::env::var_os("TE_TRANSFORM_DIR") {
            // Separate files keep parallel test binaries independent.
            let path = std::path::Path::new(&dir).join(format!("{key}.bin"));
            let bytes: Vec<_> = actual
                .iter()
                .flatten()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            std::fs::write(path, bytes).unwrap();
        }
    }
}

pub fn cases() -> impl Iterator<Item = Case> {
    [1, 3, 4, 5, 9].into_iter().flat_map(|rows| {
        [
            (7, 31, false),
            (8, 32, false),
            (9, 33, false),
            (13, 33, true),
        ]
        .map(|(h, w, product)| Case::new(rows, h, w, product))
    })
}
