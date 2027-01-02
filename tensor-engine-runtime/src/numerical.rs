//! Contracts for synchronous, host-backed graph calls.
use tensor_engine_core::{
    BFloat16, BufferView, DType, Element, Encoding, ErrorCode, Float16, TensorBatch,
    TensorBatchOutput, TensorDescriptor, TensorError,
};
use tensor_engine_ir::ResolvedGraph;

use crate::{Pool, Scratch};

/// Numerical contract at a host graph boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NumericalPolicy {
    /// Execute the caller's plan without running a reference.
    Fast,
    /// Execute the unpartitioned CPU graph on the current host.
    Deterministic,
    /// Check the caller's plan against the unpartitioned CPU graph.
    Bounded(Tolerance),
}

impl std::str::FromStr for NumericalPolicy {
    type Err = TensorError;

    fn from_str(value: &str) -> Result<Self, TensorError> {
        let invalid = || {
            TensorError::new(
                ErrorCode::InvalidBuffer,
                "expected deterministic, fast or bounded:<absolute>:<relative>",
            )
        };
        match value {
            "fast" => Ok(Self::Fast),
            "deterministic" => Ok(Self::Deterministic),
            _ => {
                let tolerances = value.strip_prefix("bounded:").ok_or_else(invalid)?;
                let (absolute, relative) = tolerances.split_once(':').ok_or_else(invalid)?;
                Ok(Self::Bounded(Tolerance::new(
                    absolute.parse().map_err(|_| invalid())?,
                    relative.parse().map_err(|_| invalid())?,
                )?))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    absolute: f64,
    relative: f64,
}

impl Tolerance {
    pub fn new(absolute: f64, relative: f64) -> Result<Self, TensorError> {
        if !absolute.is_finite() || !relative.is_finite() || absolute < 0. || relative < 0. {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "numerical tolerances must be finite and nonnegative",
            ));
        }
        Ok(Self { absolute, relative })
    }

    fn accepts(self, actual: f64, reference: f64, error: f64) -> bool {
        if error <= self.absolute {
            return true;
        }
        let scale = reference.abs();
        if scale == 0. {
            return false;
        }
        // For opposite-sign extreme f64s, compute a normalized difference
        // before adding the absolute allowance. Both values here are finite.
        let excess = if error.is_finite() {
            (error - self.absolute) / scale
        } else {
            (actual.abs() - self.absolute) / scale + 1.
        };
        excess <= self.relative
    }
}

/// Observed error over finite elements. A nonzero error against zero
/// gives an infinite maximum relative error. Matching NaNs and infinities
/// do not contribute to these maxima.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NumericalReport {
    pub max_absolute_error: f64,
    pub max_relative_error: f64,
}

impl NumericalPolicy {
    /// Run a synchronous host-output plan under the requested contract.
    /// The bounded mode publishes outputs only after every output passes.
    /// The selected plan must be finished when `run` returns.
    /// A deterministic result is reproducible under the same CPU and kernel
    /// configuration. Different architectures can use different CPU kernels.
    pub fn execute(
        self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        outputs: &mut [TensorBatchOutput<'_>],
        run: impl FnOnce(&mut [TensorBatchOutput<'_>]) -> Result<(), TensorError>,
    ) -> Result<Option<NumericalReport>, TensorError> {
        let tolerance = match self {
            Self::Fast => return run(outputs).map(|()| None),
            Self::Deterministic => return crate::execute(graph, inputs, outputs).map(|()| None),
            Self::Bounded(tolerance) => tolerance,
        };
        let rows = crate::check_outputs(graph, outputs)?;
        crate::check_inputs::<()>(graph, inputs, &[], rows)?;
        let mut pool = Pool::default();
        let mut allocate = || {
            outputs
                .iter()
                .map(|out| Scratch::download(&mut pool, out.data.byte_len(), |_| Ok(())))
                .collect::<Result<Vec<_>, _>>()
        };
        let mut candidate = allocate()?;
        let mut reference = allocate()?;
        run(&mut output_views(outputs, &mut candidate))?;
        crate::execute(graph, inputs, &mut output_views(outputs, &mut reference))?;

        let mut report = NumericalReport::default();
        for (index, ((actual, expected), out)) in candidate
            .iter()
            .zip(&reference)
            .zip(outputs.iter())
            .enumerate()
        {
            compare(
                &out.descriptor,
                actual.view(),
                expected.view(),
                tolerance,
                &mut report,
            )
            .map_err(|error| {
                if error.code() != ErrorCode::NumericalMismatch {
                    return error;
                }
                TensorError::new(error.code(), format!("output {index}, {}", error.message()))
            })?;
        }
        for (out, actual) in outputs.iter_mut().zip(&candidate) {
            out.data
                .overwrite_bytes()?
                .copy_from_slice(actual.view().as_slice::<u8>()?);
        }
        Ok(Some(report))
    }
}

fn output_views<'a>(
    outputs: &[TensorBatchOutput<'_>],
    storage: &'a mut [Scratch],
) -> Vec<TensorBatchOutput<'a>> {
    outputs
        .iter()
        .zip(storage)
        .map(|(out, storage)| TensorBatchOutput {
            descriptor: out.descriptor.clone(),
            rows: out.rows,
            data: storage.output(),
        })
        .collect()
}

fn compare(
    descriptor: &TensorDescriptor,
    actual: BufferView<'_>,
    reference: BufferView<'_>,
    tolerance: Tolerance,
    report: &mut NumericalReport,
) -> Result<(), TensorError> {
    match (descriptor.encoding, descriptor.dtype) {
        (Encoding::Plain, DType::Float32) => {
            floats::<f32>(actual, reference, f64::from, tolerance, report)
        }
        (Encoding::Plain, DType::Float64) => {
            floats::<f64>(actual, reference, |x| x, tolerance, report)
        }
        (Encoding::Float16, _) => floats::<Float16>(
            actual,
            reference,
            |x| f32::from(x).into(),
            tolerance,
            report,
        ),
        (Encoding::BFloat16, _) => floats::<BFloat16>(
            actual,
            reference,
            |x| f32::from(x).into(),
            tolerance,
            report,
        ),
        _ => {
            let actual = actual.as_slice::<u8>()?;
            let reference = reference.as_slice::<u8>()?;
            if let Some(offset) = actual.iter().zip(reference).position(|(x, y)| x != y) {
                return Err(TensorError::new(
                    ErrorCode::NumericalMismatch,
                    format!("byte {offset} differs from the CPU reference"),
                ));
            }
            Ok(())
        }
    }
}

fn floats<T: Element>(
    actual: BufferView<'_>,
    reference: BufferView<'_>,
    to_f64: impl Fn(T) -> f64,
    tolerance: Tolerance,
    report: &mut NumericalReport,
) -> Result<(), TensorError> {
    for (index, (&actual, &reference)) in actual
        .as_slice::<T>()?
        .iter()
        .zip(reference.as_slice::<T>()?)
        .enumerate()
    {
        let actual = to_f64(actual);
        let reference = to_f64(reference);
        if actual == reference || (actual.is_nan() && reference.is_nan()) {
            continue;
        }
        let error = (actual - reference).abs();
        if !actual.is_finite()
            || !reference.is_finite()
            || !tolerance.accepts(actual, reference, error)
        {
            return Err(TensorError::new(
                ErrorCode::NumericalMismatch,
                format!("element {index} is {actual}, CPU reference is {reference}"),
            ));
        }
        let relative = if error.is_finite() {
            error / reference.abs()
        } else {
            actual.abs() / reference.abs() + 1.
        };
        report.max_absolute_error = report.max_absolute_error.max(error);
        report.max_relative_error = report.max_relative_error.max(relative);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor_engine_core::MutableBufferView;
    use tensor_engine_ir::Graph;

    #[test]
    fn bounded_rejection_leaves_every_output_unpublished() {
        let graph: Graph = "(graph (per_row x Float32) (output (abs x) (add x x)))"
            .parse()
            .unwrap();
        let ty = TensorDescriptor::new(DType::Float32, [2]);
        let resolved = graph.resolve(std::slice::from_ref(&ty)).unwrap();
        let x = [1f32, 2.];
        let inputs = [TensorBatch {
            descriptor: ty.clone(),
            rows: 1,
            is_constant: false,
            data: BufferView::from_slice(&x),
        }];
        let mut first = [-1f32; 2];
        let mut second = [-1f32; 2];
        let mut outputs = [&mut first, &mut second].map(|out| TensorBatchOutput {
            descriptor: ty.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(out),
        });
        let policy = NumericalPolicy::Bounded(Tolerance::new(0.001, 0.).unwrap());
        let error = policy
            .execute(&resolved, &inputs, &mut outputs, |out| {
                crate::execute(&resolved, &inputs, out)?;
                out[1]
                    .data
                    .overwrite_bytes()?
                    .copy_from_slice(BufferView::from_slice(&[2f32, 5.]).as_slice::<u8>()?);
                Ok(())
            })
            .unwrap_err();
        assert_eq!(error.code(), ErrorCode::NumericalMismatch);
        assert!(error.message().starts_with("output 1, element 1"));
        assert_eq!((first, second), ([-1.; 2], [-1.; 2]));
    }

    #[test]
    fn deterministic_uses_the_cpu_order_even_with_a_different_plan_available() {
        let graph: Graph = "(graph (per_row x Float32) (output (add x x)))"
            .parse()
            .unwrap();
        let ty = TensorDescriptor::new(DType::Float32, [3]);
        let resolved = graph.resolve(std::slice::from_ref(&ty)).unwrap();
        let x = [1f32, -0., f32::INFINITY];
        let inputs = [TensorBatch {
            descriptor: ty.clone(),
            rows: 1,
            is_constant: false,
            data: BufferView::from_slice(&x),
        }];
        let mut result = [0f32; 3];
        let mut outputs = [TensorBatchOutput {
            descriptor: ty,
            rows: 1,
            data: MutableBufferView::from_slice(&mut result),
        }];
        NumericalPolicy::Deterministic
            .execute(&resolved, &inputs, &mut outputs, |_| {
                panic!("selected plan was submitted")
            })
            .unwrap();
        assert_eq!(
            result.map(f32::to_bits),
            [2f32, -0., f32::INFINITY].map(f32::to_bits)
        );
    }

    #[test]
    fn float_rules_and_integer_storage_are_checked() {
        let nan = f64::NAN;
        let inf = f64::INFINITY;
        let tolerance = Tolerance::new(0.01, 0.02).unwrap();
        let ty = TensorDescriptor::new(DType::Float64, [5]);
        let mut report = NumericalReport::default();
        let expected = [nan, f64::INFINITY, -0., 1., 100.];
        let actual = [nan, inf, 0., 1.01, 102.];
        compare(
            &ty,
            BufferView::from_slice(&actual),
            BufferView::from_slice(&expected),
            tolerance,
            &mut report,
        )
        .unwrap();
        assert_eq!(report.max_absolute_error, 2.);
        assert_eq!(report.max_relative_error, 0.02);
        for invalid in [
            [nan, -inf, 0., 1., 100.],
            [0., inf, 0., 1., 100.],
            [nan, inf, 0., 1., 104.],
        ] {
            let error = compare(
                &ty,
                BufferView::from_slice(&invalid),
                BufferView::from_slice(&expected),
                tolerance,
                &mut report,
            )
            .unwrap_err();
            assert_eq!(error.code(), ErrorCode::NumericalMismatch);
        }
        let ty = TensorDescriptor::new(DType::UInt64, [1]);
        assert!(
            compare(
                &ty,
                BufferView::from_slice(&[u64::MAX]),
                BufferView::from_slice(&[u64::MAX - 1]),
                tolerance,
                &mut report
            )
            .is_err()
        );
        assert!(Tolerance::new(f64::NAN, 0.).is_err());
        assert!("bounded:-1:0".parse::<NumericalPolicy>().is_err());
        assert!(
            Tolerance::new(0., 2.)
                .unwrap()
                .accepts(f64::MAX, -f64::MAX, f64::INFINITY)
        );
        assert!(
            !Tolerance::new(0., 1.)
                .unwrap()
                .accepts(f64::MAX, -f64::MAX, f64::INFINITY)
        );
    }
}
