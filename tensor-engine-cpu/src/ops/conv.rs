use super::{Rows, for_each_row};
use tensor_engine_core::{Conv2d, DType, ErrorCode, TensorBatch, TensorBatchOutput, TensorError};

/// Direct NCHW reference. Padding taps are skipped, including non-finite
/// weights outside the image. Only the accumulator is live per output.
pub fn conv2d(
    x: &TensorBatch<'_>,
    w: &TensorBatch<'_>,
    p: Conv2d,
    out: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    if [&x.descriptor, &w.descriptor, &out.descriptor]
        .iter()
        .any(|d| d.plain() != Some(DType::Float32))
    {
        return Err(TensorError::new(
            ErrorCode::UnsupportedDType,
            "conv2d requires plain Float32",
        ));
    }
    if [x, w].iter().any(|b| !b.is_constant && b.rows != out.rows) {
        return Err(TensorError::new(
            ErrorCode::RowCountMismatch,
            "conv2d batch mismatch",
        ));
    }
    let shape = p.output_shape(&x.descriptor.shape, &w.descriptor.shape)?;
    if out.descriptor.shape != shape {
        return Err(TensorError::new(
            ErrorCode::OutputMismatch,
            "conv2d output shape mismatch",
        ));
    }
    let &[.., c, h, width] = x.descriptor.shape.as_slice() else {
        unreachable!()
    };
    let &[o, channels, kh, kw] = w.descriptor.shape.as_slice() else {
        unreachable!()
    };
    let &[.., oh, ow] = shape.as_slice() else {
        unreachable!()
    };
    let src = Rows::<f32>::new(x)?;
    let filters = Rows::<f32>::new(w)?;
    for_each_row::<f32>(out, |row, dst| {
        let weights = filters.row(row);
        for (image, result) in src
            .row(row)
            .chunks_exact(c * h * width)
            .zip(dst.chunks_exact_mut(o * oh * ow))
        {
            for (oc, plane) in result.chunks_exact_mut(oh * ow).enumerate() {
                let base = oc / (o / p.groups) * channels;
                for (pos, v) in plane.iter_mut().enumerate() {
                    let y = pos / ow * p.stride[0];
                    let x = pos % ow * p.stride[1];
                    let mut sum = 0.0f32;
                    for ic in 0..channels {
                        for ky in 0..kh {
                            let iy = (y + ky * p.dilation[0]).wrapping_sub(p.padding[0]);
                            if iy >= h {
                                continue;
                            }
                            for kx in 0..kw {
                                let ix = (x + kx * p.dilation[1]).wrapping_sub(p.padding[2]);
                                if ix < width {
                                    let a = image[((base + ic) * h + iy) * width + ix];
                                    let b = weights[((oc * channels + ic) * kh + ky) * kw + kx];
                                    sum += a * b;
                                }
                            }
                        }
                    }
                    v.write(sum);
                }
            }
        }
        Ok(())
    })
}
