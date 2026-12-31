//! Run the upper half of Granite's experts on the Mac via SSH stdio.
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("macOS required");
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{
        io::{self, BufReader, BufWriter, Read, Write},
        process::{Command, Stdio},
        time::Instant,
    };
    use tensor_engine_core::{
        BufferView, DType, Encoding, MutableBufferView, Q8Block, TensorBatch, TensorBatchOutput,
        TensorDescriptor, TensorError,
    };
    use tensor_engine_metal::{Device, DeviceMatrix};
    fn word(r: &mut impl Read) -> io::Result<usize> {
        let mut b = [0; 4];
        r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b) as usize)
    }
    fn mul(
        device: &Device,
        x: &[f32],
        k: usize,
        w: &DeviceMatrix,
        n: usize,
    ) -> Result<Vec<f32>, TensorError> {
        let rows = x.len() / k;
        let mut y = vec![0.; rows * n];
        device.matmul(
            &TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [rows, k]),
                data: BufferView::from_slice(x),
                rows: 1,
                is_constant: false,
            },
            w,
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, [rows, n]),
                data: MutableBufferView::from_slice(&mut y),
                rows: 1,
            },
        )?;
        Ok(y)
    }
    let dev = Device::new()?;
    let mut args = std::env::args().skip(1);
    let host = args.next().ok_or("expected host")?;
    let cmd = args.next().ok_or("expected remote command")?;
    let mut child = Command::new("ssh")
        .args(["-T", "--", &host, &cmd])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut rx = BufReader::new(child.stdout.take().unwrap());
    let mut tx = BufWriter::new(child.stdin.take().unwrap());
    let start = Instant::now();
    let mut layers = Vec::new();
    let (mut batches, mut pairs, mut weights) = (0, 0, 0);
    let (mut incoming, mut outgoing) = (0, 0);
    loop {
        let op = word(&mut rx)?;
        if op == 0 {
            break;
        }
        let layer = word(&mut rx)?;
        if op == 1 {
            let (e, h, n) = (word(&mut rx)?, word(&mut rx)?, word(&mut rx)?);
            // Bound the experimental wire format to the validation model.
            if layer != layers.len() || layer >= 24 || (e, h, n) != (1024, 512, 16) {
                return Err(format!("unexpected layer {layer} shape {e} {h} {n}").into());
            }
            let mut matrices = Vec::new();
            for (k, m) in [(e, h), (e, h), (h, e)] {
                let size = k * m * n;
                let mut bank = vec![0; size / 32 * 34];
                rx.read_exact(&mut bank)?;
                weights += bank.len();
                for i in 0..n {
                    let blocks: Vec<_> = (i * k * m / 32..(i + 1) * k * m / 32)
                        .map(|j| Q8Block {
                            scale: [bank[size + 2 * j], bank[size + 2 * j + 1]],
                            values: std::array::from_fn(|b| bank[32 * j + b] as i8),
                        })
                        .collect();
                    matrices.push(dev.upload(&TensorBatch {
                        descriptor: TensorDescriptor::encoded(
                            DType::Float32,
                            Encoding::Q8_0,
                            [k, m],
                        ),
                        data: BufferView::from_slice(&blocks),
                        rows: 1,
                        is_constant: true,
                    })?);
                }
            }
            layers.push(matrices);
            if layers.len() % 6 == 0 {
                eprintln!(
                    "Metal loaded {} layers in {:?}",
                    layers.len(),
                    start.elapsed()
                );
            }
            continue;
        }
        if op != 2 || layer >= layers.len() {
            return Err("invalid job".into());
        }
        let n = word(&mut rx)?;
        if !(1..=1024).contains(&n) {
            return Err("invalid row count".into());
        }
        let mut by_expert: [Vec<usize>; 16] = Default::default();
        for i in 0..n {
            let id = word(&mut rx)?;
            by_expert.get_mut(id).ok_or("invalid expert")?.push(i);
        }
        let mut raw = vec![0u8; n * 1152];
        rx.read_exact(&mut raw)?;
        let trace = std::env::var_os("TE_TRACE").filter(|_| batches == 0 || batches == 48);
        let mut stages = trace.as_ref().map(|_| vec![0f32; n * 512 * 4]);
        let mut out = vec![0u8; n * 4096];
        incoming += 12 + n * 4 + raw.len();
        outgoing += out.len();
        let w = &layers[layer];
        for (id, indices) in by_expert.iter().enumerate() {
            if indices.is_empty() {
                continue;
            }
            let mut x = Vec::with_capacity(indices.len() * 1024);
            for &index in indices {
                let row = &raw[index * 1152..(index + 1) * 1152];
                for b in 0..32 {
                    let at = 1024 + 4 * b;
                    let scale = Q8Block {
                        scale: [row[at], row[at + 1]],
                        values: [0; 32],
                    }
                    .scale();
                    x.extend(
                        row[b * 32..(b + 1) * 32]
                            .iter()
                            .map(|&v| f32::from(v as i8) * scale),
                    );
                }
            }
            let mut gate = mul(&dev, &x, 1024, &w[id], 512)?;
            let up = mul(&dev, &x, 1024, &w[16 + id], 512)?;
            let mut save = |stage: usize, data: &[f32]| {
                if let Some(buf) = &mut stages {
                    for (&i, row) in indices.iter().zip(data.as_chunks::<512>().0) {
                        let a = (stage * n + i) * 512;
                        buf[a..a + 512].copy_from_slice(row);
                    }
                }
            };
            save(0, &gate);
            save(1, &up);
            for (g, u) in gate.iter_mut().zip(up) {
                *g = *g * (1. / (1. + (-*g).exp())) * u;
            }
            save(2, &gate);
            // CUDA pack_warp rounds the codes using the unrounded scale
            // but stores a binary16 scale. Reconstruct those exact values
            // before the Metal backend quantizes the left operand.
            for group in gate.as_chunks_mut::<32>().0 {
                let scale = group.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.;
                if scale == 0. {
                    continue;
                }
                let exp = ((scale.to_bits() >> 23) as i32 - 127).max(-14);
                let ulp = 2f32.powi(exp - 10);
                let stored = (scale / ulp).round_ties_even() * ulp;
                for x in group {
                    *x = (*x / scale).round() * stored;
                }
            }
            save(3, &gate);
            let y = mul(&dev, &gate, 512, &w[32 + id], 1024)?;
            for (&i, row) in indices.iter().zip(y.as_chunks::<1024>().0) {
                for (dst, v) in out[i * 4096..(i + 1) * 4096]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(row)
                {
                    dst.copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        if let (Some(dir), Some(data)) = (trace, stages) {
            let dir = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir)?;
            std::fs::write(
                dir.join(format!("{batches}.metal")),
                data.iter()
                    .flat_map(|f| f.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
            std::fs::write(dir.join(format!("{batches}.wire")), raw)?;
        }
        tx.write_all(&out)?;
        tx.flush()?;
        batches += 1;
        pairs += n;
    }
    drop(tx);
    if !child.wait()?.success() {
        return Err("CUDA coordinator failed".into());
    }
    eprintln!(
        "Metal weights={weights} batches={batches} routes={pairs} input_bytes={incoming} output_bytes={outgoing} total={:?}",
        start.elapsed()
    );
    Ok(())
}
