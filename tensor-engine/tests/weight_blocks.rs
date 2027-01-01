//! Cold file reads and bounded host cache reuse for a selected matrix product.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]
#[path = "common/disk.rs"]
mod disk;
use std::{
    fs::{File, OpenOptions},
    io::Write,
    time::Instant,
};
use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
    memory::{self, Space},
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device;
use tensor_engine_ir::Graph;
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device;
use tensor_engine_runtime::{DeviceSession, TileIo, WeightBlocks, WeightFile};
const E: usize = 32;
const K: usize = 256;
const N: usize = 256;
const T: usize = 32;
const B: usize = 4 * K * N;
const CACHE: usize = 8 * B;

fn weight(e: usize, i: usize) -> f32 {
    (((i * 19 + e * 7 + i / 97) % 101) as f32 - 50.) / 64.
}
fn bank_file() -> File {
    let dir = std::env::var_os("TE_DISK_DIR").unwrap_or_else(|| std::env::var_os("HOME").unwrap());
    let path = std::path::PathBuf::from(dir).join(format!(".te-blocks-{}", std::process::id()));
    let mut file = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    std::fs::remove_file(path).unwrap();
    disk::prepare(&file);
    for e in 0..E {
        let w: Vec<_> = (0..K * N).map(|i| weight(e, i)).collect();
        file.write_all(BufferView::from_slice(&w).as_slice().unwrap())
            .unwrap();
    }
    file.sync_all().unwrap();
    file
}

struct Fault {
    file: WeightFile,
    fail: Option<usize>,
}
impl TileIo for Fault {
    fn read(&mut self, i: usize, offset: usize, dst: &mut [u8]) -> Result<(), TensorError> {
        if let Some(fail) = self.fail
            && (offset..offset + dst.len()).contains(&fail)
        {
            self.fail = None;
            self.file
                .read(i, offset, &mut dst[..fail - offset + 4096])?;
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "injected short read",
            ));
        }
        self.file.read(i, offset, dst)
    }
    fn write(&mut self, _: usize, _: usize, _: &[u8]) -> Result<(), TensorError> {
        unreachable!()
    }
}

#[test]
#[ignore = "requires GPU and disk-backed storage"]
fn compare_weight_blocks() {
    let file = bank_file();
    let mut gpu = Device::new().unwrap();
    let g: Graph = "(graph (per_row x Float32) (shared bank Float32) (per_row ids UInt32)
        (output (matmul x (gather bank ids 0))))"
        .parse()
        .unwrap();
    let bank = TensorDescriptor::new(DType::Float32, [E, K, N]);
    let x: Vec<_> = (0..T * K)
        .map(|i| ((i * 17 % 29) as f32 - 14.) / 16.)
        .collect();
    for (unique, step) in [(2, 16), (8, 4), (8, 1), (32, 1)] {
        let ids: Vec<_> = (0..2 * T)
            .map(|i| ((i * 13 % unique) * step) as u32)
            .collect();
        let mut expected = vec![0f32; 2 * T * N];
        for (p, &id) in ids.iter().enumerate() {
            for k in 0..K {
                for j in 0..N {
                    expected[p * N + j] += x[p / 2 * K + k] * weight(id as usize, k * N + j);
                }
            }
        }
        for mode in ["full", "cold", "retry", "warm"] {
            let full = mode == "full";
            let count = if full { E } else { unique };
            let types = [
                TensorDescriptor::new(DType::Float32, [T, 1, 1, K]),
                TensorDescriptor::new(DType::Float32, [count, K, N]),
                TensorDescriptor::new(DType::UInt32, [T, 2]),
            ];
            let resolved = g.resolve(&types).unwrap();
            let mut session = DeviceSession::new(&mut gpu);
            let mut samples = Vec::new();
            for trial in 0..8 {
                let mut actual = vec![f32::NAN; expected.len()];
                let mut out = [TensorBatchOutput {
                    descriptor: resolved.output_descriptors()[0].clone(),
                    rows: 1,
                    data: MutableBufferView::from_slice(&mut actual),
                }];
                let mut reader = WeightFile::new(file.try_clone().unwrap(), 0);
                let fault = Fault {
                    file: WeightFile::new(file.try_clone().unwrap(), 0),
                    fail: (mode == "retry").then_some((unique / 2) * step * B),
                };
                let mut cache = WeightBlocks::new(fault, 1, bank.clone(), CACHE).unwrap();
                let hit = match mode {
                    "retry" => {
                        assert_eq!(
                            cache.select(&ids, count * B).unwrap_err().code(),
                            ErrorCode::InvalidBuffer
                        );
                        if step == 1 {
                            0
                        } else {
                            (unique / 2).min(CACHE / B)
                        }
                    }
                    "warm" => {
                        cache.select(&ids, count * B).unwrap();
                        unique.min(CACHE / B)
                    }
                    _ => 0,
                };
                assert_eq!(cache.cached_bytes(), hit * B);
                disk::prepare(&file);
                session.set_profiling(trial == 0);
                memory::reset_peaks();
                let disk_start = disk::read_bytes();
                let start = Instant::now();
                let mut all;
                let selected;
                let held;
                let (data, indices, read) = if full {
                    all = vec![0f32; E * K * N];
                    held = memory::hold(Space::Host, E * B);
                    reader
                        .read(
                            1,
                            0,
                            MutableBufferView::from_slice(&mut all)
                                .overwrite_bytes()
                                .unwrap(),
                        )
                        .unwrap();
                    (BufferView::from_slice(&all), ids.as_slice(), held.bytes())
                } else {
                    selected = cache.select(&ids, count * B).unwrap();
                    assert_eq!(selected.descriptor, types[1]);
                    assert_eq!(selected.hits, hit);
                    (
                        selected.data(),
                        selected.indices.as_slice(),
                        selected.read_bytes,
                    )
                };
                let read_ns = start.elapsed().as_nanos();
                let physical = disk::read_bytes() - disk_start;
                let compute = Instant::now();
                let buffers = [
                    BufferView::from_slice(&x),
                    data,
                    BufferView::from_slice(indices),
                ];
                let inputs = [0, 1, 2].map(|i| TensorBatch {
                    descriptor: types[i].clone(),
                    rows: 1,
                    is_constant: i == 1,
                    data: buffers[i],
                });
                session
                    .execute(&resolved, &inputs, &[], &mut out, 64 << 20)
                    .unwrap();
                let ns = read_ns + compute.elapsed().as_nanos();
                if trial == 0 {
                    let p = session.profile();
                    assert!(
                        p.len() == 1
                            && p[0].on_device
                            && p[0].selected
                            && p[0].shared_cpu_rows == 0,
                        "{p:?}"
                    );
                }
                assert!(actual == expected, "{mode} {unique} mismatch");
                let r = session.resources();
                assert_eq!(read, (count - hit) * B);
                assert!(cache.cached_bytes() <= CACHE);
                assert_eq!(r.uploaded_bytes, count * B + 4 * (x.len() + ids.len()));
                assert_eq!(r.downloaded_bytes, 4 * expected.len());
                if trial != 0 {
                    samples.push((
                        ns,
                        physical,
                        read,
                        r.uploaded_bytes,
                        r.downloaded_bytes,
                        memory::peak(Space::Host),
                        r.peak_bytes,
                        cache.cached_bytes(),
                    ));
                }
            }
            samples.sort_unstable();
            let (ns, _, read, up, down, host, peak, cached) = samples[3];
            samples.sort_by_key(|s| s.1);
            let physical = samples[3].1;
            println!(
                "blocks,{unique},{step},{mode},{ns},{read},{physical},{up},{down},{host},{peak},{cached}"
            );
        }
    }
}

#[path = "common/resident_weights.rs"]
mod resident;
