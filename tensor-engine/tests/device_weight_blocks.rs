//! Same resident IDs, vectors, immutable file and product for both policies.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]
#![allow(clippy::arc_with_non_send_sync)]
use std::{
    fs::{File, OpenOptions},
    io::Write,
    sync::Arc,
    time::Instant,
};
use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorDescriptor,
    memory::{self, Space},
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device as Full;
use tensor_engine_ir::Graph;
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device as Full;
use tensor_engine_runtime::{Device, DeviceSession, WeightBlocks, WeightFile};

const S: usize = 8;
const E: usize = 24;
const K: usize = 128;
const N: usize = 128;
const B: usize = 4 * K * N;
const CACHE: usize = S * B;
fn weight(id: usize, i: usize) -> f32 {
    (((i * 19 + id * 7 + i / 97) % 101) as f32 - 50.) / 64.
}
fn file() -> File {
    let path = std::env::temp_dir().join(format!("te-weights-{}", std::process::id()));
    let mut f = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    std::fs::remove_file(path).unwrap();
    for id in 0..E {
        let w: Vec<_> = (0..K * N).map(|i| weight(id, i)).collect();
        f.write_all(BufferView::from_slice(&w).as_slice().unwrap())
            .unwrap();
    }
    f.sync_all().unwrap();
    f
}
fn source(file: &File) -> WeightBlocks<WeightFile> {
    WeightBlocks::new(
        WeightFile::new(file.try_clone().unwrap(), 0),
        0,
        TensorDescriptor::new(DType::Float32, [E, K, N]),
        CACHE,
    )
    .unwrap()
}

trait Consumer: Device {
    fn product(
        &mut self,
        x: Arc<Self::Buffer>,
        bank: Arc<Self::Buffer>,
        indices: Arc<Self::Buffer>,
        rows: usize,
        slots: usize,
    ) -> (Arc<Self::Buffer>, usize);
}
impl Consumer for Full {
    fn product(
        &mut self,
        x: Arc<Self::Buffer>,
        bank: Arc<Self::Buffer>,
        indices: Arc<Self::Buffer>,
        rows: usize,
        slots: usize,
    ) -> (Arc<Self::Buffer>, usize) {
        let graph:Graph="(graph (per_row x Float32) (shared bank Float32) (per_row ids UInt32) (output (matmul x (gather bank ids 0))))".parse().unwrap();
        let types = [
            TensorDescriptor::new(DType::Float32, [rows, 1, 1, K]),
            TensorDescriptor::new(DType::Float32, [slots, K, N]),
            TensorDescriptor::new(DType::UInt32, [rows, 1]),
        ];
        let resolved = graph.resolve(&types).unwrap();
        let inputs = [0, 1, 2].map(|j| TensorBatch {
            descriptor: types[j].clone(),
            rows: 1,
            is_constant: j == 1,
            data: BufferView::from_bytes(&[]),
        });
        let mut session = DeviceSession::new(self);
        let mut outputs = session
            .execute_batch_resident(
                &resolved,
                &inputs,
                &[Some(x), Some(bank), Some(indices)],
                &[],
                1,
                64 << 20,
            )
            .unwrap();
        let stats = session.resources();
        assert_eq!((stats.uploaded_bytes, stats.downloaded_bytes), (0, 0));
        (outputs.pop().unwrap(), stats.peak_bytes)
    }
}
#[cfg(target_os = "linux")]
impl Consumer for tensor_engine_cuda::PascalDevice {
    fn product(
        &mut self,
        x: Arc<Self::Buffer>,
        bank: Arc<Self::Buffer>,
        indices: Arc<Self::Buffer>,
        rows: usize,
        slots: usize,
    ) -> (Arc<Self::Buffer>, usize) {
        let y = self
            .cached_product(&x, &bank, &indices, [rows, slots, K, N])
            .unwrap();
        (Arc::new(y), slots * B + 4 * (rows * (K + N + 1) + 1))
    }
}

fn cancellation<D: Device>(gpu: &mut D, f: &File) {
    use std::cell::Cell;
    use tensor_engine_core::TensorError;
    use tensor_engine_runtime::TileIo;
    struct Interrupt<'a>(WeightFile, &'a Cell<bool>);
    impl TileIo for Interrupt<'_> {
        fn read(&mut self, input: usize, offset: usize, dst: &mut [u8]) -> Result<(), TensorError> {
            self.0.read(input, offset, dst)?;
            self.1.set(true);
            Ok(())
        }
        fn write(&mut self, _: usize, _: usize, _: &[u8]) -> Result<(), TensorError> {
            unreachable!()
        }
        fn cancelled(&self) -> bool {
            self.1.get()
        }
    }
    let cancelled = Cell::new(false);
    let src = Interrupt(WeightFile::new(f.try_clone().unwrap(), 0), &cancelled);
    let ids = gpu.upload(BufferView::from_slice(&[2u32, 2])).unwrap();
    let mut cache = WeightBlocks::new(src, 0, TensorDescriptor::new(DType::Float32, [E, K, N]), B)
        .unwrap()
        .on_device(gpu, B)
        .unwrap();
    assert_eq!(
        cache.select(&ids, 2, B, 128).err().unwrap().code(),
        ErrorCode::Cancelled
    );
    assert_eq!((cache.cached_bytes(), cache.allocated_bytes()), (0, 0));
    cancelled.set(false);
    let retry = cache.select(&ids, 2, B, 128).unwrap();
    assert_eq!((retry.read_bytes, retry.weight_upload_bytes), (0, B));
    drop(retry);
    cache.clear().unwrap();
    assert_eq!(cache.allocated_bytes(), 0);
    println!("checks,cancel,retry,ok");
}

fn check<D: Device>(gpu: &mut D, f: &File) {
    let mut cache = source(f).on_device(gpu, 4 * B).unwrap();
    let ids = [4u32, 0, 7, 4];
    let resident = cache.device().upload(BufferView::from_slice(&ids)).unwrap();
    let miss = cache
        .device()
        .upload(BufferView::from_slice(&[9u32, 4, 5, 0]))
        .unwrap();
    let bad = cache
        .device()
        .upload(BufferView::from_slice(&[E as u32]))
        .unwrap();
    let too_many = cache
        .device()
        .upload(BufferView::from_slice(&[0u32, 1, 2, 3, 4]))
        .unwrap();
    assert_eq!(
        cache.select(&bad, 1, CACHE, 1024).err().unwrap().code(),
        ErrorCode::IndexOutOfRange
    );
    assert_eq!(
        cache
            .select(&too_many, 5, CACHE, 1024)
            .err()
            .unwrap()
            .code(),
        ErrorCode::ResourceExhausted
    );
    assert!(cache.select(&resident, 4, 3 * B - 1, 1024).is_err());
    assert!(cache.select(&resident, 4, CACHE, 87).is_err());
    assert_eq!(cache.allocated_bytes(), 0);
    let first = cache.select(&resident, 4, CACHE, 88).unwrap();
    assert_eq!(
        cache.select(&bad, 1, CACHE, 1024).err().unwrap().code(),
        ErrorCode::IndexOutOfRange
    );
    assert_eq!(
        cache
            .select(&too_many, 5, CACHE, 1024)
            .err()
            .unwrap()
            .code(),
        ErrorCode::ResourceExhausted
    );
    let second = cache.select(&resident, 4, 0, 88).unwrap();
    assert_eq!(
        (first.misses, second.hits, second.weight_upload_bytes),
        (3, 3, 0)
    );
    assert!(Arc::ptr_eq(&first.bank, &second.bank));
    assert!(cache.clear().is_err());
    drop(first);
    assert!(cache.select(&miss, 4, CACHE, 88).is_err());
    drop(second);
    let mixed = cache.select(&miss, 4, 2 * B, 88).unwrap();
    assert_eq!((mixed.hits, mixed.misses, mixed.evictions), (2, 2, 1));
    let mut slots = [0u32; 4];
    cache
        .device()
        .download_output(
            &mixed.indices,
            &mut MutableBufferView::from_slice(&mut slots),
        )
        .unwrap();
    let mut weights = vec![0f32; 4 * K * N];
    cache
        .device()
        .download_output(
            &mixed.bank,
            &mut MutableBufferView::from_slice(&mut weights),
        )
        .unwrap();
    for (slot, id) in slots.into_iter().zip([9, 4, 5, 0]) {
        for i in 0..K * N {
            assert_eq!(weights[slot as usize * K * N + i], weight(id, i));
        }
    }
    drop(mixed);
    cache.clear().unwrap();
    assert_eq!((cache.allocated_bytes(), cache.cached_bytes()), (0, 0));
    println!("checks,validation,overlap,eviction,clear,ok");
}

fn compare<D: Consumer>(mut gpu: D) {
    let f = file();
    check(&mut gpu, &f);
    cancellation(&mut gpu, &f);
    for rows in [32, 512, 2048] {
        let ids: Vec<_> = (0..rows).map(|i| (i * 5 % S) as u32).collect();
        let input = gpu.upload(BufferView::from_slice(&ids)).unwrap();
        let x: Vec<_> = (0..rows * K)
            .map(|i| (((i % (16 * K)) * 17 % 29) as f32 - 14.) / 16.)
            .collect();
        let features = Arc::new(gpu.upload(BufferView::from_slice(&x)).unwrap());
        let mut expected = vec![0f32; 16 * N];
        for (row, &id) in ids[..16].iter().enumerate() {
            for k in 0..K {
                for j in 0..N {
                    expected[row * N + j] += x[row * K + k] * weight(id as usize, k * N + j);
                }
            }
        }
        for (state, shift) in [
            ("cold", None),
            ("warm", Some(0)),
            ("half", Some(4)),
            ("replace", Some(8)),
        ] {
            let prime = shift.map(|offset| {
                let values: Vec<u32> = ids.iter().map(|&id| id + offset).collect();
                gpu.upload(BufferView::from_slice(&values)).unwrap()
            });
            for trial in 0..8 {
                for i in 0..2 {
                    let cached = (i + trial) % 2 == 1;
                    let mut host = source(&f);
                    let mut cache = source(&f).on_device(&mut gpu, CACHE).unwrap();
                    if let Some(p) = &prime {
                        if cached {
                            drop(cache.select(p, rows, CACHE, usize::MAX).unwrap());
                        } else {
                            drop(
                                host.select_resident(cache.device(), p, rows, CACHE, usize::MAX)
                                    .unwrap(),
                            );
                        }
                    }
                    let mut actual = vec![f32::NAN; rows * N];
                    memory::reset_peaks();
                    let start = Instant::now();
                    let (
                        bank,
                        ranks,
                        hits,
                        evictions,
                        read,
                        weight_up,
                        index_up,
                        index_down,
                        scratch,
                    ) = if cached {
                        let selected = cache.select(&input, rows, CACHE, usize::MAX).unwrap();
                        (
                            selected.bank,
                            selected.indices,
                            selected.hits,
                            selected.evictions,
                            selected.read_bytes,
                            selected.weight_upload_bytes,
                            selected.index_upload_bytes,
                            selected.index_download_bytes,
                            selected.index_device_bytes,
                        )
                    } else {
                        let selected = host
                            .select_resident(cache.device(), &input, rows, CACHE, usize::MAX)
                            .unwrap();
                        let buf = cache.device().upload(selected.data()).unwrap();
                        (
                            Arc::new(buf),
                            selected.indices,
                            0,
                            0,
                            selected.read_bytes,
                            CACHE,
                            0,
                            selected.index_download_bytes,
                            selected.index_device_bytes,
                        )
                    };
                    let (y, peak) = cache
                        .device()
                        .product(features.clone(), bank, ranks, rows, S);
                    cache
                        .device()
                        .download_output(&y, &mut MutableBufferView::from_slice(&mut actual))
                        .unwrap();
                    let ns = start.elapsed().as_nanos();
                    assert!(
                        actual
                            .chunks_exact(expected.len())
                            .all(|part| part == expected)
                    );
                    let want = shift.map_or(0, |v| S - v as usize);
                    assert_eq!(read, (S - want) * B);
                    assert_eq!(hits, if cached { want } else { 0 });
                    assert_eq!(weight_up, (S - hits) * B);
                    let live = (peak + rows * 4).max(
                        4 * rows * (1 + K)
                            + scratch
                            + if cached && prime.is_some() { CACHE } else { 0 },
                    );
                    if trial > 0 {
                        let path = if cached { "device" } else { "host" };
                        let host_peak = memory::peak(Space::Host);
                        println!(
                            "cache252,{rows},{state},{path},{trial},{ns},{read},{hits},{evictions},{weight_up},{index_up},{index_down},{},{host_peak},{live}",
                            rows * N * 4
                        );
                    }
                }
            }
        }
    }
}
#[test]
#[ignore = "requires a physical GPU"]
fn device_weights() {
    #[cfg(target_os = "macos")]
    compare(Full::new().unwrap().with_grouped_rows(true));
    #[cfg(target_os = "linux")]
    {
        let ctx = cudarc::driver::CudaContext::new(0).unwrap();
        println!("gpu,{}", ctx.name().unwrap());
        if ctx.compute_capability().unwrap() == (6, 1) {
            compare(tensor_engine_cuda::PascalDevice::new().unwrap());
        } else {
            compare(Full::new().unwrap().with_grouped_rows(true));
        }
    }
}

fn stream<D: Consumer>(mut gpu: D) {
    use tensor_engine_runtime::ResidentWeights;
    const STEPS: usize = 16;
    let f = file();
    for rows in [32, 512, 2048] {
        let x: Vec<_> = (0..rows * K)
            .map(|i| (((i % (16 * K)) * 17 % 29) as f32 - 14.) / 16.)
            .collect();
        let features = Arc::new(gpu.upload(BufferView::from_slice(&x)).unwrap());
        for (state, shift) in [("warm", 0), ("half", 4), ("replace", 8)] {
            let make = |off: usize| {
                (0..rows)
                    .map(|i| (off + i * 5 % S) as u32)
                    .collect::<Vec<_>>()
            };
            let mut third = make(shift * 2);
            if shift == 4 {
                for id in &mut third {
                    if *id < 12 {
                        *id -= 4;
                    }
                }
            }
            let ids = [make(0), third, make(shift)];
            let inputs = ids
                .each_ref()
                .map(|v| gpu.upload(BufferView::from_slice(v)).unwrap());
            let expected = ids.each_ref().map(|v| {
                let mut result = vec![0f32; 16 * N];
                for row in 0..16 {
                    for k in 0..K {
                        for j in 0..N {
                            result[row * N + j] +=
                                x[row * K + k] * weight(v[row] as usize, k * N + j);
                        }
                    }
                }
                result
            });
            for trial in 0..8 {
                for i in 0..2 {
                    let piped = (trial + i) % 2 == 1;
                    let mut cache = source(&f).on_device(&mut gpu, CACHE).unwrap();
                    drop(cache.select(&inputs[2], rows, CACHE, usize::MAX).unwrap());
                    let mut outputs = vec![vec![0f32; rows * N]; STEPS];
                    let mut step = 0;
                    let mut read = 0;
                    let mut uploaded = 0;
                    let mut index = 0;
                    let mut peak = 0;
                    let mut consume = |device: &mut D, sel: ResidentWeights<D::Buffer>| {
                        assert_eq!(sel.misses, shift);
                        read += sel.read_bytes;
                        uploaded += sel.weight_upload_bytes;
                        index += sel.index_upload_bytes + sel.index_download_bytes;
                        let (y, live) =
                            device.product(features.clone(), sel.bank, sel.indices, rows, S);
                        peak = peak
                            .max(live + rows * 4 * (3 + usize::from(piped && step + 1 < STEPS)));
                        device.download_output(
                            &y,
                            &mut MutableBufferView::from_slice(&mut outputs[step]),
                        )?;
                        step += 1;
                        Ok(())
                    };
                    let requests = (0..STEPS).map(|n| (&inputs[n % 3], rows));
                    memory::reset_peaks();
                    let start = Instant::now();
                    let (staging, overlap, host, lookup) = if piped {
                        let stats = cache
                            .pipeline(requests, CACHE, 4 * (2 * rows + 4 * S + 2), &mut consume)
                            .unwrap();
                        assert_eq!(stats.completed, STEPS);
                        (
                            stats.staging.as_nanos(),
                            stats.overlap.as_nanos(),
                            stats.host_peak_bytes,
                            stats.index_peak_bytes,
                        )
                    } else {
                        let mut lookup = 0;
                        for (input, n) in requests {
                            let selected = cache.select(input, n, CACHE, usize::MAX).unwrap();
                            lookup = lookup.max(selected.index_device_bytes);
                            consume(cache.device(), selected).unwrap();
                        }
                        (0, 0, memory::peak(Space::Host), lookup)
                    };
                    let ns = start.elapsed().as_nanos();
                    assert_eq!(step, STEPS);
                    assert_eq!(read, STEPS * shift * B);
                    assert_eq!(uploaded, read);
                    assert!(overlap <= staging);
                    for (j, actual) in outputs.iter().enumerate() {
                        assert!(
                            actual
                                .chunks_exact(expected[j % 3].len())
                                .all(|part| part == expected[j % 3])
                        );
                    }
                    peak = peak.max(CACHE + 4 * rows * (K + 3) + lookup);
                    if trial > 0 {
                        let path = if piped { "pipeline" } else { "serial" };
                        println!(
                            "stream253,{rows},{state},{path},{trial},{STEPS},{ns},{read},{uploaded},{index},{},{staging},{overlap},{host},{peak}",
                            STEPS * rows * N * 4
                        );
                    }
                }
            }
        }
    }
}
#[test]
#[ignore = "requires a physical GPU"]
fn pipeline_weights() {
    #[cfg(target_os = "macos")]
    stream(Full::new().unwrap().with_grouped_rows(true));
    #[cfg(target_os = "linux")]
    {
        let ctx = cudarc::driver::CudaContext::new(0).unwrap();
        println!("gpu,{}", ctx.name().unwrap());
        if ctx.compute_capability().unwrap() == (6, 1) {
            stream(tensor_engine_cuda::PascalDevice::new().unwrap());
        } else {
            stream(Full::new().unwrap().with_grouped_rows(true));
        }
    }
}

fn oversized<D: Consumer>(mut gpu: D) {
    use std::os::unix::fs::FileExt;
    use tensor_engine_runtime::PartitionBudget;
    const DISTINCT: usize = 17;
    const BLOCKS: usize = 1 << 24;
    let f = file();
    f.set_len(0).unwrap();
    f.set_len((BLOCKS * B) as u64).unwrap();
    let address = |v: usize| v * (BLOCKS - 1) / (DISTINCT - 1);
    for id in 0..DISTINCT {
        let data: Vec<_> = (0..K * N).map(|i| weight(id, i)).collect();
        f.write_all_at(
            BufferView::from_slice(&data).as_slice().unwrap(),
            (address(id) * B) as u64,
        )
        .unwrap();
    }
    f.sync_all().unwrap();
    let source = || {
        WeightBlocks::new(
            WeightFile::new(f.try_clone().unwrap(), 0),
            0,
            TensorDescriptor::new(DType::Float32, [BLOCKS, K, N]),
            0,
        )
        .unwrap()
    };
    for rows in [97, 513] {
        let x: Vec<_> = (0..rows * K)
            .map(|i| (((i * 17 + i / K) % 127) as f32 - 63.) / 64.)
            .collect();
        let order: Vec<_> = (0..rows)
            .map(|i| {
                if i >= DISTINCT && i % 3 == 0 {
                    16
                } else {
                    i * 7 % DISTINCT
                }
            })
            .collect();
        let ids: Vec<_> = order.iter().map(|&id| address(id) as u32).collect();
        let mut expected = vec![0f32; rows * N];
        for (r, &id) in order.iter().enumerate() {
            for k in 0..K {
                for j in 0..N {
                    expected[r * N + j] += x[r * K + k] * weight(id, k * N + j);
                }
            }
        }
        for slots in [1, 4, 9, DISTINCT] {
            let budget = slots * B;
            let mut samples = vec![];
            for path in ["partition", "chunks"] {
                let step = if path == "partition" || slots == DISTINCT {
                    rows
                } else {
                    slots
                };
                let chunks: Vec<_> = (0..rows)
                    .step_by(step)
                    .map(|start| {
                        let end = (start + step).min(rows);
                        let features = Arc::new(
                            gpu.upload(BufferView::from_slice(&x[start * K..end * K]))
                                .unwrap(),
                        );
                        let input = gpu
                            .upload(BufferView::from_slice(&ids[start..end]))
                            .unwrap();
                        (features, input, start, end)
                    })
                    .collect();
                if path == "partition" && slots < DISTINCT {
                    let mut cache = source().on_device(&mut gpu, budget).unwrap();
                    assert_eq!(
                        cache
                            .select(&chunks[0].1, rows, budget, usize::MAX)
                            .err()
                            .unwrap()
                            .code(),
                        ErrorCode::ResourceExhausted
                    );
                }
                for trial in 0..6 {
                    let mut weights = source();
                    let mut output = vec![0f32; rows * N];
                    let mut peak = 0;
                    let mut read = 0;
                    let mut up = 0;
                    let mut down = 0;
                    memory::reset_peaks();
                    let start_time = Instant::now();
                    let parts = if path == "partition" {
                        let (x, input, _, _) = &chunks[0];
                        let (out, stats) = weights
                            .partition_resident(
                                &mut gpu,
                                x.clone(),
                                input,
                                rows,
                                N * 4,
                                PartitionBudget {
                                    device_weights: budget,
                                    host_staging: budget,
                                    device_workspace: rows * (K + N + 8) * 4,
                                },
                                |gpu, part| {
                                    let (y, _) = gpu.product(
                                        part.features,
                                        part.bank,
                                        part.indices,
                                        part.rows,
                                        part.descriptor.shape[0],
                                    );
                                    Ok(y)
                                },
                            )
                            .unwrap();
                        gpu.download_output(&out, &mut MutableBufferView::from_slice(&mut output))
                            .unwrap();
                        read = stats.read_bytes;
                        up = stats.weight_upload_bytes;
                        down = stats.index_download_bytes;
                        peak = stats.device_peak_bytes + 4;
                        assert_eq!(stats.partitions, DISTINCT.div_ceil(slots));
                        assert_eq!(stats.distinct, DISTINCT);
                        assert_eq!(up, DISTINCT * B);
                        stats.partitions
                    } else {
                        let mut cache = weights.on_device(&mut gpu, budget).unwrap();
                        let inputs = 4 * rows * (K + 1);
                        for (features, input, start, end) in &chunks {
                            let n = end - start;
                            let prior = cache.allocated_bytes();
                            let sel = cache.select(input, n, budget, usize::MAX).unwrap();
                            peak = peak.max(inputs + prior + sel.index_device_bytes);
                            read += sel.read_bytes;
                            up += sel.weight_upload_bytes + sel.index_upload_bytes;
                            down += sel.index_download_bytes;
                            let (y, live) = cache.device().product(
                                features.clone(),
                                sel.bank,
                                sel.indices,
                                n,
                                slots,
                            );
                            peak = peak.max(inputs + live - 4 * n * K);
                            cache
                                .device()
                                .download_output(
                                    &y,
                                    &mut MutableBufferView::from_slice(
                                        &mut output[start * N..end * N],
                                    ),
                                )
                                .unwrap();
                        }
                        chunks.len()
                    };
                    let ns = start_time.elapsed().as_nanos();
                    let host = memory::peak(Space::Host);
                    assert_eq!(output, expected);
                    if trial > 0 {
                        samples.push(format!("partition254,{rows},{slots},{path},{trial},{parts},{ns},{read},{up},{},{host},{peak}",down+rows*N*4));
                    }
                }
            }
            for line in samples {
                println!("{line}")
            }
        }
    }
}
#[test]
#[ignore = "requires a physical GPU"]
fn partition_weights() {
    #[cfg(target_os = "macos")]
    oversized(Full::new().unwrap().with_grouped_rows(true));
    #[cfg(target_os = "linux")]
    {
        let ctx = cudarc::driver::CudaContext::new(0).unwrap();
        println!("gpu,{}", ctx.name().unwrap());
        if ctx.compute_capability().unwrap() == (6, 1) {
            oversized(tensor_engine_cuda::PascalDevice::new().unwrap());
        } else {
            oversized(Full::new().unwrap().with_grouped_rows(true));
        }
    }
}
