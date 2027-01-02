//! Exercise the storage boundary independently of any accelerator.
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use tensor_engine_core::{DType, ErrorCode, TensorDescriptor, TensorError};
use tensor_engine_runtime::{TileIo, WeightBlocks};

#[derive(Default)]
struct Trace {
    reads: RefCell<Vec<(usize, usize)>>,
    fail_at: Cell<Option<usize>>,
    cancel_after_read: Cell<bool>,
    cancelled: Cell<bool>,
}

struct Source(Rc<Trace>);

impl TileIo for Source {
    fn read(&mut self, input: usize, offset: usize, dst: &mut [u8]) -> Result<(), TensorError> {
        assert_eq!(input, 7);
        assert!(offset + dst.len() <= 24);
        self.0.reads.borrow_mut().push((offset, dst.len()));
        if self.0.fail_at.get() == Some(offset) {
            dst[0] = 255;
            return Err(TensorError::new(ErrorCode::InvalidBuffer, "short read"));
        }
        for (i, v) in dst.iter_mut().enumerate() {
            *v = (offset + i) as u8;
        }
        if self.0.cancel_after_read.replace(false) {
            self.0.cancelled.set(true);
        }
        Ok(())
    }

    fn cancelled(&self) -> bool {
        self.0.cancelled.get()
    }

    fn write(&mut self, _: usize, _: usize, _: &[u8]) -> Result<(), TensorError> {
        panic!("immutable weight source")
    }
}

fn bank(cache_bytes: usize) -> (WeightBlocks<Source>, Rc<Trace>) {
    let trace = Rc::new(Trace::default());
    let descriptor = TensorDescriptor::new(DType::UInt8, [8, 1, 3]);
    let bank = WeightBlocks::new(Source(trace.clone()), 7, descriptor, cache_bytes).unwrap();
    (bank, trace)
}

#[test]
fn compact_odd_sized_blocks_preserve_order_and_duplicates_without_caching() {
    let (mut bank, trace) = bank(0);
    for _ in 0..2 {
        let batch = bank.select(&[7, 2, 7, 0, 2], 9).unwrap();
        assert_eq!(batch.indices, [2, 1, 2, 0, 1]);
        assert_eq!(
            batch.descriptor,
            TensorDescriptor::new(DType::UInt8, [3, 1, 3])
        );
        assert_eq!(
            batch.data().as_slice::<u8>().unwrap(),
            &[0, 1, 2, 6, 7, 8, 21, 22, 23]
        );
        assert_eq!(
            (batch.read_bytes, batch.hits, bank.cached_bytes()),
            (9, 0, 0)
        );
        assert_eq!(trace.reads.take(), [(0, 3), (6, 3), (21, 3)]);
    }
}

#[test]
fn reject_invalid_requests_before_io() {
    let (mut bank, trace) = bank(6);
    for bad in [8, u32::MAX] {
        let err = bank.select(&[0, 5, bad], 9).err().unwrap();
        assert_eq!(err.code(), ErrorCode::IndexOutOfRange);
    }
    let err = bank.select(&[0, 0, 5], 5).err().unwrap();
    assert_eq!(err.code(), ErrorCode::ResourceExhausted);
    assert!(trace.reads.borrow().is_empty());
    assert_eq!(bank.cached_bytes(), 0);
}

#[test]
fn unique_hits_refresh_lru_and_clear_releases_storage() {
    let (mut bank, trace) = bank(7);
    bank.select(&[0, 3], 6).unwrap();
    let repeat = bank.select(&[0, 0], 3).unwrap();
    assert_eq!((repeat.hits, repeat.read_bytes), (1, 0));
    bank.select(&[7], 3).unwrap();
    assert_eq!(bank.cached_bytes(), 6);
    assert_eq!(bank.select(&[0], 3).unwrap().hits, 1);
    assert_eq!(bank.select(&[3], 3).unwrap().hits, 0);
    assert_eq!(trace.reads.take(), [(0, 3), (9, 3), (21, 3), (9, 3)]);
    bank.clear();
    assert_eq!(bank.cached_bytes(), 0);
    assert_eq!(bank.select(&[3], 3).unwrap().read_bytes, 3);
}

#[test]
fn repeated_short_reads_never_cache_a_partial_block() {
    let (mut bank, trace) = bank(6);
    trace.fail_at.set(Some(15));
    for _ in 0..3 {
        let err = bank.select(&[1, 5], 6).err().unwrap();
        assert_eq!(err.code(), ErrorCode::InvalidBuffer);
        assert_eq!(bank.cached_bytes(), 3);
    }
    trace.fail_at.set(None);
    let batch = bank.select(&[5, 1, 5], 6).unwrap();
    assert_eq!(
        batch.data().as_slice::<u8>().unwrap(),
        &[3, 4, 5, 15, 16, 17]
    );
    assert_eq!(
        (batch.hits, batch.read_bytes, bank.cached_bytes()),
        (1, 3, 6)
    );
    assert_eq!(
        trace.reads.take(),
        [(3, 3), (15, 3), (15, 3), (15, 3), (15, 3)]
    );
}

#[test]
fn cancel_between_disjoint_reads_and_retry() {
    let (mut bank, trace) = bank(6);
    trace.cancel_after_read.set(true);
    let err = bank.select(&[1, 5], 6).err().unwrap();
    assert_eq!(err.code(), ErrorCode::Cancelled);
    assert_eq!(trace.reads.take(), [(3, 3)]);
    assert!(bank.cached_bytes() <= 3);
    trace.cancelled.set(false);
    let batch = bank.select(&[1, 5], 6).unwrap();
    assert_eq!(
        batch.data().as_slice::<u8>().unwrap(),
        &[3, 4, 5, 15, 16, 17]
    );
    assert_eq!(bank.cached_bytes(), 6);
    trace.cancelled.set(true);
    let err = bank.select(&[1, 5], 6).err().unwrap();
    assert_eq!(err.code(), ErrorCode::Cancelled);
}

#[test]
fn coalesce_adjacent_misses_without_reading_gaps_or_cached_blocks() {
    let (mut bank, trace) = bank(6);
    bank.select(&[2, 5], 6).unwrap();
    trace.reads.take();
    let b = bank.select(&[6, 2, 1, 5, 0, 6], 15).unwrap();
    assert_eq!(b.indices, [4, 2, 1, 3, 0, 4]);
    assert_eq!(
        b.data().as_slice::<u8>().unwrap(),
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 18, 19, 20]
    );
    assert_eq!(trace.reads.take(), [(0, 6), (18, 3)]);
    assert_eq!((b.hits, b.read_bytes, bank.cached_bytes()), (2, 9, 6));
}

#[test]
fn compact_bank_and_remapped_ids_work_in_a_cpu_graph() {
    use tensor_engine_core::{BufferView, MutableBufferView, TensorBatch, TensorBatchOutput};
    use tensor_engine_ir::Graph;
    use tensor_engine_runtime::execute;

    let (mut bank, _) = bank(3);
    let selected = bank.select(&[4, 1, 4], 6).unwrap();
    let types = [
        selected.descriptor.clone(),
        TensorDescriptor::new(DType::UInt32, [3]),
    ];
    let graph: Graph = "(graph (shared w UInt8) (per_row ids UInt32) (output (gather w ids 0)))"
        .parse()
        .unwrap();
    let g = graph.resolve(&types).unwrap();
    let data = [selected.data(), BufferView::from_slice(&selected.indices)];
    let inputs = [0, 1].map(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows: 1,
        is_constant: i == 0,
        data: data[i],
    });
    let mut y = [0u8; 9];
    let mut output = [TensorBatchOutput {
        descriptor: g.output_descriptors()[0].clone(),
        rows: 1,
        data: MutableBufferView::from_slice(&mut y),
    }];
    execute(&g, &inputs, &mut output).unwrap();
    assert_eq!(y, [12, 13, 14, 3, 4, 5, 12, 13, 14]);
}

#[test]
fn reject_a_packed_block_split_across_axis_zero() {
    use tensor_engine_core::Encoding;
    let descriptor = TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [32, 8]);
    let err = WeightBlocks::new(Source(Rc::default()), 7, descriptor, 0)
        .err()
        .unwrap();
    assert_eq!(err.code(), ErrorCode::ShapeMismatch);
}

// A device that exposes only the distinct list. Any attempt to download the
// per-position IDs or upload a host permutation fails this test.
struct Routes {
    unique: Vec<u32>,
    flushes: usize,
}
impl tensor_engine_runtime::Device for Routes {
    type Buffer = Vec<u32>;
    fn flush_region(&mut self) -> Result<(), TensorError> {
        self.flushes += 1;
        Ok(())
    }
    fn compact_indices(
        &mut self,
        ids: &Self::Buffer,
        count: usize,
        blocks: usize,
    ) -> Result<(Vec<u32>, Self::Buffer), TensorError> {
        assert!(self.flushes > 0);
        assert_eq!((ids.len(), count, blocks), (4, 4, 8));
        Ok((self.unique.clone(), vec![1, 0, 1, 2]))
    }
    fn workspace(&self, _: &tensor_engine_runtime::DeviceOp<'_>) -> Option<usize> {
        None
    }
    fn selection_bytes(&self, b: &Vec<u32>) -> Option<usize> {
        Some(b.len() * 4)
    }
    fn weight_bank(&mut self, len: usize) -> Result<Vec<u32>, TensorError> {
        Ok(vec![0; len / 4])
    }
    fn write_blocks(
        &mut self,
        bank: &mut Vec<u32>,
        offset: usize,
        data: BufferView<'_>,
    ) -> Result<(), TensorError> {
        let v = self.upload(data)?;
        bank[offset / 3..offset / 3 + v.len()].copy_from_slice(&v);
        Ok(())
    }
    fn upload(&mut self, data: BufferView<'_>) -> Result<Vec<u32>, TensorError> {
        // Each mock block contains three bytes. Model one weight by its first byte.
        Ok(data
            .as_slice::<u8>()?
            .chunks(3)
            .map(|v| u32::from(v[0]))
            .collect())
    }
    fn pack_rows(
        &mut self,
        x: &Vec<u32>,
        ranks: &Vec<u32>,
        rows: usize,
        range: std::ops::Range<u32>,
    ) -> Result<(usize, Vec<u32>, Vec<u32>, Vec<u32>), TensorError> {
        let mut values = vec![];
        let mut indices = vec![];
        let mut positions = vec![];
        for i in (0..rows).rev() {
            if range.contains(&ranks[i]) {
                values.push(x[i]);
                indices.push(ranks[i] - range.start);
                positions.push(i as u32);
            }
        }
        Ok((values.len(), values, indices, positions))
    }
    fn scatter_rows(
        &mut self,
        out: &mut Vec<u32>,
        pos: &Vec<u32>,
        values: &Vec<u32>,
        n: usize,
    ) -> Result<(), TensorError> {
        for i in 0..n {
            out[pos[i] as usize] = values[i];
        }
        Ok(())
    }
    fn download(&mut self, _: &Self::Buffer, _: &mut [u8]) -> Result<(), TensorError> {
        unreachable!()
    }
    fn compute(
        &mut self,
        _: &tensor_engine_runtime::DeviceOp<'_>,
        _: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError> {
        unreachable!()
    }
}

#[test]
fn resident_selection_only_reads_validated_distinct_misses() {
    let (mut bank, trace) = bank(9);
    let mut device = Routes {
        unique: vec![0, 2, 3],
        flushes: 0,
    };
    let ids = vec![2, 0, 2, 3];
    for (stage, workspace) in [(9, 35), (8, 36)] {
        assert_eq!(
            bank.select_resident(&mut device, &ids, 4, stage, workspace)
                .unwrap_err()
                .code(),
            ErrorCode::ResourceExhausted
        );
    }
    assert_eq!(device.flushes, 1);
    for invalid in [
        vec![],
        vec![1, 1],
        vec![0, 8],
        vec![2, 0],
        vec![0, 1, 2, 3, 4],
    ] {
        device.unique = invalid;
        assert_eq!(
            bank.select_resident(&mut device, &ids, 4, 9, 36)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidBuffer
        );
    }
    assert!(trace.reads.take().is_empty());
    device.unique = vec![0, 2, 3];
    trace.cancel_after_read.set(true);
    assert_eq!(
        bank.select_resident(&mut device, &ids, 4, 9, 36)
            .unwrap_err()
            .code(),
        ErrorCode::Cancelled
    );
    assert_eq!(trace.reads.take(), [(0, 3)]);
    trace.cancelled.set(false);
    let batch = bank.select_resident(&mut device, &ids, 4, 9, 36).unwrap();
    assert_eq!(trace.reads.take(), [(6, 6)]);
    assert_eq!((batch.hits, batch.read_bytes), (1, 6));
    assert_eq!(
        (batch.index_download_bytes, batch.index_device_bytes),
        (16, 36)
    );
    assert_eq!(*batch.indices, [1, 0, 1, 2]);
    assert_eq!(
        batch.data().as_slice::<u8>().unwrap(),
        &[0, 1, 2, 6, 7, 8, 9, 10, 11]
    );
    assert_eq!(bank.select(&ids, 9).unwrap().hits, 3);
}

// Simulate a backend that can fail after writing a prefix into a victim.
#[derive(Default)]
struct FaultDevice(bool);
use tensor_engine_core::BufferView;
use tensor_engine_runtime::{Device, DeviceOp};
impl Device for FaultDevice {
    type Buffer = Vec<u8>;
    fn workspace(&self, _: &DeviceOp<'_>) -> Option<usize> {
        None
    }
    fn compute(
        &mut self,
        _: &DeviceOp<'_>,
        _: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError> {
        unreachable!()
    }
    fn download(&mut self, _: &Self::Buffer, _: &mut [u8]) -> Result<(), TensorError> {
        unreachable!()
    }
    fn upload(&mut self, src: BufferView<'_>) -> Result<Self::Buffer, TensorError> {
        Ok(src.as_slice::<u8>()?.to_vec())
    }
    fn compact_indices(
        &mut self,
        _: &Self::Buffer,
        count: usize,
        _: usize,
    ) -> Result<(Vec<u32>, Self::Buffer), TensorError> {
        assert_eq!(count, 2);
        Ok((vec![0, 1], vec![0, 1]))
    }
    fn lookup_blocks(
        &mut self,
        ids: &Self::Buffer,
        _: usize,
        _: usize,
        slots: &[u32],
        hand: usize,
    ) -> Result<(Vec<(u32, u32)>, usize, Self::Buffer), TensorError> {
        let id = ids[0] as u32;
        if let Some(i) = slots.iter().position(|&v| v == id) {
            Ok((vec![], 1, vec![i as u8]))
        } else {
            Ok((vec![(id, hand as u32)], 1, vec![hand as u8]))
        }
    }
    fn write_blocks(
        &mut self,
        dst: &mut Self::Buffer,
        offset: usize,
        src: BufferView<'_>,
    ) -> Result<(), TensorError> {
        let bytes = src.as_slice::<u8>()?;
        if self.0 {
            dst[offset] = bytes[0];
            return Err(TensorError::new(ErrorCode::InvalidBuffer, "partial copy"));
        }
        dst[offset..offset + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
}

#[test]
fn partial_copy_invalidates_only_the_victim() {
    let (weights, trace) = bank(9);
    let mut gpu = FaultDevice::default();
    let mut cache = weights.on_device(&mut gpu, 7).unwrap();
    let initial = vec![0, 1];
    trace.cancel_after_read.set(true);
    assert!(cache.select(&initial, 2, 6, 48).is_err());
    assert_eq!(cache.allocated_bytes(), 0);
    trace.cancelled.set(false);
    let reader = cache.select(&initial, 2, 6, 48).unwrap();
    assert_eq!(cache.allocated_bytes(), 6);
    assert!(cache.select(&vec![2], 1, 3, 48).is_err());
    assert!(cache.clear().is_err());
    drop(reader);
    cache.device().0 = true;
    assert!(cache.select(&vec![2], 1, 3, 48).is_err());
    assert_eq!(cache.cached_bytes(), 3);
    assert_eq!(cache.select(&vec![1], 1, 0, 48).unwrap().hits, 1);
    cache.device().0 = false;
    let retry = cache.select(&vec![0], 1, 3, 48).unwrap();
    assert_eq!(retry.misses, 1);
    assert_eq!(retry.bank.as_slice(), [0, 1, 2, 3, 4, 5]);
    drop(retry);
    cache.clear().unwrap();
    assert_eq!(cache.allocated_bytes(), 0);
}

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::Duration;

struct AsyncSource {
    reads: mpsc::Sender<usize>,
    short: Arc<AtomicBool>,
    cancelled: Arc<AtomicBool>,
}
impl TileIo for AsyncSource {
    fn read(&mut self, _: usize, offset: usize, dst: &mut [u8]) -> Result<(), TensorError> {
        self.reads.send(offset).unwrap();
        if offset == 6 && self.short.swap(false, Ordering::SeqCst) {
            dst[0] = 255;
            return Err(TensorError::new(ErrorCode::InvalidBuffer, "short read"));
        }
        for (i, v) in dst.iter_mut().enumerate() {
            *v = (offset + i) as u8;
        }
        Ok(())
    }
    fn write(&mut self, _: usize, _: usize, _: &[u8]) -> Result<(), TensorError> {
        unreachable!()
    }
    fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}
fn pipeline_bank() -> (
    WeightBlocks<AsyncSource>,
    mpsc::Receiver<usize>,
    Arc<AtomicBool>,
    Arc<AtomicBool>,
) {
    let (reads, rx) = mpsc::channel();
    let short = Arc::new(AtomicBool::new(false));
    let cancelled = Arc::new(AtomicBool::new(false));
    let source = AsyncSource {
        reads,
        short: short.clone(),
        cancelled: cancelled.clone(),
    };
    (
        WeightBlocks::new(source, 0, TensorDescriptor::new(DType::UInt8, [8, 1, 3]), 6).unwrap(),
        rx,
        short,
        cancelled,
    )
}

#[test]
fn pipeline_prefetches_only_one_request_and_preserves_order() {
    let (weights, rx, _, _) = pipeline_bank();
    let mut gpu = FaultDevice::default();
    let mut cache = weights.on_device(&mut gpu, 6).unwrap();
    let inputs = [vec![0, 1], vec![2], vec![3]];
    let mut seen = vec![];
    let stats = cache
        .pipeline(
            inputs.iter().map(|x| (x, x.len())),
            6,
            52,
            |_, selection| {
                let slot = selection.indices[0] as usize;
                let value = selection.bank[slot * 3];
                if seen.is_empty() {
                    assert_eq!(rx.recv().unwrap(), 0);
                }
                if seen.len() < 2 {
                    // The next read must progress even with the consumer blocked.
                    assert_eq!(
                        rx.recv_timeout(Duration::from_secs(3)).unwrap(),
                        6 + seen.len() * 3
                    );
                    assert!(rx.try_recv().is_err());
                    assert_eq!(selection.bank[slot * 3], value);
                }
                seen.push(value);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(seen, [0, 6, 9]);
    assert_eq!(stats.completed, 3);
    assert_eq!(stats.host_peak_bytes, 12);
    assert!(stats.overlap <= stats.staging);
    cache.clear().unwrap();
}

#[test]
fn pipeline_joins_on_error_and_never_publishes_a_failed_fill() {
    for mode in 0..4 {
        let (weights, _rx, short, cancel) = pipeline_bank();
        let mut gpu = FaultDevice::default();
        let mut cache = weights.on_device(&mut gpu, 6).unwrap();
        let initial = vec![0, 1];
        let miss = vec![2];
        short.store(mode == 0, Ordering::SeqCst);
        let mut delivered = 0;
        let err = cache
            .pipeline(
                [(&initial, 2), (&miss, 1)],
                6,
                if mode == 3 { 48 } else { 52 },
                |_, _| {
                    delivered += 1;
                    if mode == 1 {
                        cancel.store(true, Ordering::SeqCst);
                    }
                    if mode == 2 {
                        return Err(TensorError::new(ErrorCode::InvalidBuffer, "product failed"));
                    }
                    Ok(())
                },
            )
            .unwrap_err();
        assert_eq!(delivered, 1);
        assert_eq!(
            err.code(),
            match mode {
                1 => ErrorCode::Cancelled,
                3 => ErrorCode::ResourceExhausted,
                _ => ErrorCode::InvalidBuffer,
            }
        );
        cancel.store(false, Ordering::SeqCst);
        assert_eq!(cache.select(&vec![0], 1, 0, 48).unwrap().hits, 1);
        let retry = cache.select(&miss, 1, 3, 48).unwrap();
        assert_eq!(retry.misses, 1);
        assert_eq!(&retry.bank[..3], [6, 7, 8]);
        drop(retry);
        cache.clear().unwrap();
    }
}

#[test]
fn pipeline_cannot_patch_a_bank_retained_by_the_consumer() {
    let (weights, _reads, _, _) = pipeline_bank();
    let mut gpu = FaultDevice::default();
    let mut cache = weights.on_device(&mut gpu, 6).unwrap();
    let initial = vec![0, 1];
    let miss = vec![2];
    let mut retained = None;
    let err = cache
        .pipeline([(&initial, 2), (&miss, 1)], 6, 52, |_, selection| {
            retained = Some(selection.bank);
            Ok(())
        })
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::ResourceExhausted);
    assert_eq!(retained.as_deref().unwrap().as_slice(), [0, 1, 2, 3, 4, 5]);
    assert!(cache.clear().is_err());
    drop(retained);
    let retry = cache.select(&miss, 1, 3, 48).unwrap();
    assert_eq!((retry.misses, retry.read_bytes), (1, 0));
    assert_eq!(&retry.bank[..3], [6, 7, 8]);
}

#[test]
fn partition_checks_budgets_errors_and_order_before_publishing() {
    use tensor_engine_runtime::{PartitionBudget, WeightPartition};
    let mut gpu = Routes {
        unique: vec![0, 2, 3],
        flushes: 0,
    };
    let (mut weights, trace) = bank(9);
    let ids = vec![2, 0, 2, 3];
    let x = Arc::new(vec![10, 20, 30, 40]);
    let budget = PartitionBudget {
        device_weights: 6,
        host_staging: 6,
        device_workspace: 72,
    };
    let product = |_: &mut Routes, p: WeightPartition<Vec<u32>>| {
        Ok(Arc::new(
            p.features
                .iter()
                .zip(p.indices.iter())
                .map(|(&a, &b)| a + p.bank[b as usize])
                .collect::<Vec<_>>(),
        ))
    };
    for small in [
        PartitionBudget {
            device_weights: 2,
            ..budget
        },
        PartitionBudget {
            host_staging: 2,
            ..budget
        },
        PartitionBudget {
            device_workspace: 71,
            ..budget
        },
    ] {
        let err = weights
            .partition_resident(&mut gpu, x.clone(), &ids, 4, 4, small, product)
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ResourceExhausted);
    }
    assert!(trace.reads.borrow().is_empty());
    let failed = weights
        .partition_resident(&mut gpu, x.clone(), &ids, 4, 4, budget, |_, _| {
            Ok(Arc::new(vec![]))
        })
        .unwrap_err();
    assert_eq!(failed.code(), ErrorCode::InvalidBuffer);
    let mut pinned = None;
    let failed = weights
        .partition_resident(&mut gpu, x.clone(), &ids, 4, 4, budget, |gpu, p| {
            pinned = Some(p.bank.clone());
            product(gpu, p)
        })
        .unwrap_err();
    assert_eq!(failed.code(), ErrorCode::ResourceExhausted);
    drop(pinned);
    trace.fail_at.set(Some(9));
    assert!(
        weights
            .partition_resident(&mut gpu, x.clone(), &ids, 4, 4, budget, product)
            .is_err()
    );
    trace.fail_at.set(None);
    let err = weights
        .partition_resident(&mut gpu, x.clone(), &ids, 4, 4, budget, |gpu, p| {
            trace.cancelled.set(true);
            product(gpu, p)
        })
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::Cancelled);
    trace.cancelled.set(false);
    for slots in [1, 2, 3] {
        let b = PartitionBudget {
            device_weights: 3 * slots,
            host_staging: 9,
            ..budget
        };
        let (out, stats) = weights
            .partition_resident(&mut gpu, x.clone(), &ids, 4, 4, b, product)
            .unwrap();
        assert_eq!(*out, [16, 20, 36, 49]);
        assert_eq!(stats.partitions, 3usize.div_ceil(slots));
        assert_eq!(stats.weight_upload_bytes, 9);
        assert!(stats.workspace_peak_bytes <= budget.device_workspace);
    }
}

#[test]
fn traffic_matches_exhaustive_fixed_policy_execution() {
    use tensor_engine_runtime::{TrafficCosts, TrafficPolicy::*};
    let mut cases = 0;
    let mut winners = vec![];
    for a in 0..6 {
        for b in a + 1..7 {
            for c in b + 1..8 {
                let keys = [a, b, c];
                let ids = Arc::new(vec![b, a, b, c]);
                for mask in 0..8 {
                    for slots in [1, 2, 3, 8] {
                        for (start, regen) in [(4, 2), (4, 80), (100, 500)] {
                            let costs = TrafficCosts {
                                read_start_ns: start,
                                read_block_ns: 5,
                                upload_start_ns: 3,
                                upload_block_ns: 2,
                                lookup_ns: 7,
                                compact_ns: 10,
                                extra_partition_ns: 11,
                                generate_block_ns: regen,
                            };
                            let mut best = u128::MAX;
                            for policy in [Selected, Retain, Full, Regenerate, Auto] {
                                let (mut source, trace) = bank(24);
                                for (i, &id) in keys.iter().enumerate() {
                                    if mask & (1 << i) != 0 {
                                        source.select(&[id], 3).unwrap();
                                    }
                                }
                                trace.reads.take();
                                let mut gpu = Routes {
                                    unique: keys.to_vec(),
                                    flushes: 0,
                                };
                                let mut cache = source.on_device(&mut gpu, slots * 3).unwrap();
                                let mut rebuild = |id: u32, data: &mut [u8]| {
                                    data.fill((id * 3) as u8);
                                    Ok(())
                                };
                                let result = cache.execute_traffic(
                                    Arc::new(vec![10, 20, 30, 40]),
                                    ids.clone(),
                                    4,
                                    4,
                                    slots * 3,
                                    256,
                                    policy,
                                    costs,
                                    Some(&mut rebuild),
                                    |_, p| {
                                        Ok(Arc::new(
                                            p.features
                                                .iter()
                                                .zip(p.indices.iter())
                                                .map(|(&x, &i)| x + p.bank[i as usize])
                                                .collect(),
                                        ))
                                    },
                                );
                                if (policy == Full && slots < 8) || (policy == Retain && slots < 3)
                                {
                                    assert_eq!(
                                        result.unwrap_err().code(),
                                        ErrorCode::ResourceExhausted
                                    );
                                    continue;
                                }
                                let (out, stats) = result.unwrap();
                                assert_eq!(*out, [10 + b * 3, 20 + a * 3, 30 + b * 3, 40 + c * 3]);
                                // Price actual read spans independently of the planner's predictions.
                                let spans = trace.reads.take();
                                let calls = stats.execution.partitions as u64;
                                let observed = spans.len() as u64 * start
                                    + spans.iter().map(|r| r.1 / 3).sum::<usize>() as u64 * 5
                                    + (stats.execution.weight_upload_bytes / 3) as u64 * 2
                                    + 3 * calls
                                    + (calls - 1) * 11
                                    + stats.regenerated as u64 * regen;
                                assert_eq!(stats.estimated_ns, observed as u128);
                                if policy == Auto {
                                    assert_eq!(stats.estimated_ns, best);
                                    if !winners.contains(&stats.policy) {
                                        winners.push(stats.policy);
                                    }
                                    cases += 1;
                                } else {
                                    best = best.min(observed as u128);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(cases, 5376);
    assert_eq!(winners.len(), 4);
}
