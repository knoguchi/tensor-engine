//! Device-to-device expert dispatch across CUDA primary contexts. Only the
//! coordinator owns attention, routers, residuals and sequence state.
use super::*;
use std::ops::Range;

/// Logical device allocations and host transfer payloads since creation.
/// Transfers exclude weight initialization, include coordinator staging.
#[derive(Default, Clone, Copy, Debug)]
pub struct ExpertRankStats {
    pub ordinal: usize,
    pub expert_bytes: usize,
    pub shared_bytes: usize,
    pub workspace_bytes: usize,
    pub routes: u64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    /// Logical payloads for this rank, including local device copies.
    pub input_bytes: u64,
    pub output_bytes: u64,
}

pub(super) fn expert(name: &str) -> bool {
    [
        ".ffn_gate_exps.weight",
        ".ffn_up_exps.weight",
        ".ffn_down_exps.weight",
    ]
    .iter()
    .any(|suffix| name.ends_with(suffix))
}

fn partition(n: usize, rank: usize, count: usize) -> Range<usize> {
    (rank * n).div_ceil(count)..((rank + 1) * n).div_ceil(count)
}

// Q8_0 stores all codes first, followed by one binary16 scale per 32.
fn shard(bank: &[u8], size: usize, range: Range<usize>) -> Vec<u8> {
    let codes = bank.len() / 34 * 32;
    let a = range.start * size;
    let b = range.end * size;
    [&bank[a..b], &bank[codes + a / 16..codes + b / 16]].concat()
}

struct Layer {
    range: Range<usize>,
    h: u32,
    gate: CudaSlice<u8>,
    up: CudaSlice<u8>,
    down: CudaSlice<u8>,
}

struct Rank {
    stream: Arc<CudaStream>,
    grouped: GroupedQ81,
    glu: CudaFunction,
    vector: CudaFunction,
    pack: CudaFunction,
    selected: CudaFunction,
    layers: Vec<Layer>,
    input: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    hidden: CudaSlice<f32>,
    temp: CudaSlice<f32>,
    output: CudaSlice<f32>,
    stats: ExpertRankStats,
}

/// Experimental synchronous transport. A job has one packed Q8_1 row per
/// route and returns one Float32 row per route in the same order.
pub trait ExternalExperts {
    fn record_for_replay(&self) -> bool {
        false
    }
    fn upload(
        &mut self,
        layer: usize,
        e: usize,
        h: usize,
        n: usize,
        weights: [&[u8]; 3],
    ) -> std::io::Result<()>;
    fn compute(
        &mut self,
        layer: usize,
        ids: &[u32],
        input: &[f32],
        out: &mut [f32],
    ) -> std::io::Result<()>;
}

struct Sample {
    layer: usize,
    single: bool,
    ids: Vec<u32>,
    input: Vec<f32>,
    output: Vec<f32>,
}

pub(in crate::granite) struct Parallel {
    samples: Vec<Sample>,
    external: Option<Box<dyn ExternalExperts>>,
    pub(super) primary_bytes: usize,
    ranks: Vec<Rank>,
    // Released after the rank allocations and the session's shared bank.
    _reservation: Option<tensor_engine_runtime::DeviceLease>,
    e: usize,
    used: usize,
    dims: Vec<(u32, u32)>,
    gather: CudaFunction,
    scatter: CudaFunction,
}

impl Parallel {
    pub(super) fn new(
        model: &GraniteQ8,
        device: &Device,
        budget: usize,
        peers: &[(usize, usize)],
        rows: usize,
        mut external: Option<Box<dyn ExternalExperts>>,
        budgets: Option<&tensor_engine_runtime::DeviceBudgets>,
    ) -> Result<Self, TensorError> {
        let count = peers.len() + 1 + usize::from(external.is_some());
        let e = model.granite.model.size("embedding");
        let used = model.granite.model.size("experts_used");
        let h = model.dims.iter().map(|d| d.1 as usize).max().unwrap();
        if model.dims.iter().any(|d| (d.0 as usize) < count) {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "more expert ranks than experts",
            ));
        }
        let routes = rows * used;
        if routes * h.max(e) > i32::MAX as usize || routes.div_ceil(1024) > 65535 {
            return Err(exhausted());
        }
        let banks: HashMap<_, _> = model
            .granite
            .model
            .weights
            .iter()
            .zip(&model.bank)
            .map(|(w, b)| (w.name.as_str(), b))
            .collect();
        let shared: usize = banks
            .iter()
            .filter(|(name, _)| !expert(name))
            .map(|(_, b)| b.len())
            .sum();
        if let Some(peer) = &mut external {
            for (layer, &(n, h)) in model.dims.iter().enumerate() {
                let range = partition(n as usize, 1, 2);
                let parts = ["gate", "up", "down"].map(|kind| {
                    shard(
                        banks[format!("blk.{layer}.ffn_{kind}_exps.weight").as_str()],
                        e * h as usize,
                        range.clone(),
                    )
                });
                peer.upload(
                    layer,
                    e,
                    h as usize,
                    range.len(),
                    parts.each_ref().map(Vec::as_slice),
                )
                .map_err(|err| TensorError::new(ErrorCode::Internal, err.to_string()))?;
            }
        }
        let first = (device.graph_stream().context().ordinal(), budget);
        let mut plans = Vec::new();
        let mut primary_bytes = 0;
        for (i, (ordinal, limit)) in std::iter::once(first)
            .chain(peers.iter().copied())
            .enumerate()
        {
            let ranges: Vec<_> = model
                .dims
                .iter()
                .map(|&(n, _)| partition(n as usize, i, count))
                .collect();
            let weights: usize = ranges
                .iter()
                .zip(&model.dims)
                .map(|(range, &(_, width))| range.len() * 3 * e * (width as usize / 32) * 34)
                .sum();
            let groups = ranges.iter().map(Range::len).max().unwrap();
            let layout = GroupLayout::new(routes as u32, groups as u32).ok_or_else(exhausted)?;
            let lengths = [
                routes * e / 32 * 9,
                layout.words(),
                routes * h / 32 * 9,
                used * h,
                routes * e,
            ];
            let workspace = lengths.iter().sum::<usize>() * 4;
            let local_shared = if i == 0 { shared } else { 0 };
            let bytes = local_shared + weights + workspace;
            if bytes > limit {
                return Err(exhausted());
            }
            if i == 0 {
                primary_bytes = bytes;
            }
            plans.push((
                ranges,
                lengths,
                ExpertRankStats {
                    ordinal,
                    shared_bytes: local_shared,
                    expert_bytes: weights,
                    workspace_bytes: workspace,
                    ..Default::default()
                },
            ));
        }
        // Validate the entire sharding before opening any worker context.
        // Several ranks can name the same physical device.
        let reservation = budgets
            .map(|pool| {
                let charges = plans
                    .iter()
                    .map(|(_, _, s)| {
                        (
                            s.ordinal,
                            s.shared_bytes + s.expert_bytes + s.workspace_bytes,
                        )
                    })
                    .collect::<Vec<_>>();
                pool.reserve(&charges)
            })
            .transpose()?;
        let mut ranks = Vec::new();
        for (ranges, lengths, stats) in plans {
            let worker = Device::with_ordinal(stats.ordinal)?;
            let context = worker.graph_stream().context();
            let stream = context.new_stream().map_err(error)?;
            let module = context
                .load_module(cudarc::nvrtc::Ptx::from_src(super::super::super::PTX))
                .map_err(error)?;
            let kernel = |name: &str| module.load_function(name).map_err(error);
            let mut layers = Vec::new();
            for (layer, range) in ranges.into_iter().enumerate() {
                let h = model.dims[layer].1;
                let upload = |kind: &str| {
                    let key = format!("blk.{layer}.ffn_{kind}_exps.weight");
                    let data = shard(banks[key.as_str()], e * h as usize, range.clone());
                    stream.clone_htod(&data).map_err(error)
                };
                layers.push(Layer {
                    h,
                    gate: upload("gate")?,
                    up: upload("up")?,
                    down: upload("down")?,
                    range,
                });
            }
            let alloc = |n| stream.alloc_zeros(n).map_err(error);
            ranks.push(Rank {
                layers,
                grouped: worker.grouped_q81().clone(),
                glu: kernel("q81_expert_glu")?,
                vector: kernel("q81_gate_up")?,
                pack: kernel("quantize_q81")?,
                selected: kernel("q81_selected")?,
                input: alloc(lengths[0])?,
                ids: stream.alloc_zeros(lengths[1]).map_err(error)?,
                hidden: alloc(lengths[2])?,
                temp: alloc(lengths[3])?,
                output: alloc(lengths[4])?,
                stats,
                stream,
            });
            ranks.last().unwrap().stream.synchronize().map_err(error)?;
        }
        device
            .graph_stream()
            .context()
            .bind_to_thread()
            .map_err(error)?;
        let module = device
            .graph_stream()
            .context()
            .load_module(cudarc::nvrtc::Ptx::from_src(super::super::super::PTX))
            .map_err(error)?;
        Ok(Self {
            samples: Vec::new(),
            external,
            gather: module.load_function("expert_gather").map_err(error)?,
            scatter: module.load_function("expert_scatter").map_err(error)?,
            _reservation: reservation,
            primary_bytes,
            ranks,
            e,
            used,
            dims: model.dims.clone(),
        })
    }

    pub(super) fn stats(&self) -> Vec<ExpertRankStats> {
        self.ranks.iter().map(|r| r.stats).collect()
    }

    pub(in crate::granite) fn dispatch(
        &mut self,
        primary: &Arc<CudaStream>,
        layer: usize,
        rows: u32,
        x: &CudaSlice<f32>,
        ids: &mut CudaSlice<f32>,
        (packed, down): (&mut CudaSlice<f32>, &mut CudaSlice<f32>),
    ) -> Result<(), DriverError> {
        let rows = rows as usize;
        let pairs = rows * self.used;
        let width = self.e / 32 * 9;
        let experts = self.dims[layer].0 as usize;

        let choices = primary.clone_dtoh(&ids.slice(..pairs))?;
        primary.synchronize()?;
        self.ranks[0].stats.d2h_bytes += (pairs * 4) as u64;
        let count = self.ranks.len() + usize::from(self.external.is_some());
        let mut jobs: Vec<_> = (0..count).map(|_| Job::default()).collect();
        for (pair, bits) in choices.iter().enumerate() {
            let id = bits.to_bits() as usize;
            if id >= experts {
                return Err(DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE));
            }
            let owner = id * count / experts;
            let j = &mut jobs[owner];
            j.ids
                .push((id - partition(experts, owner, count).start) as u32);
            j.order.push(pair);
        }
        // The primary's route buffer is dead after the router weights
        // have been computed. Reuse it for the scatter permutation.
        let order: Vec<_> = jobs
            .iter()
            .flat_map(|j| j.order.iter().map(|&p| f32::from_bits(p as u32)))
            .collect();
        primary.memcpy_htod(&order, ids)?;
        self.ranks[0].stats.h2d_bytes += (pairs * 4) as u64;
        let count = (pairs * width) as u32;
        let k = width as u32;
        let used = self.used as u32;
        let mut gather = primary.launch_builder(&self.gather);
        gather
            .arg(x)
            .arg(&*ids)
            .arg(&mut *down)
            .arg(&count)
            .arg(&k)
            .arg(&used);
        // SAFETY: order is a permutation of 0..pairs. The Down buffer
        // has e words per pair, larger than the packed Q8_1 width.
        unsafe { gather.launch(LaunchConfig::for_num_elems(count)) }?;
        // The decoder uses a private context wrapper without automatic
        // event tracking. Publish the gather before any other stream reads.
        primary.synchronize()?;
        let run = (|| {
            let mut start = 0;
            for (r, j) in self.ranks.iter_mut().zip(&jobs) {
                if j.ids.is_empty() {
                    continue;
                }
                r.stream.memcpy_htod(&j.ids, &mut r.ids)?;
                let words = if rows == 1 {
                    width
                } else {
                    j.ids.len() * width
                };
                r.stream
                    .memcpy_dtod(&down.slice(start..start + words), &mut r.input)?;
                r.stats.h2d_bytes += (j.ids.len() * 4) as u64;
                r.stats.input_bytes += (words * 4) as u64;
                start += j.ids.len() * width;
            }
            // Launch every nonempty rank before waiting for any output.
            for (r, j) in self.ranks.iter_mut().zip(&jobs) {
                if !j.ids.is_empty() {
                    r.launch(layer, j.ids.len() as u32, self.e as u32, rows == 1)?;
                }
            }
            if let Some(peer) = &mut self.external {
                let remote = &jobs[1].ids;
                if !remote.is_empty() {
                    let start = jobs[0].ids.len();
                    let input = primary.clone_dtoh(&down.slice(start * width..pairs * width))?;
                    primary.synchronize()?;
                    let mut output = vec![0f32; remote.len() * self.e];
                    peer.compute(layer, remote, &input, &mut output)
                        .map_err(|err| {
                            eprintln!("external worker failed: {err}");
                            DriverError(sys::CUresult::CUDA_ERROR_UNKNOWN)
                        })?;
                    primary.memcpy_htod(
                        &output,
                        &mut packed.slice_mut(start * self.e..pairs * self.e),
                    )?;
                    if peer.record_for_replay() {
                        self.samples.push(Sample {
                            layer,
                            single: rows == 1,
                            ids: remote.clone(),
                            input,
                            output,
                        });
                    }
                }
            }
            let mut start = 0;
            for (r, j) in self.ranks.iter_mut().zip(&jobs) {
                if j.ids.is_empty() {
                    continue;
                }
                let words = j.ids.len() * self.e;
                r.stream.synchronize()?;
                primary.memcpy_dtod(
                    &r.output.slice(..words),
                    &mut packed.slice_mut(start..start + words),
                )?;
                r.stats.routes += j.ids.len() as u64;
                r.stats.output_bytes += (words * 4) as u64;
                start += words;
            }
            Ok(())
        })();
        if let Err(err) = run {
            // A partial enqueue may still reference primary scratch.
            for r in &self.ranks {
                let _ = r.stream.synchronize();
            }
            return Err(err);
        }
        let count = (pairs * self.e) as u32;
        let e = self.e as u32;
        let mut scatter = primary.launch_builder(&self.scatter);
        scatter
            .arg(&*packed)
            .arg(&*ids)
            .arg(down)
            .arg(&count)
            .arg(&e);
        // SAFETY: each output row has a unique destination in 0..pairs
        // and all primary copies precede this kernel on the same stream.
        unsafe { scatter.launch(LaunchConfig::for_num_elems(count)) }?;
        Ok(())
    }
}

#[derive(Default)]
struct Job {
    ids: Vec<u32>,

    order: Vec<usize>,
}

impl Rank {
    fn launch(
        &mut self,
        layer: usize,
        pairs: u32,
        e: u32,
        single: bool,
    ) -> Result<(), DriverError> {
        let w = &self.layers[layer];
        let groups = w.range.len() as u32;
        let h = w.h;
        macro_rules! launch {
            ($kernel:expr,$cfg:expr,$($arg:expr),+) => {{
                let mut call=self.stream.launch_builder($kernel);
                $(call.arg($arg);)+
                // SAFETY: local IDs are checked and rebased before upload.
                // Each rank reserves the worst-case full route count and
                // widest hidden layer. All buffers share this rank's stream.
                unsafe { call.launch($cfg) }?;
            }};
        }
        if single {
            let grid = |n| LaunchConfig {
                grid_dim: (n / 4, pairs, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            launch!(
                &self.vector,
                grid(h),
                &self.input,
                &w.gate,
                &w.up,
                &self.ids,
                &mut self.temp,
                &groups,
                &e,
                &h
            );
            let len = pairs * h;
            launch!(
                &self.pack,
                LaunchConfig::for_num_elems(len),
                &self.temp,
                &mut self.hidden,
                &len,
                &h
            );
            launch!(
                &self.selected,
                grid(e),
                &self.hidden,
                &w.down,
                &self.ids,
                &mut self.output,
                &groups,
                &1u32,
                &h,
                &e
            );
        } else {
            let layout = GroupLayout::new(pairs, groups).unwrap();
            launch!(
                self.grouped.routes(),
                layout.prepare(),
                &mut self.ids,
                &pairs
            );
            launch!(
                &self.glu,
                layout.tiles(2 * h),
                &self.input,
                &w.gate,
                &w.up,
                &self.ids,
                &mut self.hidden,
                &pairs,
                &1u32,
                &e,
                &h
            );
            launch!(
                self.grouped.product(pairs),
                layout.tiles(e),
                &self.hidden,
                &w.down,
                &self.ids,
                &mut self.output,
                &pairs,
                &1u32,
                &h,
                &e
            );
        }
        Ok(())
    }
}

// The experiment drops all live shards before replaying the exact jobs
// on CUDA. Only host-side samples survive between the two runs.
impl Parallel {
    pub(super) fn replay(
        self,
        model: &GraniteQ8,
        device: &Device,
    ) -> Result<(usize, f64, f64), TensorError> {
        let samples = self.samples;
        let rows = samples
            .iter()
            .map(|j| j.ids.len().div_ceil(self.used))
            .max()
            .ok_or_else(exhausted)?;
        drop(self.ranks);
        let mut control = Self::new(
            model,
            device,
            usize::MAX,
            &[(device.graph_stream().context().ordinal(), usize::MAX)],
            rows,
            None,
            None,
        )?;
        let rank = &mut control.ranks[1];
        let mut routes = 0;
        let (mut err, mut norm, mut worst) = (0f64, 0f64, 0f64);
        for j in samples {
            let n = j.ids.len();
            rank.stream
                .memcpy_htod(&j.input, &mut rank.input)
                .map_err(error)?;
            rank.stream
                .memcpy_htod(&j.ids, &mut rank.ids)
                .map_err(error)?;
            rank.launch(j.layer, n as u32, self.e as u32, j.single)
                .map_err(error)?;
            let expected = rank
                .stream
                .clone_dtoh(&rank.output.slice(..n * self.e))
                .map_err(error)?;
            rank.stream.synchronize().map_err(error)?;
            for (a, b) in expected
                .chunks_exact(self.e)
                .zip(j.output.chunks_exact(self.e))
            {
                let mut diff = 0.;
                let mut magnitude = 0.;
                for (&x, &y) in a.iter().zip(b) {
                    diff += (x as f64 - y as f64).powi(2);
                    magnitude += (x as f64).powi(2);
                }
                err += diff;
                norm += magnitude;
                worst = worst.max((diff / magnitude.max(f64::MIN_POSITIVE)).sqrt());
                routes += 1;
            }
        }
        Ok((routes, (err / norm).sqrt(), worst))
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uneven_partitions_match_dispatch_and_cover_every_id_once() {
        for n in 1..=32 {
            for count in 1..=n {
                let mut ids = Vec::new();
                for rank in 0..count {
                    let range = partition(n, rank, count);
                    assert!(!range.is_empty());
                    for id in range {
                        assert_eq!(id * count / n, rank);
                        ids.push(id);
                    }
                }
                assert_eq!(ids, (0..n).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn scales_follow_expert_codes() {
        let data: Vec<_> = (0..204).map(|v| v as u8).collect();
        let selected = shard(&data, 64, 1..3);
        assert_eq!(&selected[..128], &data[64..192]);
        assert_eq!(&selected[128..], &data[196..204]);
    }
}
