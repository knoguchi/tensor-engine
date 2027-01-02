//! A submission owns its host views and references prior device outputs.
//! ResidentPipeline queues device-only graphs and reuses structural plans.
use super::*;
use std::{cell::Cell, rc::Rc, sync::Arc};
use tensor_engine_core::{BufferView, TensorBatch, TensorDescriptor};
use tensor_engine_ir::{Cardinality, ShapeConstraint, TensorType};
use tensor_engine_runtime::{EvictionPolicy, ResidentPipeline};

pub(super) struct Tensor<B> {
    pub desc: TensorDescriptor,
    pub buffer: Arc<B>,
    live: Rc<Cell<usize>>,
}
impl<B> Drop for Tensor<B> {
    fn drop(&mut self) {
        self.live
            .set(self.live.get() - self.desc.byte_size(1).unwrap())
    }
}

pub(super) struct Engine<D: Device> {
    pub device: ResidentPipeline<D>,
    slots: std::collections::HashMap<String, u64>,
    pub budget: usize,
    live: Rc<Cell<usize>>,
    pub stats: DeviceStats,
    join_submissions: bool,
    pub device_routes: bool,
}
impl<D: Device> Engine<D> {
    pub fn new(device: D, budget: usize, combine: bool) -> Self {
        let mut device =
            ResidentPipeline::new(device, budget, EvictionPolicy::SecondChance, 128).with_fusion();
        if combine {
            device = device.with_batch_stages();
        }
        Self {
            slots: Default::default(),
            budget,
            live: Default::default(),
            stats: Default::default(),
            device_routes: device.grouped_row_dispatches().is_some()
                && std::env::var("TE_QWEN4_DEVICE_ROUTES").as_deref() != Ok("0"),
            device,
            join_submissions: std::env::var("TE_SUBMISSION_FUSION").as_deref() == Ok("1"),
        }
    }
    pub fn live_bytes(&self) -> usize {
        self.live.get()
    }
    pub fn run<const N: usize>(
        &mut self,
        name: &str,
        b: Build<D::Buffer>,
        outputs: [Id; N],
    ) -> Result<[Tensor<D::Buffer>; N]> {
        let mut b = b;
        let graph = std::mem::take(&mut b.g).finish(outputs.to_vec())?;
        self.dispatch(name, b, graph)
    }

    // A private, single-use result can stay in the joint graph. Append
    // consumer bindings after all producer inputs to keep weight slots stable.
    pub fn run_then(
        &mut self,
        name: &str,
        mut producer: Build<D::Buffer>,
        output: Id,
        next: &str,
        consumer: impl FnOnce(&mut Build<D::Buffer>, Id) -> Result<Id>,
    ) -> Result<Tensor<D::Buffer>> {
        let mut b = Build::new();
        if !self.join_submissions {
            let [value] = self.run(name, producer, [output])?;
            let edge = b.resident(&value);
            let y = consumer(&mut b, edge)?;
            let [result] = self.run(next, b, [y])?;
            return Ok(result);
        }
        let edge = b.g.input(
            TensorType::new(DType::Float32, ShapeConstraint::Unknown),
            Cardinality::PerRow,
        );
        let y = consumer(&mut b, edge)?;
        let graph = b.g.finish([y])?;
        let mut links = vec![None; graph.inputs().len()];
        links[0] = Some(0);
        let fused = std::mem::take(&mut producer.g)
            .finish([output])?
            .fuse_submissions(&graph, &links, &[])?;
        if b.host.iter().any(|h| h.constant) {
            return Err("joined consumer must not introduce cached weights".into());
        }
        producer.desc.extend(b.desc);
        producer.host.extend(b.host);
        producer.buffers.extend(b.buffers);
        // Prefill and decode use the same producer weights. The consumer
        // contributes only resident operands, so preserve the cache identity.
        let [result] = self.dispatch(name, producer, fused)?;
        Ok(result)
    }

    fn dispatch<const N: usize>(
        &mut self,
        name: &str,
        b: Build<D::Buffer>,
        graph: tensor_engine_ir::Graph,
    ) -> Result<[Tensor<D::Buffer>; N]> {
        let args: Vec<_> = b
            .desc
            .iter()
            .zip(&b.host)
            .map(|(desc, h)| TensorBatch {
                descriptor: desc.clone(),
                rows: 1,
                is_constant: h.constant,
                data: match &h.data {
                    Data::F32(v) => BufferView::from_slice(v.as_slice()),
                    Data::Ids(v) => BufferView::from_slice(v),
                    Data::Resident => BufferView::from_bytes(&[]),
                },
            })
            .collect();
        let next = self.slots.len() as u64 + 1;
        let slot = *self.slots.entry(name.to_owned()).or_insert(next);
        let keys: Vec<_> = args
            .iter()
            .enumerate()
            .map(|(i, t)| {
                t.is_constant
                    .then(|| ((u128::from(slot) << 64) | i as u128).to_le_bytes())
            })
            .collect();
        let remaining = self
            .budget
            .checked_sub(self.live.get())
            .ok_or("resident state exceeds device budget")?;
        self.device.set_budget(remaining);
        // Leave space for intermediate activations in addition to weights.
        let reserve = args
            .iter()
            .filter(|t| t.is_constant)
            .map(|t| t.data.byte_len())
            .sum::<usize>()
            .saturating_add(remaining.min(16 << 20).min(remaining / 4));
        let out = self
            .device
            .submit(slot, graph, &args, &b.buffers, &keys, 1, reserve)
            .map_err(|e| format!("{name}: {e}"))?;
        let saved = self.device.batch_stats().products_saved;
        self.stats.products_saved += saved;
        self.stats.combined_graphs += usize::from(saved > 0);
        self.track(out)
    }
    pub(super) fn track<const N: usize>(
        &mut self,
        out: tensor_engine_runtime::ResidentOutputs<D::Buffer>,
    ) -> Result<[Tensor<D::Buffer>; N]> {
        let stats = out.resources;
        self.stats.device_graphs += 1;
        self.stats.uploaded_bytes += stats.uploaded_bytes;
        self.stats.matched_weight_bytes += stats.matched_weight_bytes;
        self.stats.downloaded_bytes += stats.downloaded_bytes;
        let mut values = Vec::new();
        for (buffer, desc) in out.buffers.into_iter().zip(&out.descriptors) {
            let bytes = desc.byte_size(1)?;
            let live = self
                .live
                .get()
                .checked_add(bytes)
                .ok_or("resident size overflow")?;
            self.live.set(live);
            values.push(Tensor {
                desc: desc.clone(),
                buffer,
                live: self.live.clone(),
            });
        }
        self.device.set_budget(
            self.budget
                .checked_sub(self.live.get())
                .ok_or("device outputs exceed budget")?,
        );
        self.stats.cached_bytes = self.device.cached_bytes();
        values
            .try_into()
            .map_err(|_| "unexpected device output count".into())
    }
}
enum Data {
    F32(Arc<Vec<f32>>),
    Ids(Vec<u32>),
    Resident,
}
struct Host {
    data: Data,
    constant: bool,
}
pub(super) struct Build<B> {
    pub g: GraphBuilder,
    desc: Vec<TensorDescriptor>,
    host: Vec<Host>,
    buffers: Vec<Option<Arc<B>>>,
}
impl<B> Build<B> {
    pub fn new() -> Self {
        Self {
            g: GraphBuilder::new(),
            desc: vec![],
            host: vec![],
            buffers: vec![],
        }
    }
    fn arg(
        &mut self,
        desc: TensorDescriptor,
        data: Data,
        buffer: Option<Arc<B>>,
        constant: bool,
    ) -> Id {
        let id = self.g.input(
            TensorType::new(desc.dtype, ShapeConstraint::Unknown),
            if constant {
                Cardinality::Shared
            } else {
                Cardinality::PerRow
            },
        );
        self.desc.push(desc);
        self.host.push(Host { data, constant });
        self.buffers.push(buffer);
        id
    }
    pub fn resident(&mut self, x: &Tensor<B>) -> Id {
        self.arg(
            x.desc.clone(),
            Data::Resident,
            Some(x.buffer.clone()),
            false,
        )
    }
    pub fn input(&mut self, x: Vec<f32>, shape: impl Into<Vec<usize>>) -> Id {
        self.arg(
            TensorDescriptor::new(DType::Float32, shape),
            Data::F32(Arc::new(x)),
            None,
            false,
        )
    }
    pub fn input_shared(&mut self, x: Arc<Vec<f32>>, shape: impl Into<Vec<usize>>) -> Id {
        self.arg(
            TensorDescriptor::new(DType::Float32, shape),
            Data::F32(x),
            None,
            false,
        )
    }
    pub fn ids(&mut self, x: Vec<u32>) -> Id {
        self.arg(
            TensorDescriptor::new(DType::UInt32, [x.len()]),
            Data::Ids(x),
            None,
            false,
        )
    }
    pub fn constant(&mut self, x: Arc<Vec<f32>>, shape: impl Into<Vec<usize>>) -> Id {
        self.arg(
            TensorDescriptor::new(DType::Float32, shape),
            Data::F32(x),
            None,
            true,
        )
    }
    // Expose adjacent immutable rows. Keep independent MatMul nodes so
    // ResidentPipeline can decline or split a group at the current budget.
    pub fn projections<const N: usize>(
        &mut self,
        w: &mut Weights,
        prefix: &str,
        suffixes: [&str; N],
        x: Id,
    ) -> Result<[Id; N]> {
        let keys = suffixes.map(|suffix| format!("{prefix}.{suffix}"));
        let names = keys.each_ref().map(|key| format!("{key}.weight"));
        let mut rows = 0usize;
        let mut widths = [0; N];
        let mut cols = 0;
        for (i, name) in names.iter().enumerate() {
            let &[m, k] = w.shape(name)? else {
                return Err("expected projection matrix".into());
            };
            if i > 0 && k != cols {
                return Err("incompatible projection widths".into());
            }
            widths[i] = m;
            cols = k;
            rows = rows.checked_add(m).ok_or("projection height overflow")?;
        }
        let count = rows.checked_mul(cols).ok_or("projection size overflow")?;
        let mut out = [x; N];
        if !w.combine || !w.fits_bank(count) {
            for (id, key) in out.iter_mut().zip(keys) {
                *id = self.matrix(w, &key, x)?;
            }
            return Ok(out);
        }
        let bank = self.constant(w.bank(names.into(), count)?, [rows, cols]);

        let mut start = 0;
        for (y, m) in out.iter_mut().zip(widths) {
            let weight = self.g.slice(bank, 0, start, m)?;
            *y = self.g.matmul(weight, x)?;
            start += m;
        }
        Ok(out)
    }
    pub fn matrix(&mut self, w: &mut Weights, key: &str, x: Id) -> Result<Id> {
        let name = format!("{key}.weight");
        let data = w.get(&name)?;
        let m = self.constant(data, w.shape(&name)?.to_vec());
        Ok(self.g.matmul(m, x)?)
    }
    pub fn shape(&mut self, x: Id, dims: &[usize]) -> Result<Id> {
        Ok(self
            .g
            .reshape(x, dims.iter().copied().map(Dim::Fixed).collect::<Vec<_>>())?)
    }
    pub fn scalar(&mut self, value: f64) -> Result<Id> {
        Ok(self.g.scalar(DType::Float32, value)?)
    }
    pub fn sigmoid(&mut self, x: Id) -> Result<Id> {
        let n = scale(&mut self.g, x, -1.)?;
        let e = self.g.unary(Exp, n)?;
        let one = self.scalar(1.)?;
        let sum = self.g.binary(Add, one, e)?;
        Ok(self.g.unary(Reciprocal, sum)?)
    }
    pub fn silu(&mut self, x: Id) -> Result<Id> {
        let gate = self.sigmoid(x)?;
        Ok(self.g.binary(Mul, x, gate)?)
    }
    pub fn rms(
        &mut self,
        w: &mut Weights,
        key: &str,
        x: Id,
        width: usize,
        eps: f64,
        offset: bool,
    ) -> Result<Id> {
        let data = w.get(&format!("{key}.weight"))?;
        let mut weight = self.constant(data.clone(), [data.len() / width, width]);
        if offset {
            let one = self.scalar(1.)?;
            weight = self.g.binary(Add, weight, one)?;
        }
        Ok(Op::RmsNorm {
            x,
            weight,
            width,
            epsilon: eps,
        }
        .lower(&mut self.g)?)
    }
}
