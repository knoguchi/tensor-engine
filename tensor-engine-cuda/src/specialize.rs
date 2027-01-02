//! Optional, device-local specialization of the existing Expression ABI.
//! The driver consumes PTX directly. No source compiler or external process.
use cudarc::driver::{CudaFunction, CudaStream};
use cudarc::nvrtc::Ptx;
use std::collections::HashMap;
use std::fmt::Write;
use std::mem::{offset_of, size_of};
use std::time::Instant;
use tensor_engine_ir::MAX_RANK;
use tensor_engine_runtime::expression::{Expression, LEAVES, Leaf, Step};

/// Per-device counters. A hit is a launch selection, not a graph replay.
#[derive(Default, Clone, Copy, Debug)]
pub struct SpecializationStats {
    pub compiled: u64,
    pub hits: u64,
    pub misses: u64,
    pub failed: u64,
    /// PTX emission, driver module load and kernel lookup, including failures.
    pub compile_ns: u128,
}

// Only instructions and index geometry specialize. Starts, pointers, literal
// values, number of rows and line length are bound from fresh arguments.
#[derive(PartialEq, Eq)]
struct Key {
    warp: bool,
    sum: bool,
    stencil: u8,
    axes: u32,
    dims: [u32; MAX_RANK],
    out: [u32; MAX_RANK],
    row: u32,
    leaves: u32,
    layout: [([u32; MAX_RANK], u32, u32, u32); LEAVES],
    steps: u32,
    ops: [[u8; 4]; 32],
}

// Hash only the active instructions and shape. Equality still checks every
// stride and kind, even when a graph has several views of the same shape.
impl std::hash::Hash for Key {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.ops[..self.steps as usize].hash(h);
        self.dims[..self.axes as usize].hash(h);
        self.stencil.hash(h);
        self.warp.hash(h);
    }
}

impl Key {
    fn new(e: &Expression, sum: bool, warp: bool, stencil: u8) -> Option<Self> {
        if e.steps == 0
            || e.axes as usize > MAX_RANK
            || e.leaves as usize > LEAVES
            || (stencil != 0 && sum)
        {
            return None;
        }
        let mut ops = [[0; 4]; 32];
        for (dst, s) in ops.get_mut(..e.steps as usize)?.iter_mut().zip(&e.step) {
            // Keep expf on the existing path. ex2.approx is not equivalent.
            if !matches!(s.op, 0 | 1 | 3..=12 | 14) {
                return None;
            }
            *dst = [s.op, s.a, s.b, s.unused];
        }
        Some(Self {
            warp,
            sum,
            stencil,
            axes: e.axes,
            dims: e.dims,
            out: e.out_steps,
            row: e.row_step,
            leaves: e.leaves,
            layout: e.leaf.map(|l| (l.steps, l.row_step, l.reduce_step, l.kind)),
            steps: e.steps,
            ops,
        })
    }
}

pub(super) struct Cache {
    pub enabled: bool,
    report: bool,
    entries: HashMap<Key, Option<CudaFunction>>,
    pub stats: SpecializationStats,
}

impl Default for Cache {
    fn default() -> Self {
        Self {
            enabled: std::env::var("TE_PTX").as_deref() == Ok("1"),
            report: std::env::var("TE_PTX_STATS").as_deref() == Ok("1"),
            entries: HashMap::new(),
            stats: SpecializationStats::default(),
        }
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        if self.report {
            let s = self.stats;
            let _ = std::io::Write::write_fmt(
                &mut std::io::stderr(),
                format_args!(
                    "ptx257,{},{},{},{},{}\n",
                    s.compiled, s.hits, s.misses, s.failed, s.compile_ns
                ),
            );
        }
    }
}

impl Cache {
    pub fn select(
        &mut self,
        stream: &CudaStream,
        e: &Expression,
        sum: bool,
        warp: bool,
        stencil: u8,
    ) -> Option<&CudaFunction> {
        let key = Key::new(e, sum, warp, stencil)?;
        // Never unload a module underneath queued commands. Once full,
        // continue using known programs and interpret unseen geometries.
        let full = self.entries.len() >= 256;
        use std::collections::hash_map::Entry;
        match self.entries.entry(key) {
            Entry::Occupied(hit) => {
                let f = hit.into_mut().as_ref()?;
                self.stats.hits += 1;
                Some(f)
            }
            Entry::Vacant(_) if full => None,
            Entry::Vacant(slot) => {
                self.stats.misses += 1;
                let start = Instant::now();
                let src = emit(slot.key());
                let result = stream
                    .context()
                    .load_module(Ptx::from_src(src))
                    .and_then(|m| m.load_function("te_expression"));
                self.stats.compile_ns += start.elapsed().as_nanos();
                if result.is_ok() {
                    self.stats.compiled += 1;
                } else {
                    self.stats.failed += 1;
                }
                slot.insert(result.ok()).as_ref()
            }
        }
    }
}

impl super::Device {
    /// Enable direct PTX specialization for subsequent eligible expressions.
    /// Set before submitting work. Existing graph replays keep their kernels.
    pub fn enable_expression_specialization(&mut self) {
        self.specialization.enabled = true;
    }
    pub fn specialization_stats(&self) -> SpecializationStats {
        self.specialization.stats
    }
}

fn emit(k: &Key) -> String {
    let mut p = String::with_capacity(4096);
    macro_rules! line { ($($arg:tt)*) => { writeln!(p,$($arg)*).unwrap() } }
    line!(".version 7.0\n.target sm_75\n.address_size 64");
    line!(
        ".visible .entry te_expression(.param .align 8 .b8 e[{}]",
        size_of::<Expression>()
    );
    if k.stencil != 0 {
        line!(", .param .align 8 .b8 maps[64], .param .u64 invalid");
    }
    line!(
        ") {{\n.reg .pred q; .reg .b32 i,t,n,j,h,a,b,c,d; .reg .b64 ptr,off; .reg .f32 r<32>; .reg .b64 base<9>; .reg .f64 sum,tmp;"
    );
    line!("mov.u32 i,%ctaid.x; mov.u32 t,%tid.x; mad.lo.u32 i,i,256,t;");
    if k.warp {
        line!("shr.u32 i,i,5;");
    }
    line!(
        "ld.param.u32 n,[e+{}]; setp.ge.u32 q,i,n; @q ret;",
        offset_of!(Expression, count)
    );
    let leaves = k.leaves as usize;
    if k.stencil != 0 {
        line!(".reg .pred invalid_index; setp.ne.u32 invalid_index,i,i;");
        // n bounds neighbor IDs within a row, not the flattened launch.
        line!("mov.u32 n,{}; rem.u32 j,i,n;", k.dims[0]);
    }
    // Base 8 addresses the result. Index math is in bytes throughout.
    for l in (0..leaves).chain([LEAVES]) {
        let (data, start, scale) = if l == LEAVES {
            (
                offset_of!(Expression, out),
                offset_of!(Expression, out_start),
                4,
            )
        } else {
            let at = offset_of!(Expression, leaf) + l * size_of::<Leaf>();
            (
                at + offset_of!(Leaf, data),
                at + offset_of!(Leaf, start),
                if k.layout[l].3 == 0 { 4 } else { 1 },
            )
        };
        line!("ld.param.u64 base{l},[e+{data}];");
        if l < LEAVES && k.stencil & (1u8 << l) != 0 {
            let index = if k.layout[l].2 == 0 { "j" } else { "i" };
            line!(
                "ld.param.u64 ptr,[maps+{}]; mul.wide.u32 off,{index},4; add.u64 ptr,ptr,off; ld.global.u32 h,[ptr]; setp.ge.or.u32 invalid_index,h,n,invalid_index; mad.wide.u32 base{l},h,{scale},base{l};",
                l * 8
            );
        } else {
            line!(
                "ld.param.u64 off,[e+{start}]; mul.lo.u64 off,off,{scale}; add.u64 base{l},base{l},off;"
            );
        }
    }
    // Decode each coordinate once for all source and destination strides.
    for ax in (0..k.axes as usize).rev().map(Some).chain([None]) {
        if let Some(axis) = ax {
            let dim = k.dims[axis];
            if dim == 1 {
                continue;
            }
            line!("rem.u32 h,i,{dim}; div.u32 i,i,{dim};");
        } else if k.row == 0 {
            break;
        } else {
            line!("mov.u32 h,i;");
        }
        for l in (0..leaves).chain([LEAVES]) {
            if ax.is_some() && l < LEAVES && k.stencil & (1u8 << l) != 0 {
                continue;
            }
            let stride = if l == LEAVES {
                u64::from(ax.map_or(k.row, |x| k.out[x])) * 4
            } else {
                let (steps, row, _, kind) = k.layout[l];
                u64::from(ax.map_or(row, |x| steps[x])) * if kind == 0 { 4 } else { 1 }
            };
            if stride > 0 {
                line!("mul.wide.u32 off,h,{stride}; add.u64 base{l},base{l},off;");
            }
        }
    }
    if k.stencil != 0 {
        line!("@invalid_index bra bad;");
    }
    let end = k.steps as usize;
    let split = if k.sum && k.ops[0][3] != 0 {
        k.ops[0][3] as usize
    } else {
        end
    };
    if k.sum {
        line!(
            "ld.param.u32 n,[e+{}]; mov.f64 sum,0d0000000000000000;",
            offset_of!(Expression, reduce_len)
        );
        if k.warp {
            line!("and.b32 j,t,31;");
        } else {
            line!("mov.u32 j,0;");
        }
        line!("again: setp.ge.u32 q,j,n; @q bra done;");
    }
    for s in 0..end {
        let [op, x, y, _] = k.ops[s];
        match op {
            0 => line!("add.rn.f32 r{s},r{x},r{y};"),
            1 => line!("mul.rn.f32 r{s},r{x},r{y};"),
            3 => line!("sqrt.rn.f32 r{s},r{x};"),
            4 => line!("div.rn.f32 r{s},0f3f800000,r{x};"),
            5 => {
                let (_, _, step, kind) = k.layout[x as usize];
                if k.sum && s < split && step > 0 {
                    let stride = u64::from(step) * if kind == 0 { 4 } else { 1 };
                    line!("mul.wide.u32 off,j,{stride}; add.u64 ptr,base{x},off;");
                } else {
                    line!("mov.u64 ptr,base{x};");
                }
                match kind {
                    1 => line!("ld.global.s8 h,[ptr]; cvt.rn.f32.s32 r{s},h;"),
                    2 => line!("ld.global.u8 h,[ptr]; cvt.rn.f32.u32 r{s},h;"),
                    _ => line!("ld.global.f32 r{s},[ptr];"),
                }
            }
            6 => line!(
                "ld.param.f32 r{s},[e+{}];",
                offset_of!(Expression, step) + size_of::<Step>() * s + offset_of!(Step, constant)
            ),
            7 => line!("max.f32 r{s},r{x},r{y};"),
            8 => line!("min.f32 r{s},r{x},r{y};"),
            9 | 10 => line!(
                "setp.{}.f32 q,r{x},r{y}; selp.f32 r{s},0f3f800000,0f00000000,q;",
                if op == 9 { "lt" } else { "eq" }
            ),
            11 => line!("setp.eq.f32 q,r{y},0f00000000; selp.f32 r{s},0f80000000,r{x},q;"),
            12 => line!("abs.f32 r{s},r{x};"),
            14 => line!("mov.b32 h,r{x}; cvt.rn.f32.u32 r{s},h;"),
            _ => unreachable!(),
        }
        if k.sum && s + 1 == split {
            line!(
                "cvt.f64.f32 tmp,r{s}; add.rn.f64 sum,sum,tmp; add.u32 j,j,{}; bra again; done:",
                if k.warp { 32 } else { 1 }
            );
            if k.warp {
                for shift in [16, 8, 4, 2, 1] {
                    line!(
                        "mov.b64 {{a,b}},sum; shfl.sync.down.b32 c,a,{shift},31,0xffffffff; shfl.sync.down.b32 d,b,{shift},31,0xffffffff; mov.b64 tmp,{{c,d}}; add.rn.f64 sum,sum,tmp;"
                    );
                }
                line!("and.b32 h,t,31; setp.ne.u32 q,h,0; @q ret;");
            }
            line!("cvt.rn.f32.f64 r{s},sum;");
        }
    }
    line!("st.global.f32 [base8],r{}; ret;", end - 1);
    if k.stencil != 0 {
        line!(
            "bad: mov.u32 h,0; st.global.u32 [base8],h; ld.param.u64 ptr,[invalid]; mov.u32 h,1; atom.global.exch.b32 a,[ptr],h; ret;"
        );
    }
    line!("}}");
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> Expression {
        let mut e = Expression {
            steps: 3,
            leaves: 1,
            axes: 1,
            count: 64,
            ..Default::default()
        };
        e.dims[0] = 64;
        e.leaf[0].steps[0] = 1;
        e.out_steps[0] = 1;
        e.step[0].op = 5;
        e.step[1].op = 6;
        e.step[2].b = 1;
        e
    }

    #[test]
    fn runtime_values_rebind_but_geometry_and_ops_specialize() {
        let mut e = example();
        let key = |e: &Expression| Key::new(e, false, false, 0).unwrap();
        let original = key(&e);
        e.out = 200;
        e.leaf[0].data = 120;
        e.leaf[0].start = 3;
        e.step[1].constant = -5.;
        assert!(key(&e) == original);
        assert!(Key::new(&e, true, true, 0).unwrap() != original);
        assert!(Key::new(&e, false, false, 1).unwrap() != original);
        e.leaf[0].steps[0] = 2;
        assert!(key(&e) != original);
        e.leaf[0].steps[0] = 1;
        e.step[2].op = 1;
        assert!(key(&e) != original);
        e.step[2].op = 2;
        assert!(Key::new(&e, false, false, 0).is_none());
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn compile_once_per_device_and_preserve_interpreter_fallback() {
        let mut device = crate::Device::new().unwrap();
        device.enable_expression_specialization();
        let mut e = example();
        for i in 0..3 {
            e.step[1].constant = i as f32;
            assert!(
                device
                    .specialization
                    .select(&device.stream, &e, false, false, 0)
                    .is_some()
            );
        }
        e.step[2].op = 2;
        assert!(
            device
                .specialization
                .select(&device.stream, &e, false, false, 0)
                .is_none()
        );
        let s = device.specialization_stats();
        assert_eq!((s.compiled, s.hits, s.misses, s.failed), (1, 2, 1, 0));
    }
}
