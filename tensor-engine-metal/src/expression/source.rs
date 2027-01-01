//! Emit Metal source from a bounded numeric program. No graph text enters MSL.
use std::fmt::Write;
use tensor_engine_runtime::expression::Expression;

const HEADER: &str =
    "#include <metal_stdlib>\nusing namespace metal;\n#pragma STDC FP_CONTRACT OFF\n";
const SIGNATURE: &str = "kernel void fused(";

// A bare reduction used to run in operators.metal. Preserve its scaled,
// compensated accumulator instead of switching to a plain expression sum.
pub(super) fn compensated(e: &Expression) -> bool {
    e.step[0].unused == 1 && e.step[0].op == 5
}

// One output region per dispatch. Strides for the outer logical row come
// from the current call, since per-row inputs can be bound as constants.
pub(super) fn parallel(e: &Expression, sum: bool, lookups: &[super::stencil::Lookup]) -> bool {
    sum && e.reduce_len >= 32 && !(compensated(e) && e.reduce_len == 32) && lookups.is_empty()
}

pub(super) fn map(
    e: &Expression,
    sum: bool,
    lookups: &[super::stencil::Lookup],
    single: bool,
) -> String {
    let mut s = String::from(HEADER);
    if compensated(e) {
        s.push_str(include_str!("../../kernels/sum_pair.metal"));
    }
    s.push_str(SIGNATURE);
    let n = e.leaves as usize;
    for (i, leaf) in e.leaf[..n].iter().enumerate() {
        let ty = match leaf.kind {
            1 => "char",
            2 => "uchar",
            _ => "float",
        };
        write!(s, "device const {ty} *in{i} [[buffer({i})]],").unwrap();
    }
    let mut stride_slot = n + 1;
    for lookup in lookups {
        write!(
            s,
            "device const uint *index{} [[buffer({stride_slot})]],",
            lookup.leaf
        )
        .unwrap();
        stride_slot += 1;
    }
    if !lookups.is_empty() {
        write!(s, "device atomic_uint &invalid [[buffer({stride_slot})]],").unwrap();
        stride_slot += 1;
    }
    let simd = parallel(e, sum, lookups);
    let grid = if simd {
        "uint2 id [[thread_position_in_grid]],uint lanes [[threads_per_simdgroup]]) { uint tid=id.y;"
    } else {
        "uint tid [[thread_position_in_grid]]) {"
    };
    writeln!(
        s,
        "device float *out [[buffer({n})]], constant uint *stride [[buffer({stride_slot})]], {grid}"
    )
    .unwrap();
    if single {
        s.push_str("uint row=0, pos=tid;\n");
    } else {
        writeln!(s, "uint row=tid/{}u, pos=tid%{}u;", e.count, e.count).unwrap();
    }
    for i in (0..e.axes as usize).rev() {
        if i == 0 {
            s.push_str("uint d0=pos;\n");
            continue;
        }
        writeln!(s, "uint d{i}=pos%{}u; pos/={}u;", e.dims[i], e.dims[i]).unwrap();
    }
    for lookup in lookups {
        // Flat maps cover a whole logical row. Never let an out-of-range
        // neighbor refer to an adjacent field in the same allocation.
        let k = lookup.leaf;
        let index = if single {
            "tid".to_owned()
        } else {
            format!("(stride[{}] & (1u<<{k})) ? tid : d0", n + 1)
        };
        writeln!(s,"uint src{k}=index{k}[{index}]; if(src{k}>={}u) {{ atomic_store_explicit(&invalid,1u,memory_order_relaxed); out[tid]=0.0f; return; }}",e.count).unwrap();
    }
    let address = |start: i64, steps: &[u32], slot: usize| {
        let mut index = format!("{}ul + ulong(row)*stride[{slot}]", start);
        for (axis, &step) in steps.iter().take(e.axes as usize).enumerate() {
            if step != 0 {
                write!(index, " + d{axis}*{step}u").unwrap();
            }
        }
        index
    };
    if compensated(e) {
        s.push_str("float3 acc(0,0,1); ");
    } else if sum {
        s.push_str("float total=0.0f; ");
    }
    if simd {
        writeln!(s, "for(uint j=id.x;j<{}u;j+=lanes) {{", e.reduce_len).unwrap();
    } else if sum {
        writeln!(s, "for(uint j=0;j<{}u;++j) {{", e.reduce_len).unwrap();
    }
    let split = e.step[0].unused as usize;
    for (i, step) in e.step[..e.steps as usize].iter().enumerate() {
        if compensated(e) && i == split {
            s.push_str("acc=sum_pair(acc,float3(r0,0,1)); }\n");
            if simd {
                s.push_str("acc=sum_lanes(acc,lanes); if(id.x) return;\n");
            }
            s.push_str("float r0=acc.x*acc.z;\n");
        } else if split > 0 && i == split {
            writeln!(s, "total+=r{}; }}", i - 1).unwrap();
            if simd {
                s.push_str("total=simd_sum(total); if(id.x) return;\n");
            }
            writeln!(s, "float r{}=total;", i - 1).unwrap();
        }
        let a = format!("r{}", step.a);
        let b = format!("r{}", step.b);
        let expr = match step.op {
            0 => format!("{a}+{b}"),
            1 => format!("{a}*{b}"),
            2 => format!("exp({a})"),
            3 => format!("sqrt({a})"),
            4 => format!("1.0f/{a}"),
            5 => {
                let k = step.a as usize;
                let leaf = &e.leaf[k];
                let mut offset = if lookups.iter().any(|l| l.leaf == k) {
                    format!("ulong(row)*stride[{k}] + src{k}")
                } else {
                    address(leaf.start, &leaf.steps, k)
                };
                if sum && (split == 0 || i < split) {
                    write!(offset, " + j*{}u", leaf.reduce_step).unwrap();
                }
                format!("float(in{k}[{offset}])")
            }
            6 => format!("as_type<float>({}u)", step.constant.to_bits()),
            7 => format!("fmax({a},{b})"),
            8 => format!("fmin({a},{b})"),
            9 => format!("{a}<{b}?1.0f:0.0f"),
            10 => format!("{a}=={b}?1.0f:0.0f"),
            11 => format!("{b}==0.0f?-0.0f:{a}"),
            12 => format!("fabs({a})"),
            14 => format!("float(as_type<uint>({a}))"),
            _ => unreachable!("unknown expression instruction"),
        };
        writeln!(s, "float r{i}={expr};").unwrap();
    }
    let mut value = format!("r{}", e.steps - 1);
    if sum && split == 0 {
        writeln!(s, "total+={value}; }}").unwrap();
        if simd {
            s.push_str("total=simd_sum(total); if(id.x) return;\n");
        }
        value = "total".into();
    }
    let index = address(e.out_start, &e.out_steps, n);
    writeln!(s, "out[{index}]={value}; }}").unwrap();
    s
}

// One thread per output of a small dense projection. Larger products
// keep the ordinary Metal matrix path and can fuse subsequent operations.
pub(super) fn product(activation: Option<u32>) -> String {
    let (ty, bias, slot, value) = match activation {
        None => ("uchar", "", 2, "acc"),
        Some(code) => (
            "float",
            "device const float *bias [[buffer(2)]],",
            3,
            match code {
                0 => "1.0f/(1.0f+exp(-z))",
                1 => "z*(1.0f/(1.0f+exp(-z)))",
                _ => "z*z",
            },
        ),
    };
    let z = if activation.is_some() {
        "float z=acc+bias[col];"
    } else {
        ""
    };
    format!("{HEADER}{SIGNATURE}device const {ty} *x [[buffer(0)]], device const float *w [[buffer(1)]], {bias}
    device float *out [[buffer({slot})]],constant uint *p [[buffer({})]], uint tid [[thread_position_in_grid]]) {{
        uint n=p[0], k=p[1], row=(tid/n)%p[2], col=tid%n;
        float acc=0.0f;
        for(uint i=0;i<k;++i) acc+=float(x[ulong(row)*k+i])*w[ulong(i)*n+col];
        {z}
        out[tid]={value};
    }}",slot+1)
}
