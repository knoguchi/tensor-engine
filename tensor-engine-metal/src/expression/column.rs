//! One SIMD group reads one selected bank row for each output scalar.
use super::*;
use tensor_engine_core::DType;
use tensor_engine_ir::Node;

pub(super) fn select(g: &ResolvedGraph<'_>, id: ValueId) -> Option<(Replacement, MetalKernel)> {
    let Node::MatMul { lhs, rhs } = *g.node(id) else {
        return None;
    };
    let Node::Gather {
        input,
        indices,
        axis: 0,
    } = *g.node(lhs)
    else {
        return None;
    };
    let w = g.descriptor(input)?;
    let ids = g.descriptor(indices)?;
    let x = g.descriptor(rhs)?;
    let dst = g.descriptor(id)?;
    if [w, ids, x, dst].map(|d| d.plain())
        != [
            DType::Float32,
            DType::UInt32,
            DType::Float32,
            DType::Float32,
        ]
        .map(Some)
    {
        return None;
    }
    let &[matrices, rows, k] = w.shape.as_slice() else {
        return None;
    };
    let &[n] = ids.shape.as_slice() else {
        return None;
    };
    if [matrices, rows, k, n].contains(&0) || dst.shape != [n, rows, 1] {
        return None;
    }
    let stride = if x.shape == [k, 1] || x.shape == [1, k, 1] {
        0
    } else if x.shape == [n, k, 1] {
        k
    } else {
        return None;
    };
    let args = [
        matrices.try_into().ok()?,
        rows.try_into().ok()?,
        k.try_into().ok()?,
        stride.try_into().ok()?,
    ];
    Some((
        Replacement {
            name: "SelectedColumn",
            inputs: vec![input, indices, rhs],
        },
        MetalKernel::Column(args),
    ))
}

pub(super) const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void fused(device const float *bank [[buffer(0)]],
                  device const uint *ids [[buffer(1)]],
                  device const float *x [[buffer(2)]],
                  device float *out [[buffer(3)]],
                  device atomic_uint &invalid [[buffer(4)]],
                  constant uint4 &p [[buffer(5)]],
                  uint2 tid [[thread_position_in_grid]],
                  uint lanes [[threads_per_simdgroup]]) {
    uint dst=tid.y, item=dst/p.y, row=dst%p.y;
    uint id=ids[item];
    if(id>=p.x) {
        if(!tid.x) {
            if(!row) atomic_store_explicit(&invalid,1u,memory_order_relaxed);
            out[dst]=0.0f;
        }
        return;
    }
    bank+=(id*p.y+row)*p.z;
    x+=item*p.w;
    float v=0;
    for(uint i=tid.x;i<p.z;i+=lanes) v=fma(bank[i],x[i],v);
    float sum=simd_sum(v);
    if(!tid.x) out[dst]=sum;
}
"#;
