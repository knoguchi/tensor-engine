//! Separate warm runs for operator attribution. No tracing during speed trials.
use std::{
    collections::BTreeMap,
    error::Error,
    fs::File,
    io::{BufWriter, Write},
};
use tensor_engine_ir::Node;
use tensor_engine_llm::Granite;

#[derive(Default)]
struct Total {
    calls: usize,
    ns: u128,
    up: usize,
    down: usize,
}

fn name(node: &Node, selected: bool) -> String {
    match node {
        Node::MatMul { .. } if selected => "SelectedMatMul",
        Node::MatMul { .. } => "MatMul",
        Node::Binary { op, .. } => return format!("{op:?}"),
        Node::Unary { op, .. } => return format!("{op:?}"),
        Node::ReduceSum { .. } => "ReduceSum",
        Node::Softmax { .. } => "Softmax",
        Node::Concat { .. } => "Concat",
        Node::Slice { .. } => "Slice",
        Node::Transpose { .. } => "Transpose",
        Node::Gather { .. } => "Gather",
        Node::Scalar { .. } => "Scalar",
        Node::Dequantize { .. } => "Dequantize",
        Node::TopKValues { .. } => "TopKValues",
        Node::TopKIndices { .. } => "TopKIndices",
        _ => "Other",
    }
    .into()
}

pub fn write(
    file: File,
    model: &Granite,
    gpu: &mut tensor_engine_cuda::Device,
    budgets: &[usize],
    prompt: usize,
    tokens: &[u32],
) -> Result<(), Box<dyn Error>> {
    let mut out = BufWriter::new(file);
    writeln!(
        out,
        "budget_bytes,phase,node,op,device,calls,elapsed_ns,h2d_bytes,d2h_bytes"
    )?;
    for &budget in std::iter::once(&0).chain(budgets) {
        let mut session = model.cuda_session(gpu)?;
        session.step(&tokens[..prompt], budget)?;
        session.reset();
        session.set_profiling(true);
        let mut totals = BTreeMap::new();
        for (step, batch) in std::iter::once(&tokens[..prompt])
            .chain(tokens[prompt..].chunks(1))
            .enumerate()
        {
            session.step(batch, budget)?;
            let phase = if step == 0 { "prefill" } else { "decode" };
            for event in session.profile() {
                let device = if event.on_device { "CUDA" } else { "CPU" };
                let key = (phase, event.id.index(), device, event.kernel);
                let (_, total) = totals.entry(key).or_insert_with(|| {
                    (
                        event
                            .fused
                            .or(event.kernel)
                            .map(str::to_owned)
                            .unwrap_or_else(|| {
                                name(model.session_graph().node(event.id), event.selected)
                            }),
                        Total::default(),
                    )
                });
                total.calls += 1;
                total.ns += event.elapsed.as_nanos();
                total.up += event.uploaded;
                total.down += event.downloaded;
            }
        }
        for ((phase, node, device, _), (op, t)) in totals {
            writeln!(
                out,
                "{budget},{phase},{node},{op},{device},{},{},{},{}",
                t.calls, t.ns, t.up, t.down
            )?;
        }
    }
    out.flush()?;
    Ok(())
}
