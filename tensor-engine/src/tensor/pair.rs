//! Join adjacent loop submissions across an unobserved state boundary.
use tensor_engine_core::TensorDescriptor;
use tensor_engine_ir::{Cardinality, Graph, GraphBuilder, Loop, Node, ResolvedGraph, Source};

pub(super) fn plan(
    first: &ResolvedGraph<'_>,
    repeat: &Loop,
    limit: u32,
    types: &[TensorDescriptor],
) -> Option<Graph> {
    let graph = first.graph();
    if repeat.until.is_some()
        || !limit.is_multiple_of(2)
        || !repeat.collect_every.get().is_multiple_of(2)
        || graph.nodes().count() > 4096
        || repeat.states.is_empty()
    {
        return None;
    }
    let mut b = GraphBuilder::new();
    let mut args: Vec<_> = graph
        .inputs()
        .iter()
        .map(|&id| b.input(graph.value_type(id).clone(), graph.cardinality(id)))
        .collect();
    let middle = b.append_graph(graph, &args).ok()?;
    // State slots are the last per-row inputs. Forward all of them
    // simultaneously, including when two slots read the same producer.
    let states = graph
        .inputs()
        .iter()
        .enumerate()
        .filter(|&(_, &id)| graph.cardinality(id) == Cardinality::PerRow)
        .rev()
        .take(repeat.states.len());
    for ((slot, _), &source) in states.zip(repeat.next.iter().rev()) {
        let Source::Output(index) = source else {
            return None;
        };
        if types[slot] != first.output_descriptors()[index] {
            return None;
        }
        args[slot] = middle[index];
    }
    let outputs = b.append_graph(graph, &args).ok()?;
    let combined = b.finish(outputs).ok()?;
    // Do not discard a potentially failing operation on the skipped
    // sample. Only allow a dead reshape of a still-live state.
    for (&id, &old) in middle.iter().zip(graph.outputs()) {
        if !combined.is_required(id)
            && !matches!(graph.node(old),
            Node::Reshape { input, .. } if graph.outputs().iter().zip(&middle)
                .any(|(src, &mapped)| src == input && combined.is_required(mapped)))
        {
            return None;
        }
    }
    let resolved = combined.resolve(types).ok()?;
    if first.output_descriptors() != resolved.output_descriptors() {
        return None;
    }
    Some(combined)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor_engine_core::DType;
    use tensor_engine_ir::Program;

    #[test]
    fn fuse_only_at_unobserved_fixed_shape_steps() {
        let p: Program = "(graph (shared links UInt32) (shared inlet Float32)
            (per_row initial Float32) (loop 10 ((f initial))
            (let* ((s (gather (concat f inlet 0) links 0))
                   (updated (concat (slice s 0 0 2) (slice s 0 2 2) 0)))
             (next updated) (collect (every 8 last) (reshape updated 1 4)))))"
            .parse()
            .unwrap();
        let types = [
            TensorDescriptor::new(DType::UInt32, [4]),
            TensorDescriptor::new(DType::Float32, [1]),
            TensorDescriptor::new(DType::Float32, [4]),
            TensorDescriptor::new(DType::Float32, [4]),
        ];
        let step = p.graph.resolve(&types).unwrap();
        let mut repeat = p.repeat.unwrap();
        let paired = plan(&step, &repeat, 10, &types).unwrap();
        assert_eq!(paired.inputs().len(), 4);
        assert_eq!(
            paired
                .nodes()
                .filter(|(id, n)| paired.is_required(*id) && matches!(n, Node::Gather { .. }))
                .count(),
            2
        );
        assert!(plan(&step, &repeat, 9, &types).is_none());
        repeat.collect_every = 3u32.try_into().unwrap();
        assert!(plan(&step, &repeat, 10, &types).is_none());
        repeat.collect_every = 2u32.try_into().unwrap();
        repeat.until = Some(0);
        assert!(plan(&step, &repeat, 10, &types).is_none());
    }

    #[test]
    fn never_elide_a_checked_unsampled_result() {
        let p: Program = "(graph (per_row links UInt32) (per_row initial Float32)
            (loop 4 ((f initial)) (let* ((s (add f 1.0)))
              (next s) (collect (every 2) (gather s links 0)))))"
            .parse()
            .unwrap();
        let types = [
            TensorDescriptor::new(DType::UInt32, [2]),
            TensorDescriptor::new(DType::Float32, [2]),
            TensorDescriptor::new(DType::Float32, [2]),
        ];
        let step = p.graph.resolve(&types).unwrap();
        assert!(plan(&step, p.repeat.as_ref().unwrap(), 4, &types).is_none());
    }
}
