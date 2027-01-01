//! Composition takes place before dispatch. Only private, immutable edges
//! can be wired through a boundary. No device handles are captured.
use super::*;

fn invalid(message: &'static str) -> TensorError {
    TensorError::new(ErrorCode::InvalidGraph, message)
}

impl GraphBuilder {
    /// Append a pure graph at the specified input bindings and return its
    /// output IDs in declaration order. The caller can export any of those
    /// IDs or use them as inputs of another graph. Errors leave this builder
    /// unchanged. Resolve input-dependent slice extents before composition.
    pub fn append_graph(
        &mut self,
        graph: &Graph,
        inputs: &[ValueId],
    ) -> Result<Vec<ValueId>, TensorError> {
        if graph.inputs.len() != inputs.len() {
            return Err(invalid("wrong submission input count"));
        }
        let mut ids = vec![None; graph.values.len()];
        for (&old, &new) in graph.inputs.iter().zip(inputs) {
            let bound = self.get(new)?;
            let required = graph.value_type(old);
            if bound.cardinality != graph.cardinality(old)
                || bound.ty.dtype != required.dtype
                || bound.ty.encoding != required.encoding
                || (required.shape != ShapeConstraint::Unknown && required.shape != bound.ty.shape)
            {
                return Err(invalid("incompatible submission binding"));
            }
            ids[old.index()] = Some(new);
        }
        let checkpoint = self.values.len();
        let result = (|| {
            for (id, node) in graph.nodes() {
                if !graph.is_required(id) || matches!(node, Node::Input { .. }) {
                    continue;
                }
                if let Node::Slice { start, len, .. } = node
                    && !matches!((start, len), (Extent::Fixed(_), Extent::Fixed(_)))
                {
                    return Err(invalid("submission requires fixed slice extents"));
                }
                let node = crate::stages::rewrite(node.clone(), &ids)
                    .ok_or_else(|| invalid("unbound submission operand"))?;
                ids[id.index()] = Some(self.operator(node)?);
            }
            graph
                .outputs
                .iter()
                .map(|id| ids[id.index()].ok_or_else(|| invalid("unbound submission output")))
                .collect()
        })();
        if result.is_err() {
            self.values.truncate(checkpoint);
        }
        result
    }
}

impl Graph {
    /// Join consecutive pure submissions before either is executed. Each
    /// consumer input is a producer output index (Some) or a new external
    /// input (None). Bind producer inputs first, then new inputs in order.
    /// Consumer outputs come first, followed by the requested producer
    /// outputs. Every producer result must be read or explicitly retained.
    ///
    /// Use separate submissions for an intermediate observation, update,
    /// cancellation point or host decision. A retained result is available
    /// only after the joint execution. No pending submission survives a call.
    pub fn fuse_submissions(
        self,
        consumer: &Graph,
        links: &[Option<usize>],
        retain: &[usize],
    ) -> Result<Self, TensorError> {
        if links.len() != consumer.inputs.len() {
            return Err(invalid("wrong submission link count"));
        }
        let mut builder = GraphBuilder {
            values: self.values,
            inputs: self.inputs,
        };
        let mut bindings = Vec::with_capacity(links.len());
        let mut connected = false;
        for (&id, &link) in consumer.inputs.iter().zip(links) {
            let value = match link {
                Some(index) => {
                    connected |= consumer.is_required(id);
                    *self
                        .outputs
                        .get(index)
                        .ok_or_else(|| invalid("unknown producer output"))?
                }
                None => builder.input(consumer.value_type(id).clone(), consumer.cardinality(id)),
            };
            bindings.push(value);
        }
        if !connected {
            return Err(invalid("no live submission link"));
        }
        let mut outputs = builder.append_graph(consumer, &bindings)?;
        for &index in retain {
            outputs.push(
                *self
                    .outputs
                    .get(index)
                    .ok_or_else(|| invalid("unknown retained output"))?,
            );
        }
        let fused = builder.finish(outputs)?;
        if self.outputs.iter().any(|&id| !fused.is_required(id)) {
            return Err(invalid("unobserved producer output must be retained"));
        }
        Ok(fused)
    }
}
