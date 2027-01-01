//! Ordered feedback on a single resident queue.
use super::{Device, Graph, ResidentOutputs, ResidentPipeline, ResidentStorage};
use std::sync::Arc;
use tensor_engine_core::{ErrorCode, MutableBufferView, TensorBatch, TensorError};

/// A fixed-shape graph. For N initial buffers, the first N inputs and
/// outputs are state, in matching order. The remaining inputs vary by
/// step. Remaining outputs are observations, in graph output order.
pub struct RepeatedRegion<'a> {
    pub id: u64,
    pub graph: Arc<Graph>,
    /// Input metadata only. All buffers, including constants, are resident.
    pub inputs: &'a [TensorBatch<'a>],
    pub rows: usize,
    /// One submission's working set, as in [ResidentPipeline::submit].
    pub working_set: usize,
    /// Positive interval. Sample after each complete interval.
    pub sample_every: usize,
}

/// Queued handles. Finish the pipeline before publishing the result.
pub struct RepeatResult<B> {
    pub completed: usize,
    pub state: Vec<Arc<B>>,
    pub samples: Vec<(usize, Vec<Arc<B>>)>,
}

/// A stop predicate can read a device result without submitting unrelated
/// graphs into the region. Only a read requests a host wait.
pub struct StepBoundary<'a, D: Device>(&'a mut ResidentPipeline<D>);

impl<D: Device> StepBoundary<'_, D> {
    pub fn download_output(
        &mut self,
        buffer: &D::Buffer,
        dst: &mut MutableBufferView<'_>,
    ) -> Result<(), TensorError> {
        self.0.download_output(buffer, dst)
    }
}

impl<D: Device> ResidentPipeline<D>
where
    D::Buffer: ResidentStorage,
{
    /// Resolve once and submit each transition after its predecessor.
    /// Each iterator item supplies only the non-state inputs. Use an empty
    /// slice per step for an autonomous region. Zero steps return the initial
    /// handles. The predicate sees all outputs after each submission and a
    /// one-based step number. Returning true includes that step and its
    /// scheduled sample, without polling the next item. Errors drain the
    /// queue and discard partial results. Retain input handles for retries.
    ///
    /// With the untracked constructor reserve room separately for retained
    /// observations. Prefer [Self::with_shared_budget] to track views.
    pub fn repeat<'s>(
        &mut self,
        region: &RepeatedRegion<'_>,
        initial: &[Arc<D::Buffer>],
        steps: impl IntoIterator<Item = &'s [Arc<D::Buffer>]>,
        mut stop: impl FnMut(
            StepBoundary<'_, D>,
            usize,
            &ResidentOutputs<D::Buffer>,
        ) -> Result<bool, TensorError>,
    ) -> Result<RepeatResult<D::Buffer>, TensorError>
    where
        D::Buffer: 's,
    {
        let n = initial.len();
        let inputs = region.inputs;
        self.with_region(
            region.id,
            region.graph.clone(),
            inputs,
            region.rows,
            |pipe, graph, fusion| {
                crate::check_input_metadata(graph, inputs, region.rows)?;
                if n == 0
                    || n > inputs.len()
                    || n > graph.output_descriptors().len()
                    || region.rows == 0
                    || region.sample_every == 0
                {
                    return Err(TensorError::new(
                        ErrorCode::InvalidGraph,
                        "invalid repeated region state count, row count or sample interval",
                    ));
                }
                if inputs[..n]
                    .iter()
                    .zip(graph.output_descriptors())
                    .any(|(input, out)| input.is_constant || &input.descriptor != out)
                {
                    return Err(TensorError::new(
                        ErrorCode::ShapeMismatch,
                        "state must retain its per-row descriptor",
                    ));
                }
                let sizes = inputs
                    .iter()
                    .map(|x| {
                        x.descriptor
                            .byte_size(if x.is_constant { 1 } else { region.rows })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let check = |values: &[Arc<D::Buffer>], expected: &[usize]| {
                    if values.len() != expected.len()
                        || values
                            .iter()
                            .zip(expected)
                            .any(|(b, &bytes)| b.logical_bytes() != bytes)
                    {
                        return Err(TensorError::new(
                            ErrorCode::InvalidBuffer,
                            "unexpected repeated region buffer count or size",
                        ));
                    }
                    Ok(())
                };
                check(initial, &sizes[..n])?;
                let mut bound = Vec::with_capacity(inputs.len());
                let mut result = RepeatResult {
                    completed: 0,
                    state: initial.to_vec(),
                    samples: Vec::new(),
                };
                for step in steps {
                    check(step, &sizes[n..])?;
                    bound.extend(result.state.iter().chain(step).cloned().map(Some));
                    let mut out = pipe.submit_resolved(
                        None,
                        region.id,
                        graph,
                        fusion,
                        inputs,
                        &bound,
                        &[],
                        region.rows,
                        region.working_set,
                    )?;
                    bound.clear();
                    result.completed += 1;
                    let done = stop(StepBoundary(pipe), result.completed, &out)?;
                    if out.buffers.len() > n && result.completed.is_multiple_of(region.sample_every)
                    {
                        result
                            .samples
                            .push((result.completed, out.buffers.split_off(n)));
                    }
                    out.buffers.truncate(n);
                    result.state = out.buffers;
                    if done {
                        break;
                    }
                }
                Ok(result)
            },
        )
    }
}
