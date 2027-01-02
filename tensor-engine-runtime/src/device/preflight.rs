//! Capacity-based planning for explicit host-to-host backend calls.
use super::*;
use tensor_engine_core::DType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fallback {
    Unsupported,
    Budget,
}

#[derive(Debug, Clone)]
pub struct BackendStep {
    pub id: ValueId,
    pub operator: &'static str,
    pub dtype: DType,
    pub input_dtype: Option<DType>,
    /// Payload copies before this operation, excluding final host exports.
    pub uploaded: usize,
    pub downloaded: usize,
    pub fused: Option<&'static str>,
    /// None means a device kernel was selected.
    pub fallback: Option<Fallback>,
}

/// A serial host-I/O plan. Transfers include spills and final exports.
/// Aliases, dead nodes and operations absorbed by fusion are not steps.
pub struct BackendPlan<'s, 'g, 'd, D: Device> {
    session: &'s mut DeviceSession<'d, D>,
    plan: Plan<'g>,
    rows: usize,
    budget: usize,
    constants: Vec<bool>,
    steps: Vec<BackendStep>,
    resources: crate::DeviceResources,
}

impl<'d, D: Device> DeviceSession<'d, D> {
    /// Inspect a cold, unkeyed call using the installed fusion provider.
    /// Only input metadata is read. Use a fresh session for this path so
    /// calibrated, tiled or reordered execution cannot change the forecast.
    pub fn prepare_backend<'s, 'g>(
        &'s mut self,
        graph: &'g ResolvedGraph<'g>,
        inputs: &[TensorBatch<'_>],
        rows: usize,
        budget: usize,
    ) -> Result<BackendPlan<'s, 'g, 'd, D>, TensorError> {
        if !self.cache.weights.is_empty()
            || self.costs.is_some()
            || self.branch_overlap
            || self.shared_aliases.is_some()
            || !self.host_inputs.is_empty()
            || self.matmul_tiling
            || self.k_tiling
            || self.input_prefetch_limit != 0
            || self.prefetch_limit != 0
        {
            return Err(TensorError::new(
                ErrorCode::InputMismatch,
                "backend inspection requires a fresh capacity-based session",
            ));
        }
        crate::check_input_metadata(graph, inputs, rows)?;
        let budget = budget.min(self.budget_limit);
        let plan = self.build_plan(graph, inputs, rows, budget, false, None, None)?;
        let ir = graph.graph();
        let placement = Placement::<()>::new(ir, &plan, budget);
        let mut dependencies = vec![Vec::new(); plan.storage.len()];
        let mut workspace = vec![None; plan.storage.len()];
        let mut order = Vec::new();
        let mut steps = Vec::new();
        for (id, node) in ir.nodes().filter(|_| rows != 0) {
            let i = id.index();
            if !ir.is_required(id) || plan.skip[i] {
                continue;
            }
            let reads = plan.reads(id, node);
            let fused = plan.fused.get(i).and_then(Option::as_ref);
            let required = if fused.is_some() {
                Some(0)
            } else {
                kernel_workspace(self.device, &plan, inputs, id, node, rows)?
            };
            let fallback = match required {
                None => Some(Fallback::Unsupported),
                Some(w) if budget == 0 || placement.room(&reads, plan.byte_len[i], w).is_none() => {
                    Some(Fallback::Budget)
                }
                Some(w) => {
                    workspace[i] = Some(w);
                    None
                }
            };
            order.push(id);
            dependencies[i] = reads;
            steps.push(BackendStep {
                id,
                input_dtype: node
                    .operands()
                    .next()
                    .and_then(|v| graph.descriptor(v))
                    .map(|d| d.dtype),
                uploaded: 0,
                downloaded: 0,
                operator: tensor_engine_ir::operator_name(graph.node(id)),
                dtype: graph
                    .descriptor(id)
                    .ok_or_else(|| internal(id, "missing type"))?
                    .dtype,
                fused: fused.map(|f| f.name),
                fallback,
            });
        }
        let traffic = placement.replay(
            &plan,
            &order,
            &dependencies,
            &workspace,
            &|_| false,
            None,
            |i, up, down| {
                // A per-step overflow also overflows the checked totals below.
                steps[i].uploaded = up as usize;
                steps[i].downloaded = down as usize;
            },
        );
        let overflow =
            |_| TensorError::new(ErrorCode::SizeOverflow, "backend transfer bytes overflow");
        let mut resources = traffic.stats;
        resources.cpu_steps = steps.iter().filter(|step| step.fallback.is_some()).count();
        resources.gpu_steps = steps.len() - resources.cpu_steps;
        resources.fused_steps = steps
            .iter()
            .filter(|step| step.fallback.is_none() && step.fused.is_some())
            .count();
        resources.uploaded_bytes = traffic.up.try_into().map_err(overflow)?;
        resources.downloaded_bytes = traffic.down.try_into().map_err(overflow)?;
        if rows == 0 {
            resources = Default::default();
        }
        Ok(BackendPlan {
            session: self,
            plan,
            rows,
            budget,
            steps,
            resources,
            constants: inputs.iter().map(|b| b.is_constant).collect(),
        })
    }
}

impl<D: Device> BackendPlan<'_, '_, '_, D> {
    pub fn into_steps(self) -> Vec<BackendStep> {
        self.steps
    }

    pub fn steps(&self) -> &[BackendStep] {
        &self.steps
    }
    pub fn resources(&self) -> crate::DeviceResources {
        self.resources
    }
    /// Reject before submitting any work, even for a late CPU step.
    pub fn require_device(&self) -> Result<(), TensorError> {
        for step in &self.steps {
            if let Some(reason) = step.fallback {
                return Err(TensorError::new(
                    ErrorCode::ResourceExhausted,
                    format!(
                        "CPU fallback forbidden at node {} ({} {:?}): {reason:?}",
                        step.id.index(),
                        step.operator,
                        step.dtype
                    ),
                ));
            }
        }
        Ok(())
    }
    /// Run exactly the inspected plan. Strict mode still permits data
    /// transfers, host I/O and metadata-only views.
    pub fn execute(
        &mut self,
        inputs: &[TensorBatch<'_>],
        outputs: &mut [TensorBatchOutput<'_>],
        strict: bool,
    ) -> Result<(), TensorError> {
        if strict {
            self.require_device()?;
        }
        let graph = self.plan.graph;
        if check_outputs(graph, outputs)? != self.rows
            || !inputs
                .iter()
                .map(|x| x.is_constant)
                .eq(self.constants.iter().copied())
        {
            return Err(TensorError::new(
                ErrorCode::InputMismatch,
                "batch changed after backend inspection",
            ));
        }
        check_inputs::<()>(graph, inputs, &[], self.rows)?;
        self.session.begin_host(self.budget);
        self.session.finish(self.budget, |s| {
            if self.rows == 0 {
                return Ok(());
            }
            s.run_plan(
                &self.plan,
                inputs,
                &[],
                outputs,
                None,
                self.rows,
                self.budget,
                strict,
                None,
                None,
            )
        })
    }
}
