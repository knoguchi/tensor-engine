//! Reference calibration for M4 Pro shared buffers. See tests/placement.rs.
use super::Device;
use objc2_metal::MTLDevice;
use std::sync::{Arc, LazyLock};
use tensor_engine_runtime::{CostModel, DeviceSession, Float64Op};

/// The M4 Pro profile for ordinary host graphs. Other machines can register
/// their own measurements through CostModel::float64_operation.
pub fn m4_pro_float64_costs() -> Arc<CostModel> {
    static MODEL: LazyLock<Arc<CostModel>> = LazyLock::new(|| {
        let mut model = CostModel::default();
        for line in include_str!("m4-pro-f64.csv").lines().skip(1) {
            let (kind, data) = line.split_once(',').expect("calibration record");
            let mut fields = data
                .split(',')
                .map(|x| x.parse::<u64>().expect("nanoseconds or dimension"));
            let [m, k, n, cpu, device] =
                std::array::from_fn(|_| fields.next().expect("five columns"));
            let op = match kind {
                "Copy" => {
                    model.upload(m as usize, cpu);
                    model.download(m as usize, device);
                    continue;
                }
                "Fence" => {
                    model.float64_fence(device);
                    continue;
                }
                "Add" => Float64Op::Add,
                "Sub" => Float64Op::Sub,
                "Mul" => Float64Op::Mul,
                "MatMul" => Float64Op::MatMul,
                "Sum" => Float64Op::Sum,
                "Max" => Float64Op::Max,
                "Min" => Float64Op::Min,
                "Prod" => Float64Op::Prod,
                _ => panic!("unknown calibration kind {kind}"),
            };
            model.float64_operation(op, [m as usize, k as usize, n as usize], cpu, device);
        }
        Arc::new(model)
    });
    MODEL.clone()
}

impl Device {
    /// Select CPU and GPU placements automatically for calibrated host graphs.
    /// Unrecognized devices retain capacity-based placement. For strict GPU
    /// inspection or execution, use DeviceSession::new instead.
    pub fn automatic_session(&mut self) -> DeviceSession<'_, Self> {
        let model = (self.device.name().to_string() == "Apple M4 Pro").then(m4_pro_float64_costs);
        let mut session = DeviceSession::new(self);
        session.set_cost_model(model);
        session
    }
}
