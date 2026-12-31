//! Measure synchronous graph calls on a CUDA device at several memory budgets.
#[cfg(target_os = "linux")]
mod fusion;
#[cfg(target_os = "linux")]
mod models;
#[cfg(target_os = "linux")]
mod regions;
#[cfg(target_os = "linux")]
mod sweep;

#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    match std::env::args().nth(1).as_deref() {
        Some("--epilogue") => fusion::epilogue(fusion::Sweep::Time),
        Some("--epilogue-trace") => fusion::epilogue(fusion::Sweep::Trace),
        Some("--fusion") => fusion::run(fusion::Sweep::Time),
        Some("--fusion-trace") => fusion::run(fusion::Sweep::Trace),
        Some("--fusion-cost-calibrate") => fusion::priced(fusion::Sweep::Calibrate),
        Some("--fusion-cost") => fusion::priced(fusion::Sweep::Cost),
        Some("--fusion-cost-trace") => fusion::priced(fusion::Sweep::CostTrace),
        Some("--regions") => regions::run(false, false),
        Some("--regions-trace") => regions::run(true, false),
        Some("--auto-regions") => regions::run(false, true),
        Some("--auto-regions-trace") => regions::run(true, true),
        Some("--models") => models::run(),
        Some("--weights") => models::run_weights(models::Sweep::Pricing),
        Some("--weight-bytes") => models::run_weights(models::Sweep::Bytes),
        Some("--weight-frequency") => models::run_weights(models::Sweep::Frequency),
        _ => sweep::run(),
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("The budget benchmark requires Linux and CUDA.");
    std::process::exit(1);
}
