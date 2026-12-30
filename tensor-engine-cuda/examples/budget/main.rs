//! Measure synchronous graph calls on a CUDA device at several memory budgets.
#[cfg(target_os = "linux")]
mod models;
#[cfg(target_os = "linux")]
mod sweep;

#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    match std::env::args().nth(1).as_deref() {
        Some("--models") => models::run(),
        Some("--weights") => models::run_weights(false),
        Some("--weight-bytes") => models::run_weights(true),
        _ => sweep::run(),
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("The budget benchmark requires Linux and CUDA.");
    std::process::exit(1);
}
