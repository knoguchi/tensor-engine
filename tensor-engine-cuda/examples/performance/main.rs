//! Fixed row partitions. Use benchmarks/performance/run.py to record a run.
#[cfg(target_os = "linux")]
mod cases;

#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    cases::run()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("The CUDA comparison requires Linux.");
    std::process::exit(1);
}
