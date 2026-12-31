//! Single-operation placement calibration. See benchmarks/performance/costs.py.
#[cfg(target_os = "linux")]
mod measure;

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    measure::run()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("CUDA cost calibration requires Linux.");
    std::process::exit(1);
}
