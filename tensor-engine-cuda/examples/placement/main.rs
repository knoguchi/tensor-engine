#[cfg(target_os = "linux")]
mod bench;
#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    bench::run()
}
#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("CUDA placement comparison requires Linux.");
    std::process::exit(1);
}
