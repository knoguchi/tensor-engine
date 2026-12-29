//! Compiles the kernels in `kernels/matmul.cu` to PTX with nvcc, when the crate is built.
//!
//! The PTX is embedded in the crate and loaded by the CUDA driver at run time, so the
//! NVIDIA runtime compiler is never loaded. The build needs nvcc: set `NVCC` to its path
//! when it is not in `PATH` or in `/usr/local/cuda/bin`.

use std::path::{Path, PathBuf};
use std::process::Command;

fn find_nvcc() -> PathBuf {
    if let Some(path) = std::env::var_os("NVCC") {
        return PathBuf::from(path);
    }
    let in_path = std::env::var_os("PATH")
        .into_iter()
        .flat_map(|paths| std::env::split_paths(&paths).collect::<Vec<_>>())
        .map(|dir| dir.join("nvcc"))
        .find(|candidate| candidate.is_file());
    in_path.unwrap_or_else(|| PathBuf::from("/usr/local/cuda/bin/nvcc"))
}

fn main() {
    for file in ["matmul.cu", "dense_mmq.cuh", "q81_pack.cuh"] {
        println!("cargo:rerun-if-changed=kernels/{file}");
    }
    println!("cargo:rerun-if-env-changed=NVCC");

    let nvcc = find_nvcc();
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let ptx = out_dir.join("matmul.ptx");
    let source = Path::new("kernels/matmul.cu");

    // Without nvcc the crate still builds, for checks and tests that do not run a GPU. The device then refuses to open,
    // with an error that names the cause, see `Device::open`.
    if !nvcc.is_file() {
        println!(
            "cargo:warning=nvcc not found at {}: the CUDA kernels are not compiled, and the CUDA device cannot be opened",
            nvcc.display()
        );
        std::fs::write(&ptx, "").expect("cannot write the empty PTX");
        return;
    }

    // compute_75 PTX runs on every NVIDIA GPU from Turing on: the driver compiles it for the device.
    let status = Command::new(&nvcc)
        .args(["-ptx", "-O3", "-arch=compute_75", "-o"])
        .arg(&ptx)
        .arg(source)
        .status()
        .unwrap_or_else(|e| {
            panic!(
                "cannot run nvcc at {}: {e}; set NVCC to its path",
                nvcc.display()
            )
        });
    assert!(
        status.success(),
        "nvcc failed to compile {}",
        source.display()
    );
}
