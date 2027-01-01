//! Compile the common SM75 modules and the SM80 grouped and BFloat16 products with nvcc.
//!
//! The PTX is embedded in the crate and loaded by the CUDA driver at run time, so the
//! NVIDIA runtime compiler is never loaded. The build needs nvcc: set `NVCC` to its path
//! when it is not in `PATH` or in `/usr/local/cuda/bin`.

use std::path::PathBuf;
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
    println!("cargo:rustc-check-cfg=cfg(te_rocm)");
    for file in [
        "matmul.cu",
        "native_half.cu",
        "dense_mmq.cuh",
        "q81_pack.cuh",
        "grouped_mmq.cuh",
        "grouped.cu",
        "codec.cu",
    ] {
        println!("cargo:rerun-if-changed=kernels/{file}");
    }
    println!("cargo:rerun-if-env-changed=NVCC");

    let nvcc = find_nvcc();
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    std::fs::write(out_dir.join("wide.h"), tensor_engine_core::WIDE_KERNEL).unwrap();
    for (name, arch) in [
        ("matmul", "compute_75"),
        ("codec", "compute_75"),
        ("native_half", "compute_75"),
        ("native_bfloat", "compute_80"),
        ("grouped", "compute_80"),
    ] {
        let ptx = out_dir.join(format!("{name}.ptx"));
        let stem = if name == "native_bfloat" {
            "native_half"
        } else {
            name
        };
        let source = PathBuf::from(format!("kernels/{stem}.cu"));

        // Without nvcc the crate still builds, for checks and tests that do not run a GPU. The device then refuses to open,
        // with an error that names the cause, see `Device::open`.
        if !nvcc.is_file() {
            println!(
                "cargo:warning=nvcc not found at {}: only PascalDevice will be available",
                nvcc.display()
            );
            std::fs::write(&ptx, "").expect("cannot write the empty PTX");
            continue;
        }

        let status = Command::new(&nvcc)
            .arg("-I")
            .arg(&out_dir)
            .args(["-ptx", "-O3", "-arch", arch, "-o"])
            .arg(&ptx)
            .arg(&source)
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
}
