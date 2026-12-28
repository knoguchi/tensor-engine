use std::{env, path::PathBuf, process::Command};

fn main() {
    if env::var_os("CARGO_FEATURE_CUDA").is_none()
        || env::var("CARGO_CFG_TARGET_OS").unwrap() != "linux"
    {
        return;
    }
    println!("cargo:rerun-if-changed=kernels/granite.cu");
    println!("cargo:rerun-if-changed=kernels/decode_attention.cuh");
    println!("cargo:rerun-if-changed=kernels/prefill_attention.cuh");
    println!("cargo:rerun-if-changed=kernels/flash_attention.cuh");
    println!("cargo:rerun-if-changed=kernels/activations.cuh");
    println!("cargo:rerun-if-changed=kernels/q8.cuh");
    println!("cargo:rerun-if-changed=kernels/q81.cuh");
    println!("cargo:rerun-if-changed=kernels/expert_mmq.cuh");
    println!("cargo:rerun-if-changed=kernels/dense_mmq.cuh");
    println!("cargo:rerun-if-env-changed=NVCC");
    let nvcc = env::var_os("NVCC")
        .map(PathBuf::from)
        .or_else(|| {
            env::split_paths(&env::var_os("PATH")?)
                .map(|p| p.join("nvcc"))
                .find(|p| p.is_file())
        })
        .unwrap_or_else(|| "/usr/local/cuda/bin/nvcc".into());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("granite.ptx");
    if !nvcc.is_file() {
        println!("cargo:warning=nvcc unavailable, CUDA fusion disabled");
        std::fs::write(out, "").unwrap();
        return;
    }
    assert!(
        Command::new(nvcc)
            .args([
                "-ptx",
                "-O3",
                "-arch=compute_75",
                "--fmad=false",
                "kernels/granite.cu",
                "-o"
            ])
            .arg(out)
            .status()
            .expect("run nvcc")
            .success(),
        "failed to compile Granite kernels"
    );
}
