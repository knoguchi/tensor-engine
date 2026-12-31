use std::{env, path::PathBuf, process::Command};

fn main() {
    if env::var_os("CARGO_FEATURE_CUDA").is_none()
        || env::var("CARGO_CFG_TARGET_OS").unwrap() != "linux"
    {
        return;
    }

    println!("cargo:rerun-if-changed=kernels/decode_attention.cuh");
    println!("cargo:rerun-if-changed=kernels/partitioned_attention.cuh");
    println!("cargo:rerun-if-changed=kernels/prefill_attention.cuh");
    println!("cargo:rerun-if-changed=kernels/flash_attention.cuh");
    println!("cargo:rerun-if-changed=kernels/activations.cuh");
    println!("cargo:rerun-if-changed=kernels/q8.cuh");
    println!("cargo:rerun-if-changed=kernels/q81.cuh");
    println!("cargo:rerun-if-changed=kernels/expert_mmq.cuh");
    println!("cargo:rerun-if-changed=../tensor-engine-cuda/kernels/grouped_mmq.cuh");
    println!("cargo:rerun-if-changed=../tensor-engine-cuda/kernels/q81_pack.cuh");
    println!("cargo:rerun-if-env-changed=NVCC");
    let nvcc = env::var_os("NVCC")
        .map(PathBuf::from)
        .or_else(|| {
            env::split_paths(&env::var_os("PATH")?)
                .map(|p| p.join("nvcc"))
                .find(|p| p.is_file())
        })
        .unwrap_or_else(|| "/usr/local/cuda/bin/nvcc".into());
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    if !nvcc.is_file() {
        println!("cargo:warning=nvcc unavailable, CUDA fusion disabled");
    }
    for (name, arch) in [("granite", "compute_75"), ("expert_sm80", "compute_80")] {
        let source = format!("kernels/{name}.cu");
        println!("cargo:rerun-if-changed={source}");
        let out = dir.join(format!("{name}.ptx"));
        if !nvcc.is_file() {
            std::fs::write(out, "").unwrap();
            continue;
        }
        assert!(
            Command::new(&nvcc)
                .args(["-ptx", "-O3", "-arch", arch, "--fmad=false", &source, "-o"])
                .arg(out)
                .status()
                .expect("run nvcc")
                .success(),
            "failed to compile {source}"
        );
    }
}
