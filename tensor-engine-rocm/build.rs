use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(te_rocm)");
    println!("cargo:rustc-cfg=te_rocm");
    for var in ["HIPCC", "ROCM_PATH", "HIP_ARCH", "PATH"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=shared/kernels");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    std::fs::write(out.join("wide.h"), tensor_engine_core::WIDE_KERNEL).unwrap();
    let compiler = env::var_os("HIPCC")
        .map(PathBuf::from)
        .or_else(|| {
            env::split_paths(&env::var_os("PATH")?)
                .map(|p| p.join("hipcc"))
                .find(|p| p.is_file())
        })
        .unwrap_or_else(|| {
            PathBuf::from(env::var_os("ROCM_PATH").unwrap_or_else(|| "/opt/rocm".into()))
                .join("bin/hipcc")
        });
    for name in ["matmul", "codec"] {
        let binary = out.join(format!("{name}.hsaco"));
        if !compiler.is_file()
            && env::var_os("HIPCC").is_none()
            && env::var_os("HIP_ARCH").is_none()
        {
            println!("cargo:warning=hipcc unavailable, ROCm {name} kernels disabled");
            std::fs::write(binary, []).unwrap();
            continue;
        }
        let mut cmd = Command::new(&compiler);
        cmd.args(["--genco", "-O3", "-std=c++17", "-I"])
            .arg(&out)
            .args(["-I", "kernels", "-I", "shared/kernels"]);
        if let Ok(arch) = env::var("HIP_ARCH") {
            // An explicit single target can be loaded as a raw AMDGPU ELF
            // by both the HIP runtime and CPU simulators.
            cmd.arg("--no-gpu-bundle-output")
                .arg(format!("--offload-arch={arch}"));
        }
        assert!(
            cmd.arg(format!("kernels/{name}.hip"))
                .arg("-o")
                .arg(binary)
                .status()
                .expect("run hipcc")
                .success(),
            "hipcc failed for {name}"
        );
    }
}
