#!/usr/bin/env bash
# Extract only the compiler and simulator needed by this job. No root or GPU.
set -euo pipefail
cd "${RUNNER_TEMP:?}"
download() {
    curl -fsSL --retry 3 -o "$3" "$1"
    echo "$2  $3" | sha256sum --check
}

# The cudanone build includes both driver APIs. Our CUDA crate loads PTX
# through libcuda directly and does not need the CUDA runtime shim.
download https://github.com/pantheongpu/pantheonsim/releases/download/v0.2.3/pantheonsim-0.2.3-linux-x86_64-ubuntu22.04-cudanone-5720ea1f13a9c40df947.tar.gz \
    24a399d10300f975025f54adc75c9c679d3b2126e44bce75715734022ce6fc10 sim.tar.gz
mkdir sim
tar xzf sim.tar.gz -C sim

cuda() {
    local path="$1/linux-x86_64/$1-linux-x86_64-$2-archive.tar.xz"
    download "https://developer.download.nvidia.com/compute/cuda/redist/$path" "$3" cuda.tar.xz
    tar xf cuda.tar.xz -C cuda --strip-components=1
}
rocm() {
    download "https://repo.radeon.com/rocm/apt/6.4.3/pool/main/$1" "$2" sdk.deb
    dpkg-deb -x sdk.deb sdk
}

case "$1" in
    cuda)
        mkdir cuda
        cuda cuda_nvcc 12.6.85 840deff234d9bef20d6856439c49881cb4f29423b214f9ecd2fa59b7ac323817
        cuda cuda_cudart 12.6.77 f74689258a60fd9c5bdfa7679458527a55e22442691ba678dcfaeffbf4391ef9
        cuda cuda_cccl 12.6.77 9c3145ef01f73e50c0f5fcf923f0899c847f487c529817daa8f8b1a3ecf20925
        echo "NVCC=$PWD/cuda/bin/nvcc" >> "$GITHUB_ENV"
        "$PWD/cuda/bin/nvcc" --version
        ;;
    rocm)
        rocm h/hip-dev/hip-dev_6.4.43484.60403-128~24.04_amd64.deb 499326bba8b8e3677dc3f19acc1acec2688770e7d782f282459842a58aba39c9
        rocm h/hipcc/hipcc_1.1.1.60403-128~24.04_amd64.deb 4a0f39a2b68b12b642e3e68049ead8e6fcec3941643f7cc120fba2c4af6d8fcb
        rocm r/rocm-device-libs/rocm-device-libs_1.0.0.60403-128~24.04_amd64.deb d8725204eca0c3e0a23352784e6c93114e980b87be9c1f71c7cf9c1b52121edc
        rocm r/rocm-llvm/rocm-llvm_19.0.0.25224.60403-128~24.04_amd64.deb e48f4f03693dddfd0bfac8b3aa85653db8a40722aba50982a5012380f4911e7e
        export ROCM_PATH="$PWD/sdk/opt/rocm-6.4.3" HIP_PLATFORM=amd
        printf 'ROCM_PATH=%s\nHIP_PLATFORM=amd\n' "$ROCM_PATH" >> "$GITHUB_ENV"
        "$ROCM_PATH/bin/hipcc" --version
        ;;
    *) exit 1 ;;
esac
