#!/usr/bin/env bash
# Runs the hardware tests against the simulator's driver libraries.
set -euo pipefail
sim=$(cd "${1:?pass the PantheonSim library directory}" && pwd)
cd "$(dirname "$0")/.."
case "${2:?pass a GPU profile}" in
    mi300x) backend=rocm; export HIP_ARCH=gfx942 ;;
    rx6900xt) backend=rocm; export HIP_ARCH=gfx1030 ;;
    t4|a100|h100|rtx3060|l40s) backend=cuda ;;
    *) echo "Unknown profile $2" >&2; exit 1 ;;
esac
if [[ $backend == rocm ]]; then
    driver=libamdhip64.so
    export VGPU_GPU="amd/$2" TENSOR_ENGINE_ROCM_DISABLE_BLAS=1
else
    driver=libcuda.so
    export VGPU_GPU="nvidia/$2"
fi
[[ -f $sim/$driver ]] || { echo "Missing $sim/$driver" >&2; exit 1; }
export VGPU_PRIVATE=1 LD_LIBRARY_PATH="$sim${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "Testing $VGPU_GPU with $driver"

# Cargo exits successfully even if a filter selects no tests.
log=$(mktemp)
trap 'rm -f "$log"' EXIT
suite() {
    local minimum=$1 package=$2 test=$3
    shift 3
    local args=(--test "$test")
    if [[ $test == lib ]]; then args=(--lib); fi
    if [[ $package == tensor-engine ]]; then args+=(--features "$backend"); fi
    if [[ $package == tensor-engine-llm && $test == lib ]]; then args+=(--features "qwen4,$backend"); fi
    cargo test --locked -p "$package" "${args[@]}" -- --ignored --test-threads=1 "$@" | tee "$log"
    awk -v n="$minimum" '/^test result: ok\./ {passed += $4} END {exit !(passed >= n)}' "$log" ||
        { echo "Expected at least $minimum passing tests in $package/$test" >&2; exit 1; }
}

if [[ $backend == rocm ]]; then
    suite 5 tensor-engine-rocm lib
    suite 11 tensor-engine-rocm parity codec::blocks_of_clickhouse_decode_to_their_values \
        graph_pipeline:: matmul::grouped_q81_device_feeds_graph_reduction \
        operators::chains_of_operations_are_fused selected:: types::widened_arithmetic
    suite 1 tensor-engine-llm granite rocm_granite
    suite 1 tensor-engine-llm lib rocm_budget_and_replay
    suite 2 tensor-engine transpose_fusion --skip measure
    suite 1 tensor-engine stencil_fusion --skip measure
    suite 2 tensor-engine rms_fusion --skip measure
    suite 2 tensor-engine explicit_scan --skip measure
    suite 5 tensor-engine resident_pool --skip measure
    cargo run --locked -p tensor-engine-rocm --example rocm-bench -- --smoke
else
    suite 1 tensor-engine-cuda matmul exact_for_small_integers
    suite 1 tensor-engine-cuda selected selected_vectors_repeated_indices_and_budget_boundary
    suite 1 tensor-engine-cuda operators chains_of_operations_are_fused
    suite 1 tensor-engine-cuda types widened_arithmetic
    suite 1 tensor-engine-cuda codec blocks_of_clickhouse_decode_to_their_values
    # The v0.2.3 driver returns CUDA_ERROR_NOT_SUPPORTED for stream capture.
    # Exercise ordinary graphs below and keep capture/replay on HIP.
    suite 1 tensor-engine-cuda matmul grouped_q81_device_feeds_graph_reduction
fi
suite 2 tensor-engine automatic_scan
suite 8 tensor-engine gpu_graph
suite 3 tensor-engine model gpu_gives_the_cpu_results double_shared_input_on_device duplicate_and_reshaped_outputs
