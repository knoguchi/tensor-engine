#!/usr/bin/env bash
set -euo pipefail
# Run in the scratch directory alongside engine, llama and packed/.
export GRANITE_Q81=1 GRANITE_CUDA_ONLY=1 GRANITE_CUDA_MIB=6144
read -ra ids <<<"$(head -16 work/benchmarks/granite/tokens.txt | xargs)"
[[ ${#ids[@]} == 256 ]]
case "$1" in
    engine) cmd=(./engine --benchmark packed); exec <packed/weights.bin ;;
    llama) cmd=(./llama "$M" cuda-native) ;;
    *) exit 2 ;;
esac
cmd+=(1 128 "${ids[@]}")
case "$2" in
    timeline)
        nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
            --export=sqlite -o "$1" "${cmd[@]}" ;;
    prefill|decode64)
        profiler=(ncu)
        if [[ ${NCU_ADMIN:-0} == 1 ]]; then
            profiler=(sudo -n GRANITE_Q81=1 GRANITE_CUDA_ONLY=1 GRANITE_CUDA_MIB=6144 /usr/local/cuda/bin/ncu)
        fi
        "${profiler[@]}" --nvtx --nvtx-include "$2/" --cache-control "${CACHE:-all}" --clock-control none \
            --filter-mode per-launch-config --launch-count 1 --graph-profiling node \
            --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy \
            --section LaunchStats --section WarpStateStats --section ComputeWorkloadAnalysis \
            --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active \
            -o "$1-$2-${CACHE:-all}" "${cmd[@]}" ;;
    *) exit 2 ;;
esac
