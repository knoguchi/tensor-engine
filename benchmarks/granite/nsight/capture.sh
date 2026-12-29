#!/usr/bin/env bash
set -euo pipefail
# Run in the scratch directory alongside engine, llama and packed/.
export GRANITE_Q81=1 GRANITE_CUDA_ONLY=1 GRANITE_CUDA_MIB=6144
prompt=128
extra_metrics=
format=cuda-native
if [[ ${LONG_PREFILL:-0} == 1 ]]; then
    prompt=4096
    extra_metrics=,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ldgsts.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,sm__sass_inst_executed_op_shared_ld.sum,sm__inst_executed_op_ldsm.sum
    extra_metrics+=,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum
    format=cuda-native-flash
    read -ra ids <<<"$(PYTHONPATH=work/benchmarks/granite python3 -B -c 'from prompt_sweep import tokens; import sys; print(*tokens(int(sys.argv[1])))' "$prompt")"
else
    read -ra ids <<<"$(head -16 work/benchmarks/granite/tokens.txt | xargs)"
fi
[[ ${#ids[@]} == $((prompt + 128)) ]]
case "$1" in
    engine) cmd=(./engine --benchmark packed); exec <packed/weights.bin ;;
    llama) cmd=(./llama "$M" "$format") ;;
    *) exit 2 ;;
esac
cmd+=(1 "$prompt" "${ids[@]}")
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
            --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"$extra_metrics" \
            -o "$1-$2-${CACHE:-all}" "${cmd[@]}" ;;
    *) exit 2 ;;
esac
