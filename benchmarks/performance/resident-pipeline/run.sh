#!/bin/sh
# Run in a scratch directory with instrumented before and after binaries.
set -eu
model=${1:?Path to Wide checkpoint required}
unset TE_METAL_TIMELINE
for n in 32 128; do
    ids=$(awk -v n="$n" 'BEGIN {for (i=0;i<n+16;i++) printf "%d ", (4+17*i)%8191}')
    for variant in before after; do
        TE_METAL_TIMELINE=1 "./$variant" "$model" "$ids" --ids --bench "$n" 4 --device metal \
            >"$variant$n.trace" 2>"$variant$n.log"
    done
    if [ "$n" = 32 ]; then
        first=after
        second=before
    else
        first=before
        second=after
    fi
    "./$first" "$model" "$ids" --ids --bench "$n" 6 --device metal >"first$n.txt" 2>"first$n.err"
    "./$second" "$model" "$ids" --ids --bench "$n" 6 --device metal >"second$n.txt" 2>"second$n.err"
done
