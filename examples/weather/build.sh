#!/bin/sh
set -eu
root=${TE_ROOT:-../..}
libs="-ldl -lpthread -lm"
if [ "$(uname)" = Darwin ]; then
    libs="$libs -framework Foundation -framework Metal -framework MetalPerformanceShaders -lobjc"
fi
cc -O2 -shared -fPIC -I"$root/tensor-engine/include" bridge.c \
    "$root/target/release/libtensor_engine.a" $libs -o bridge.so
if [ "${1:-}" = reference ]; then
    curl -fsSL https://raw.githubusercontent.com/wrf-model/WRF/v4.6.1/phys/module_mp_kessler.F -o kessler.f90
    echo "56935bc95cc72084a37cdaf1b680a6015806daccc48feaf4b3cc6f167653ebfc  kessler.f90" | sha256sum -c -
    "${FC:-gfortran}" -O2 -fPIC -shared kessler.f90 reference.f90 -o reference.so
fi
