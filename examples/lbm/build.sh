#!/bin/sh
set -eu
root=${TE_ROOT:-../..}
libs="-ldl -lpthread -lm"
if [ "$(uname)" = Darwin ]; then
    libs="$libs -framework Foundation -framework Metal -framework MetalPerformanceShaders -lobjc"
fi
cc -O2 -shared -fPIC -I"$root/tensor-engine/include" resident.c \
  "$root/target/release/libtensor_engine.a" $libs -o resident.so
