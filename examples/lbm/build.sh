#!/bin/sh
set -eu
root=${TE_ROOT:-../..}
cc -O2 -shared -fPIC -I"$root/tensor-engine/include" resident.c \
  "$root/target/release/libtensor_engine.a" -ldl -lpthread -lm -o resident.so
