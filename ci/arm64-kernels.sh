#!/usr/bin/env bash
# Run from the workspace root. Optional Linux profiles use qemu-user.
set -euo pipefail
case "$(uname -m)" in
    arm64|aarch64) ;;
    *) echo "Expected an ARM64 host" >&2; exit 1 ;;
esac
profile=${1:-native}
case "$profile" in
    native) expected='arm64 neon=true dotprod=' ;;
    cortex-a53|max)
        export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -cpu $profile"
        expected='arm64 neon=true dotprod=false'
        if [[ $profile == max ]]; then expected='arm64 neon=true dotprod=true'; fi
        ;;
    *) echo "Usage: $0 [native|cortex-a53|max]" >&2; exit 1 ;;
esac

mkdir -p target/arm64
log="target/arm64/$profile.log"
{
    git rev-parse HEAD
    rustc -Vv
    echo "profile=$profile"
    if [[ $profile != native ]]; then qemu-aarch64 --version; fi
    cargo test --locked --release -p tensor-engine-cpu --lib arm64::matmul_dispatch -- --exact --nocapture
} 2>&1 | tee "$log"
# A missing test filter also exits successfully. Require the actual probe.
grep -Fq "$expected" "$log"
grep -Fq 'test arm64::matmul_dispatch ... ok' "$log"
