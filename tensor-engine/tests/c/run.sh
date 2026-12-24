#!/usr/bin/env bash
# Builds the static library and calls it from C and C++ under
# AddressSanitizer and UndefinedBehaviorSanitizer.
set -euo pipefail

crate=$(cd "$(dirname "$0")/../.." && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT

cargo build --quiet --manifest-path "$crate/Cargo.toml" --target-dir "$build"
flags=(-Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined
    -fno-sanitize-recover=all -I "$crate/include")
library=("$build/debug/libtensor_engine.a" -lpthread -ldl -lm)

"${CC:-cc}" -std=c99 "${flags[@]}" "$crate/tests/c/test.c" "${library[@]}" -o "$build/c"
"$build/c"
echo "C: ok"
"${CXX:-c++}" -std=c++17 "${flags[@]}" -x c++ "$crate/tests/c/test.c" -x none "${library[@]}" -o "$build/cxx"
"$build/cxx"
echo "C++: ok"

# Compile the examples readers copy from the package.
check_example() {
    local source=$1 expected=$2
    awk '/^```c$/ { inside=1; next } /^```$/ { inside=0 } inside' "$source" > "$build/example.c"
    "${CC:-cc}" -std=c99 "${flags[@]}" "$build/example.c" "${library[@]}" -o "$build/example"
    local actual
    actual=$("$build/example")
    if [[ "$actual" != "$expected" ]]; then
        printf '%s: expected %s, got %s\n' "$source" "$expected" "$actual" >&2
        return 1
    fi
    echo "$source: ok"
}
check_example "$crate/docs/c-api.md" '4 5'
check_example "$crate/README.md" $'0.73 0.27\n0.27 0.73'
