#!/bin/sh
# Build and run the QRAUKF golden-trace generator.
#
# The kernel is compiled with the same flags as the reference build
# (Matlab/tests/make_golden.sh: -std=c++17 -O3 -DNDEBUG, no fast-math), so the
# trace comes from the same code path the flight kernel uses.
#
#   ./build_golden.sh                 write golden/out/
#   CXX=clang++ ./build_golden.sh
set -eu

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
cpp="$root/Python/SAD_Project/cpp"
out="$here/out"
bin="$here/build"
CXX=${CXX:-c++}

eigen=""
for c in "$root/third_party/eigen" \
         "$root"/Python/env/lib/python*/site-packages/bsk_sdk/include/eigen3 \
         /opt/homebrew/include/eigen3 /usr/local/include/eigen3 \
         /usr/include/eigen3; do
    if [ -d "$c/Eigen" ]; then eigen=$c; break; fi
done
[ -n "$eigen" ] || { echo "Eigen 3 headers not found" >&2; exit 1; }

mkdir -p "$out" "$bin"

echo "building make_qraukf_golden"
echo "  eigen: $eigen"

$CXX -std=c++17 -O3 -DNDEBUG -DSAD_TIMING_DISABLE=1 \
    -I"$cpp" -I"$cpp/core" -I"$cpp/dynamics" -I"$cpp/estimation" \
    -I"$eigen" \
    "$cpp/estimation/sad_qraukf.cpp" \
    "$cpp/dynamics/sad_disturbance.cpp" \
    "$here/make_qraukf_golden.cpp" \
    -o "$bin/make_qraukf_golden"

echo "running"
"$bin/make_qraukf_golden" "$out"

if [ "${BENCH:-0}" = "1" ]; then
    echo "benchmarking the kernel (no I/O)"
    "$bin/make_qraukf_golden" --bench "$out"
fi
