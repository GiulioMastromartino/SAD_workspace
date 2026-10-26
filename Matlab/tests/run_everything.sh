#!/bin/sh
# Every gate, native and MATLAB, in the order that fails fastest.
#
#   ./run_everything.sh
#
#   1. C ABI          (no MATLAB)          tests/run_abi_tests.sh
#   2. kernel         (no MATLAB)          tests/run_cpp_tests.sh
#   3. Tier B golden  (no MATLAB)          tests/run_tierb_golden.sh
#   4. baseline       (no MATLAB)          capture_baseline.py --compare
#   5. pytest         (no MATLAB)          SAD_Project/tests
#   6. build the MEX  (MATLAB)             build/sad_build.m
#   7. build the blocks (MATLAB)           lib/make_library.m
#   8. build the examples (MATLAB)         examples/make_demo.m, make_loop.m,
#                                           make_binary_loop.m
#   9. every model    (MATLAB)             tests/run_all.m
#
# Steps 1-5 run in seconds and catch almost everything; 6-8 need MATLAB.
# Set MATLAB=/path/to/matlab if it is not on PATH.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
MATLAB=${MATLAB:-/Applications/MATLAB_R2026b.app/bin/matlab}

echo "== 1/8  C ABI"
"$here/run_abi_tests.sh"

echo "== 2/8  kernel"
"$here/run_cpp_tests.sh"

echo "== 3/8  Tier B golden traces"
"$here/run_tierb_golden.sh"

echo "== 4/8  kernel baseline (14 scenarios)"
cd "$root/Python"
PYTHONPATH=.:SAD_Project/python env/bin/python \
    "$root/Matlab/tests/capture_baseline.py" \
    --compare "$root/Matlab/tests/baseline/kernel_baseline.json"

echo "== 5/8  Python tests"
env/bin/python -m pytest SAD_Project/tests -q

if [ ! -x "$MATLAB" ]; then
    echo "== 6-9 skipped: no MATLAB at $MATLAB" >&2
    echo "   set MATLAB=/path/to/matlab to run the model gates" >&2
    exit 0
fi

echo "== 6/9  build the MEX"
cd "$root/Matlab/build"
"$MATLAB" -batch sad_build

echo "== 7/9  build the library blocks"
cd "$root/Matlab/lib"
"$MATLAB" -batch make_library

echo "== 8/9  build the example models"
cd "$root/Matlab/examples"
"$MATLAB" -batch "make_demo; make_loop; make_binary_loop; make_mc_loop"

echo "== 9/9  MATLAB gates"
cd "$root/Matlab/tests"
"$MATLAB" -batch run_all

echo
echo "all gates passed"
