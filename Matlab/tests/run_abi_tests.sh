#!/bin/sh
# Build and run the C ABI tests.  No MATLAB needed.
#
#   ./run_abi_tests.sh
#   CC=clang CXX=clang++ ./run_abi_tests.sh
#
# The test program is compiled as C99, then linked with the C++ library, which
# is exactly the contract: a C consumer sees the ABI and nothing else.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
cpp="$root/Python/SAD_Project/cpp"
build="$here/build"
CC=${CC:-clang}
CXX=${CXX:-c++}

eigen=""
for c in "$root/third_party/eigen" \
         "$root"/Python/env/lib/python*/site-packages/bsk_sdk/include/eigen3 \
         /opt/homebrew/include/eigen3 /usr/local/include/eigen3 /usr/include/eigen3; do
    if [ -d "$c/Eigen" ]; then eigen=$c; break; fi
done
[ -n "$eigen" ] || { echo "Eigen 3 headers not found" >&2; exit 1; }

inc="-I$here/../contract -I$cpp -I$cpp/core -I$cpp/simulation -I$cpp/dynamics
     -I$cpp/actuators -I$cpp/sensors -I$cpp/environment -I$cpp/control
     -I$cpp/guidance -I$cpp/estimation -I$cpp/mission -I$eigen"

mkdir -p "$build"

echo "building test_abi (C99 -> C++ link)"
# shellcheck disable=SC2086
$CC -std=c99 -O2 -Wall -Wextra -Werror -c $inc "$here/test_abi.c" -o "$build/test_abi.o"

# shellcheck disable=SC2086
$CXX -std=c++17 -O2 -DNDEBUG -DSAD_TIMING_DISABLE=1 -DSAD_SIMULINK=1 $inc \
    "$build/test_abi.o" \
    "$root/Matlab/simulink/abi/sad_simulink_core.cpp" \
    "$cpp/simulation/sad_single_run.cpp" \
    "$cpp/dynamics/sad_dynamics.cpp" \
    "$cpp/actuators/sad_actuator_thruster.cpp" \
    "$cpp/sensors/sad_sensor_startracker.cpp" \
    "$cpp/sensors/sad_sensor_imu.cpp" \
    "$cpp/environment/sad_env_sun.cpp" \
    "$cpp/control/sad_controller_quat_pd.cpp" \
    "$cpp/guidance/sad_orbit_hold.cpp" \
    "$cpp/estimation/sad_att_ukf.cpp" \
    "$cpp/mission/sad_mission_sequencer.cpp" \
    -o "$build/test_abi"

"$build/test_abi"
