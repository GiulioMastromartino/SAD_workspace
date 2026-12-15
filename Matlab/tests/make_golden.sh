#!/bin/sh
# Build and run the golden-trace generator.
#
# The source list, defines and flags are the ones Matlab/build/sad_build.m uses
# for the MEX (-O3 -DNDEBUG, no fast-math), so the trace comes from the same
# code path the block runs.  If these drift, the smoke test still passes at
# 1e-9 relative but stops being a bit-exact gate.
#
#   ./make_golden.sh            write Matlab/tests/golden/
#   CXX=clang++ ./make_golden.sh
set -eu

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
cpp="$root/Python/SAD_Project/cpp"
out="$here/golden"
bin="$here/build"
CXX=${CXX:-c++}

# Eigen: vendored copy first, else the Python env (development).
eigen=""
for c in "$root/third_party/eigen" \
         "$root"/Python/env/lib/python*/site-packages/bsk_sdk/include/eigen3 \
         /opt/homebrew/include/eigen3 /usr/local/include/eigen3 /usr/include/eigen3; do
    if [ -d "$c/Eigen" ]; then eigen=$c; break; fi
done
[ -n "$eigen" ] || { echo "Eigen 3 headers not found" >&2; exit 1; }

mkdir -p "$out" "$bin"

echo "building make_golden"
echo "  eigen: $eigen"
$CXX -std=c++17 -O3 -DNDEBUG -DSAD_TIMING_DISABLE=1 -DSAD_SIMULINK=1 \
    -I"$cpp" -I"$cpp/core" -I"$cpp/simulation" -I"$cpp/dynamics" \
    -I"$cpp/actuators" -I"$cpp/sensors" -I"$cpp/environment" \
    -I"$cpp/control" -I"$cpp/guidance" -I"$cpp/estimation" -I"$cpp/mission" \
    -I"$root/Matlab/contract" -I"$eigen" \
    "$cpp/simulation/sad_single_run.cpp" \
    "$cpp/dynamics/sad_dynamics.cpp" \
    "$cpp/dynamics/sad_disturbance.cpp" \
    "$cpp/actuators/sad_actuator_thruster.cpp" \
    "$cpp/sensors/sad_sensor_startracker.cpp" \
    "$cpp/sensors/sad_sensor_terma_startracker.cpp" \
    "$cpp/sensors/sad_sensor_catalogue_startracker.cpp" \
    "$cpp/sensors/sad_streak_model.cpp" \
    "$cpp/sensors/sad_sensor_safran_imu.cpp" \
    "$cpp/sensors/sad_sensor_imu.cpp" \
    "$cpp/environment/sad_env_sun.cpp" \
    "$cpp/control/sad_controller_quat_pd.cpp" \
    "$cpp/core/sad_timing.cpp" \
    "$cpp/control/sad_controller_lab_pointing.cpp" \
    "$cpp/control/sad_controller_lab_detumble.cpp" \
    "$cpp/guidance/sad_orbit_hold.cpp" \
    "$cpp/estimation/sad_att_ukf.cpp" \
    "$cpp/estimation/sad_qraukf.cpp" \
    "$cpp/estimation/sad_filter_bank.cpp" \
    "$cpp/mission/sad_mission_sequencer.cpp" \
    "$here/make_golden.cpp" \
    -o "$bin/make_golden"

echo "running"
"$bin/make_golden" "$out"

echo "linkage (must be system libraries only):"
if command -v otool >/dev/null 2>&1; then
    otool -L "$bin/make_golden" | tail -n +2 | sed 's/^/  /'
else
    ldd "$bin/make_golden" | sed 's/^/  /'
fi
