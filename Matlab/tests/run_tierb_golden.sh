#!/bin/sh
# Build and run the Tier B golden generator (no MATLAB needed).
#
#   ./run_tierb_golden.sh
#
# Writes tests/golden/tierb_{sun,startracker,estimator,sequencer,controller,
# thruster}.csv.
# The CSVs are committed: tests/test_tierb.m replays their input columns through
# the masked library blocks and compares every output column.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
cpp="$root/Python/SAD_Project/cpp"
build="$here/build"
CXX=${CXX:-c++}

eigen=""
for c in "$root/third_party/eigen" \
         "$root"/Python/env/lib/python*/site-packages/bsk_sdk/include/eigen3 \
         /opt/homebrew/include/eigen3 /usr/local/include/eigen3 /usr/include/eigen3; do
    if [ -d "$c/Eigen" ]; then eigen=$c; break; fi
done
[ -n "$eigen" ] || { echo "Eigen 3 headers not found" >&2; exit 1; }

inc="-I$cpp -I$cpp/core -I$cpp/simulation -I$cpp/dynamics -I$cpp/actuators
     -I$cpp/sensors -I$cpp/environment -I$cpp/control -I$cpp/guidance
     -I$cpp/estimation -I$cpp/mission -I$eigen"

mkdir -p "$build" "$here/golden"

echo "building make_tierb_golden"
# shellcheck disable=SC2086
$CXX -std=c++17 -O2 -DNDEBUG -DSAD_TIMING_DISABLE=1 $inc \
    "$here/make_tierb_golden.cpp" \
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
    -o "$build/make_tierb_golden"

"$build/make_tierb_golden" "$here/golden"
ls -l "$here/golden"/tierb_*.csv
