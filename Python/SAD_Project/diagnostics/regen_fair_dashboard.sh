#!/bin/sh
# Fair-baseline mission dashboard.
#
# One head and two heads share the same vector (bank_result_bank4_twohead_v2.json)
# and the same 0.2 s cadence; the only difference is the second head / 12-state
# filter.  The production 1 s one-head flight is a table reference in the report,
# not the comparison baseline.
#
# Usage (from anywhere):
#   sh Python/SAD_Project/diagnostics/regen_fair_dashboard.sh
#   RUNS=30 sh Python/SAD_Project/diagnostics/regen_fair_dashboard.sh   # quick check
#
# Outputs: the dashboard and the roll-90 dashboard, copied into Report/Figures.
# The script also prints the in-pass and quiet-band medians into the log so the
# report captions can be updated without re-reading the figures.
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/../.." && pwd)          # .../Python
cd "$ROOT"

RUNS=${RUNS:-60}
WORKERS=${WORKERS:-4}
LOG=${LOG:-$ROOT/SAD_Project/results_opt/logs/fair_dashboard.log}
PY="$ROOT/env/bin/python"

mkdir -p "$(dirname "$LOG")"
echo "fair dashboard: runs=$RUNS log=$LOG"

# ---- base dashboard -------------------------------------------------------
"$PY" -m SAD_Project.optimization.mission_dashboard --runs "$RUNS" --workers "$WORKERS" \
    >"$LOG" 2>&1

# ---- roll-90 dashboard (same fair baseline, 90 deg clamp at 2 deg/s) ------
"$PY" -m SAD_Project.optimization.mission_dashboard --runs "$RUNS" --workers "$WORKERS" \
    --roll-avoid --roll-max 90 --roll-rate 2 \
    --out "$ROOT/SAD_Project/results_opt/fig_mission_dashboard_roll90.png" \
    >>"$LOG" 2>&1

# ---- publish the report copies -------------------------------------------
cp "$ROOT/SAD_Project/results_opt/fig_mission_dashboard.png" \
   "$ROOT/../Report/Figures/fig_mission_dashboard.png"
cp "$ROOT/SAD_Project/results_opt/fig_mission_dashboard_roll90.png" \
   "$ROOT/../Report/Figures/fig_mission_dashboard_roll90.png"

echo "done"
echo "key numbers (grep from the log):"
grep -E '^(pass [12]|B[12] |E )' "$LOG" || true