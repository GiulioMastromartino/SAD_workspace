#!/usr/bin/env bash
# Reproduce every Phase 0 number.  Run from the repository root.
set -euo pipefail
PY=./Python/env/bin/python
export PYTHONPATH=.:Python/SAD_Project
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
$PY feasibility/mlx_hybrid/phase0_params.py
$PY feasibility/mlx_hybrid/phase0_wave.py 20
$PY feasibility/mlx_hybrid/phase0_metrics.py 500 42
$PY feasibility/mlx_hybrid/phase0_optgen.py
$PY feasibility/mlx_hybrid/phase0_mlx_prototype.py
$PY feasibility/mlx_hybrid/target_config.py
$PY feasibility/mlx_hybrid/phase0_target.py 50 4
echo "Phase 0 numbers reproduced; see feasibility/mlx_hybrid/*.json"