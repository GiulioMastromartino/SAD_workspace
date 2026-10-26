#!/bin/bash
cd /Users/giuliomastromartino/Documents/Polimi/MAGISTRALE/SAD/Project/Python
for variant in imu actuator hybrid; do
  echo "===== STARTING $variant ====="
  env/bin/python3.11 -m SAD_Project.optimization.qraukf_optimizer \
    --generations 100 --popsize 25 --val-N 1000 --val-reps 1 \
    --workers 4 --variant "$variant" --score both --tag run100g25p \
    2>&1 | tee "SAD_Project/results_opt/qraukf_${variant}_run100g25p.log"
  echo "===== FINISHED $variant ====="
done
