# Along-track / rate feedforward and hand-over: sweep and 1000-run validation

Status: **the rate feedforward was already on; the validated win is the
per-pass predictive lead, `POINT_LEAD_S = 20`, `POINT_LEAD2_S = 60`.**  The
4-seed pass-2 gain did not replicate at N=1000: the per-pass lead improves
pass 1 only, and the remaining pass-2 median is the steady along-track /
estimate residual.  Branch `validate/pp-lead-mc` (the filter branch merged
with the per-pass control change).

## 1. What is already flown

`core/config.py` had `FEEDFORWARD_ANALYTIC = True`, so the quaternion PD
already uses

```
omega_ref = R_bi (n_i × n_dot_i)
tau       = −K e − P (ω − omega_ref) − Ki ∫e
```

with `n_i` the target LOS.  Turning the feedforward on is a no-op.  The old
guidance used one `POINT_LEAD_S = 60` for both passes.

## 2. Rate-feedforward sweep (4 seeds)

| case | p1 p50/r68/r95 | p2 p50/r68/r95 |
|---|---|---|
| base | 5.3″ / 341 / 2509 m | 62.9″ / 2069 / 12943 m |
| `ff` (analytic) | 5.3″ / 341 / 2509 m | 62.9″ / 2069 / 12943 m |
| `ff + lead 1` | 138″ / 4559 / 21935 m | 181″ / 5807 / 27522 m |
| `ff + lead 2` | 276″ / 8895 / 39845 m | 310″ / 9615 / 43535 m |
| `ff + lead 5` | 688″ / 21461 / 81797 m | 685″ / 20723 / 84438 m |

The reference lead (`ctrl_lead_ref_steps`) over-leads: the error grows almost
linearly with the lead, so the loop is not lagging in the steady rate.  The
analytic rate feedforward is already active.

## 3. Hand-over / blend sweep (4 seeds)

| case | p1 p50/r68/r95 | p2 p50/r68/r95 | est |
|---|---|---|---|
| base (60/60, settle 30) | 5.3 / 341 / 2509 | 62.9 / 2069 / 12943 | 73.6″ |
| lead 10 | 5.3 / 300 / 2227 | 69.1 / 2153 / 14237 | 73.7″ |
| lead 30 | 5.3 / 321 / 2283 | 68.2 / 2124 / 14532 | 73.6″ |
| lead 90 | 5.3 / 343 / 2577 | 62.9 / 2074 / 12920 | 73.6″ |
| blend 0.5 deg/s | 5.3 / 332 / 2400 | 61.5 / 2811 / 15438 | 73.4″ |
| blend 2 deg/s | 5.3 / 342 / 2521 | 64.2 / 2094 / 13093 | 84.7″ |
| settle 2 s | 5.3 / 344 / 2529 | 62.8 / 2095 / **12196** | **150.2″** |
| settle 5 s | 5.3 / 344 / 2571 | 62.8 / 2123 / 12325 | 126.7″ |
| settle 10 s | 5.3 / 342 / 2621 | 60.9 / 2096 / **11922** | 91.2″ |
| refrate 4/16/30 | = base | = base | 73.6″ |
| per-pass 10/60 | 5.3 / 300 / 2227 | 61.5 / 2067 / 12854 | 73.5″ |
| per-pass 20/90 | 5.3 / 311 / 2158 | 62.9 / 2074 / 12920 | 73.7″ |

- The **fast settle** cuts the raw hand-over RMS 5.7× (`point_raw_rms`
  17431 → 3051″ at 2 s) and the pass-2 r95, but the command exceeds the star
  tracker's 3 deg/s gate and the estimate degrades (73.6″ → 150″/127″/91″).
  Rejected.
- `blend 0.5` improves the pass-2 p50 (61.5″) but worsens r68/r95; `blend ≥ 2`
  deg/s also degrades the estimate.  `track_ref_rate_max` is not binding.
- The per-pass lead looked like the free win at 4 seeds.  The 1000-run
  validation below revises the pass-2 part.

## 4. 1000-run validation

Same 1000 seeds (`--seed 700000`), same 2-member {m0,m3} + skip design point,
4 workers.  `passes_bank2.py` records each run's history and the in-pass
p50/r68/r95; `mc_bank2.py` gives the estimate/failure statistics.

| metric | base 60/60 | per-pass 10/60 | per-pass 20/60 |
|---|---|---|---|
| pass1 p50 [″] | 5.45 | 5.48 | 5.48 |
| pass1 r68 mean [m] | 367.6 | **327.9** | 335.1 |
| pass1 r95 mean [m] | 2726.9 | 2613.0 | **2528.2** |
| pass1 r95 p90 [m] | 3460.8 | 3684.0 | 3518.4 |
| pass1 r95 worst [m] | 4404.6 | 5027.8 | 4992.7 |
| pass2 p50 [″] | 65.71 | 65.92 | 65.71 |
| pass2 r68 mean [m] | 2103.0 | 2103.8 | 2103.0 |
| pass2 r95 mean [m] | 12878.7 | 12887.2 | 12878.7 |
| est mean [″] | 73.8 | 73.85 | 73.84 |
| point_raw_rms [″] | 17316 | 17320 | 17382 |
| runs/s (per-pass MC) | 5.63 | 5.44 | 5.52 |
| failures | 0 | 0 | 0 |

`mc_bank2.py --runs 1000 --workers 4 --skip` on the per-pass design: 8.14
runs/s, 0 failures, estimate 0.0205° (unchanged).

Conclusion:

- **Pass 1 improves, robustly.**  At 20 s the r68 falls 8.8 % (367.6 → 335.1 m)
  and the r95 7.3 % (2727 → 2528 m), with the p90 essentially flat
  (3461 → 3518 m) and the p50 unchanged.  The 10 s lead has the better r68
  (327.9) but a worse r95 (2613) and p90 (3684): 20 s is the better balance.
  The worst case is ~13 % worse at both (the short lead under-covers the
  earliest rises); the base 60 s covers them at the cost of the typical pass.
- **Pass 2 is unchanged** (65.9 / 2104 / 12879 vs base 65.7 / 2103 / 12879):
  the pass-2 lead is 60 s in both variants, and the 4-seed pass-2 gain was
  seed noise.  The remaining pass-2 median is the steady along-track /
  estimate residual (the 3D sky/ground maps show 50–400″ along-track), not
  the hand-over.
- The estimate is unchanged by the per-pass lead; the per-pass MC runs at the
  same 5.4–5.5 runs/s as the base.

## 5. Production change and reproduction

`core/config.py` has `POINT_LEAD_S = 20.0`, `POINT_LEAD2_S = 60.0`; the second
half of the track (second pass) uses `POINT_LEAD2_S`, the first half
`POINT_LEAD_S`.  `point_lead2_s = -1` keeps the old single-lead behaviour, so
the default is unchanged for any caller that does not set it.

```bash
cd Python
PYTHONPATH=.:SAD_Project/python env/bin/python \
    -m SAD_Project.diagnostics.feedforward_sweep
PYTHONPATH=.:SAD_Project/python env/bin/python \
    -m SAD_Project.diagnostics.handover_sweep
# 1000-run validation (needs the 2-member bank from perf/qraukf-fast)
PYTHONPATH=.:SAD_Project/python env/bin/python \
    -m SAD_Project.diagnostics.mc_bank2 --runs 1000 --workers 4 --skip \
    --out SAD_Project/results_diagnostics/mc1000_bank2_skip_pp1060.json
PYTHONPATH=.:SAD_Project/python env/bin/python \
    -m SAD_Project.diagnostics.passes_bank2 --runs 1000 --workers 4 --skip \
    --lead1 20 --lead2 60 \
    --out SAD_Project/results_diagnostics/passes1000_bank2_skip_pp2060.json
```

Files: `diagnostics/feedforward_sweep.py`, `diagnostics/handover_sweep.py`,
`diagnostics/passes_bank2.py`; the 4-seed JSONs and
`mc1000_bank2_skip_pp1060.json`,
`passes1000_bank2_skip_pp1060.json`,
`passes1000_bank2_skip_pp2060.json`; the base references
`mc1000_bank2_skip.json`, `passes1000_bank2_skip.json`.

## 6. Remaining pass-2 lever

The pass-2 median (65.7″) is consistent with the attitude estimate (73.8″
track RMS) and is not moved by the lead, blend, settle or reference-rate
knobs.  The next lever is the estimate — the two-head bias / integral /
disturbance rejection — not the guidance hand-over.