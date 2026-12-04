# Along-track / rate feedforward and hand-over: sweep and result

Status: **the rate feedforward is already on; the win is the per-pass
predictive lead; the fast hand-over is rejected because it degrades the
estimate.**  Branch `control/along-track-feedforward` (from
`main@1301ef94`).  Production change: `POINT_LEAD_S = 10`,
`POINT_LEAD2_S = 60` (see §5).

## 1. What is already flown

`core/config.py` had `FEEDFORWARD_ANALYTIC = True`, so the quaternion PD
already uses

```
omega_ref = R_bi (n_i × n_dot_i)
tau       = −K e − P (ω − omega_ref) − Ki ∫e
```

with `n_i` the target LOS.  The "turn the feedforward on" case is therefore a
no-op.  The old guidance used a single `POINT_LEAD_S = 60` for both passes.

## 2. Rate-feedforward sweep (two-head, IMU-v2, 0.2 s, v3, seeds 7000-7003)

| case | p1 p50/r68/r95 | p2 p50/r68/r95 |
|---|---|---|
| base | 5.3″ / 341 / 2509 m | 62.9″ / 2069 / 12943 m |
| `ff` (analytic) | 5.3″ / 341 / 2509 m | 62.9″ / 2069 / 12943 m |
| `ff + lead 1` | 138″ / 4559 / 21935 m | 181″ / 5807 / 27522 m |
| `ff + lead 2` | 276″ / 8895 / 39845 m | 310″ / 9615 / 43535 m |
| `ff + lead 5` | 688″ / 21461 / 81797 m | 685″ / 20723 / 84438 m |
| `ff + point_lead 10` | 5.3″ / **300** / **2227 m** | 69.1″ / 2153 / 14237 m |

- `ff` is identical to the base: the analytic rate feedforward is already
  active.
- `ctrl_lead_ref_steps` **over-leads** — the error grows almost linearly with
  the lead, so the loop is not lagging in the steady rate.
- A shorter global `point_lead_s` helps pass 1 but hurts pass 2.

## 3. Hand-over / blend sweep (same design point)

| case | p1 p50/r68/r95 | p2 p50/r68/r95 | est | note |
|---|---|---|---|---|
| base (60/60, settle 30) | 5.3 / 341 / 2509 | 62.9 / 2069 / 12943 | 73.6″ | |
| lead 10 | 5.3 / 300 / 2227 | 69.1 / 2153 / 14237 | 73.7″ | p1 win, p2 loss |
| lead 30 | 5.3 / 321 / 2283 | 68.2 / 2124 / 14532 | 73.6″ | |
| lead 90 | 5.3 / 343 / 2577 | 62.9 / 2074 / 12920 | 73.6″ | ≈ base |
| blend 0.5 deg/s | 5.3 / 332 / 2400 | 61.5 / 2811 / 15438 | 73.4″ | p2 p50 only |
| blend 2 deg/s | 5.3 / 342 / 2521 | 64.2 / 2094 / 13093 | 84.7″ | est worse |
| settle 2 s | 5.3 / 344 / 2529 | 62.8 / 2095 / **12196** | **150.2″** | tracker gate |
| settle 5 s | 5.3 / 344 / 2571 | 62.8 / 2123 / 12325 | 126.7″ | tracker gate |
| settle 10 s | 5.3 / 342 / 2621 | 60.9 / 2096 / **11922** | 91.2″ | tracker gate |
| refrate 4/16/30 | = base | = base | 73.6″ | not binding |
| **per-pass 10/60** | **5.3 / 300 / 2227** | **61.5 / 2067 / 12854** | **73.5″** | best of both |
| per-pass 20/90 | 5.3 / 311 / 2158 | 62.9 / 2074 / 12920 | 73.7″ | p1 r95 win |

## 4. Diagnosis

- The **per-pass lead** is the only free win: pass 1 rises without a large
  hand-over (10 s is better), pass 2 follows the long nadir hold with a 64°
  hand-over (60 s is needed).  At 10/60 the estimate is unchanged and both
  passes improve (p1 r68 341 → 300 m, r95 2509 → 2227 m; p2 p50 62.9 → 61.5″,
  r95 12943 → 12854 m).
- The **fast settle** (2–10 s) cuts the raw hand-over RMS 5.7×
  (`point_raw_rms` 17431 → 3051″ at 2 s) and the pass-2 r95 (12943 → 11922 m
  at 10 s), but the command exceeds the star tracker's 3 deg/s gate and the
  attitude estimate degrades (est 73.6″ → 150″/127″/91″).  Rejected: the
  tracker loss is not worth the hand-over tails.
- `blend 0.5` improves the pass-2 p50 (61.5″) but worsens r68/r95; `blend ≥ 2`
  deg/s also degrades the estimate.  The `track_ref_rate_max` (4–30 deg/s)
  is not binding at the design point.
- The remaining pass-2 **median** (61.5″) is the steady along-track residual,
  not the hand-over: the rate feedforward is on, the lead is now per-pass, and
  the settle/blend levers only move the tails.  It is consistent with the
  attitude estimate (73.5″ track RMS) — the next lever is the estimate
  (bias/heads/integral), not the guidance hand-over.

## 5. Production change and reproduction

`core/config.py` now has `POINT_LEAD_S = 10.0`, `POINT_LEAD2_S = 60.0`; the
second half of the track (second pass) uses `POINT_LEAD2_S`, the first half
`POINT_LEAD_S`.  `point_lead2_s = -1` keeps the old single-lead behaviour, so
the default is unchanged for any caller that does not set it.

```bash
cd Python
PYTHONPATH=.:SAD_Project/python env/bin/python \
    -m SAD_Project.diagnostics.feedforward_sweep
PYTHONPATH=.:SAD_Project/python env/bin/python \
    -m SAD_Project.diagnostics.handover_sweep
```

Files: `diagnostics/feedforward_sweep.py`,
`diagnostics/handover_sweep.py`,
`results_diagnostics/feedforward_sweep.json`,
`results_diagnostics/handover_sweep.json`.  The 1000-run report MC lives on
`perf/qraukf-fast` (`mc_bank2.py`); run it on the merged branch.