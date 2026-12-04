# Along-track / rate feedforward: sweep and result

Status: **the rate feedforward is already on; the pass-2 miss is the
rise/handover, not the steady rate.**  Branch
`control/along-track-feedforward` (from `main@1301ef94`).  No production
change.

## 1. What is already flown

`core/config.py` has `FEEDFORWARD_ANALYTIC = True`, so the quaternion PD
already uses

```
omega_ref = R_bi (n_i × n_dot_i)
tau       = −K e − P (ω − omega_ref) − Ki ∫e
```

with `n_i` the target LOS.  `POINT_LEAD_S = 60` (predictive hand-over) is also
on.  The "turn the feedforward on" case therefore changes nothing.

## 2. Sweep (two-head, IMU-v2, 0.2 s, v3, seeds 7000-7003)

| case | p1 p50/r68/r95 | p2 p50/r68/r95 |
|---|---|---|
| base | 5.3″ / 341 / 2509 m | 62.9″ / 2069 / 12943 m |
| `ff` (analytic) | 5.3″ / 341 / 2509 m | 62.9″ / 2069 / 12943 m |
| `ff + lead 1` | 138″ / 4559 / 21935 m | 181″ / 5807 / 27522 m |
| `ff + lead 2` | 276″ / 8895 / 39845 m | 310″ / 9615 / 43535 m |
| `ff + lead 3` | 414″ / 13122 / 54951 m | 434″ / 13388 / 58293 m |
| `ff + lead 5` | 688″ / 21461 / 81797 m | 685″ / 20723 / 84438 m |
| `lead 2 only` | 276″ / 8895 / 39845 m | 310″ / 9615 / 43535 m |
| `ff + point_lead 10` | 5.3″ / **300** / **2227 m** | 69.1″ / 2153 / 14237 m |
| `ff + lead 2 + point_lead 10` | 287″ / 7659 / 28092 m | 337″ / 8477 / 33868 m |

- `ff` is identical to the base: the analytic rate feedforward is already
  active.
- `ctrl_lead_ref_steps` **over-leads** — the pointing error grows almost
  linearly with the lead, so the loop is not lagging in the steady rate.
- `point_lead_s = 10` (vs the 60 s default) improves pass 1 (r68 341 → 300 m,
  r95 2509 → 2227 m) but worsens pass 2 (62.9 → 69.1″, r95 12943 → 14237 m).

## 3. Diagnosis

Pass 2's error is the **rise / hand-over** (the sky-plane 3D shows 50–400″
along-track, cross-track within ±15″), not a steady LOS-rate lag: the analytic
rate feedforward is already removing the rate part, and adding a reference
lead only pushes the loop ahead of the target.  The global `POINT_LEAD_S`
cannot serve both passes: 10 s is better for pass 1, 60 s is better for pass 2.

## 4. Next lever

The hand-over/blend, not the rate feedforward:

- per-pass / time-scheduled `point_lead_s` (or a visibility-driven lead), so
  pass 1 gets the short lead and pass 2 the long one;
- `point_blend_rate` / `point_blend_settle_s` and `track_ref_rate_max` around
  the rise (a faster, bounded hand-over);
- an along-track **feedforward on the hand-over acceleration**, not the
  steady rate, if the rise remains lag-dominated.

## 5. Reproduction

```bash
cd Python
PYTHONPATH=.:SAD_Project/python env/bin/python \
    -m SAD_Project.diagnostics.feedforward_sweep
```

Files: `diagnostics/feedforward_sweep.py`,
`results_diagnostics/feedforward_sweep.json`.