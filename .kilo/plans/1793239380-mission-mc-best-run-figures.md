# Plan: mission-MC on-line vs off-line figures

**Goal:** Create three new figures mirroring the drift-figure layout, one per variant
(`imu`, `actuator`, `hybrid`), at:

* `Report/Figures/fig_online_offline_imu_mission_mc.png`
* `Report/Figures/fig_online_offline_actuator_mission_mc.png`
* `Report/Figures/fig_online_offline_hybrid_mission_mc.png`

Each figure compares the **best performant online run** (single seed, re-captured with
per-update history) against the same run's off-line preset, reproduced in the drift
figure's 2x2 broken-axis layout (absolute error settle/track, normalised error
settle/track, track-RMS scorecard). The existing drift PNGs must remain byte-identical
(they were regenerated from `make_online_offline.py` and verified at 557939/590366/
565123 bytes).

**Source data:** `Python/SAD_Project/results_opt/online_mission_N1000.json` (the no-replay
1000-run MC, seed=100042, Terma T1 + Safran STIM277H, track_dt=1.0, QRAUKF on-line loop).

## Confirmed from source (read-only)

* `BatchResult` exposes per-run history when `BatchParams.record_history=True`:
  `hist_t`, `hist_est_err_deg`, `hist_qhat`, `hist_est_valid`, `hist_nis` (pybind_module.cpp:634-649).
* Mission-batch history does **NOT** include `hist_phase` (only the kernel dict does,
  pybind_module.cpp:831). Phase boundaries for the settle/track split must therefore be
  reconstructed (see Decision 1).
* `BatchParams.history_run` (sad_mission_batch.h:153) selects which run's history is
  recorded (default 0 = first run). Must confirm it is writable from Python
  (pybind_module.cpp:433 only shows `record_history` read-write; `history_run` exposure
  unconfirmed — Decision 2).
* `sad_py.run_mission_batch(int N, unsigned seed, const BatchParams &bp, hook)` — the hook
  form enables on-line tuning; without it the off-line preset is bit-identical.
* Best run per variant = `argmin(per_run.online.est_att_rms_track)` in the MC JSON
  (values are arcsec).

## Decisions

**D1 — Phase reconstruction for settle/track split.** The drift figure shades detumble
vs slew vs track using `hist_phase`. The mission batch lacks per-step phase. Options:
(a) infer track start from `hist_est_err_deg` settling into the track band, or
(b) split at the mission's known settle budget (TS=300s detumble+slew) and label the
remainder track, or
(c) drop phase shading and show full-mission absolute + normalised error, keeping the
track-RMS scorecard from the MC summary.
*Recommended:* (b) — deterministic, matches the mission design (TS=300s settle budget),
keeps the broken-axis layout. Implementer to verify against `hist_t` range and note the
approximation in the figure caption/scorecard.

**D2 — Selecting the best run's history.** `history_run` must be set to the best run index
and `N` must be `best_index+1` so that run is included and is the recorded one
(history only captures one run). Confirm `history_run` is python-settable; if not, add
`.def_readwrite("history_run", &BatchParams::history_run)` to pybind_module.cpp near line
433 and rebuild `sad_py`. *Recommended:* verify exposure first; patch + rebuild only if
missing.

**D3 — "Best performant online run" criterion.** Use minimum `per_run.online.est_att_rms_track`
(arcsec) per variant from online_mission_N1000.json. Record the chosen run index and value
in the figure JSON for reproducibility.

**D4 — Layout.** Mirror `diagnostics/make_online_offline.py`'s 2x2 broken-axis grid
(2-wide left=settle, 3.4-wide right=track; log y; same colours #1f77b4 off-line /
#d94801 online; same monospace scorecard; same legend position). X-axis = time since
launcher separation [s]; y = absolute error [arcsec] (top row) and normalised error
(bottom row). Re-launch triangles optional but nice if hook marks are available from the
re-run.

## Ordered tasks

1. **Select best run per variant.** Load `online_mission_N1000.json`; for each variant
   compute `argmin(per_run.online.est_att_rms_track)`. Print run index + track RMS for
   imu/actuator/hybrid. Write a small JSON `results_opt/mission_mc_best_runs.json`
   recording variant → {best_run_index, best_track_rms_arcsec, seed}.

2. **Confirm Python bindings.** Check `BatchParams.history_run` is settable from Python;
   check `run_mission_batch(N=1, seed, bp_with_history)` returns `hist_t` and
   `hist_est_err_deg`. If `history_run` not exposed, add the read-write binding and
   rebuild `sad_py` (then re-verify import).

3. **Re-run best missions.** For each variant, with `seed=100042`, `N=best_index+1`,
   `record_history=True`, `history_run=best_index`, `online_tune=True` plus the on-line
   hook (as in `online_mission.py`), capture online history. Separately run the same
   seed/config with `online_tune=False` to capture off-line history. Save both history
   arrays + per-run track/settle/max RMS to `results_opt/mission_mc_<variant>_best.json`.

4. **Generate figures.** Write a new script (e.g.
   `diagnostics/make_online_offline_mission_mc_best.py`) that reads the per-variant best
   JSONs and renders the 2x2 broken-axis figure mirroring `make_online_offline.py`,
   saving `Report/Figures/fig_online_offline_<variant>_mission_mc.png` and a matching
   `results_opt/fig_online_offline_<variant>_mission_mc.json`.

5. **Validate.** Confirm the three drift PNGs are unchanged (compare to the regenerated
   bytes / git state). Confirm each new PNG opens (valid PNG, ~2300x1400 at dpi=200).
   Confirm scorecard ratios match the MC summary (off-line p50 vs online p50 track RMS).

## Risks / open items

* Mission-batch `hist_est_err_deg` is per integration step (track_dt=1.0 in track,
  faster in settle) — not uniform 10 Hz like the kernel. Normalised-error panel and
  axis ticks must use the actual `hist_t`, not assume uniform dt.
* Re-running a single best run with `history_run=best_index` assumes the dispersion draw
  sequence is identical to the original N=1000 batch for the first `best_index+1` runs
  (CRN seeded once). Verify by checking run 0's track RMS matches the MC `per_run[0]`.
* If `history_run` isn't python-writable and the C++ rebuild is undesirable, fall back to
  plotting run 0 (first run) instead of the true best run, and note the caveat.

## Validation

* Drift PNGs unchanged: `Report/Figures/fig_online_offline_{imu,actuator,hybrid}_drift.png`
  (557939/590366/565123 bytes respectively after regeneration).
* New PNGs exist at the three `*_mission_mc.png` paths and are valid images.
* New JSONs at `results_opt/fig_online_offline_<variant>_mission_mc.json` contain
  off-line/online track/settle/max RMS and the best-run index.
* Scorecard track-RMS ratio matches `online_mission_N1000.json` off-line vs online p50
  for each variant (imu ~1.010×, actuator ~1.479×, hybrid ~1.004×) when comparing the
  same best run's off-line vs online.

## Out of scope

* Modifying the drift figures (explicitly unchanged).
* Changing `online_mission.py` or the MC rig itself.
* Any PR/commit unless separately requested.
