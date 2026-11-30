# Phase 2 — catalogue star tracker port (`star_tracker_model = 2`)

**Status: PASS.** The NumPy fp64 port (`catalogue_port.py`) reproduces the
C++ catalogue sensor **exactly** on every integer/deterministic output —
`valid`, `fresh`, `n_st`, `sigma`, the rate/Sun/Earth/acquisition geometry and
all nine mission counters — and reproduces `q_meas` to **1.6e-13 rad max,
1.9e-14 rad RMS** (3.3e-8 / 3.9e-9 arcsec) over 57 186 frames, two noise
seeds, two noise-free tiers, 16 408 geometry cases and a full 11 430 s
mission. The residual is the 4×4 eigensolver (Eigen `SelfAdjointEigenSolver`
vs `numpy.linalg.eigh`), not the sensor model: the star table is bit-exact
and the RNG stream (mt19937 words, bias, dropout, normal draw *indices*) is
the C++ stream. No C++ was modified and `sad_py` was not rebuilt.

Files: `catalogue_port.py` (the port), `phase2_catalogue.py` (validation),
`phase2_catalogue.json` (all numbers).

Target configuration (`CatalogueParams` defaults + `TARGET`): FOV 20°,
n_cat 1500, n_max 20, n_min 3, cat_seed 2027, 0.2 s frames, 1.7/5/18″ 3σ at
≤0.5/≤1.5/>1.5 °/s, w_max 3 °/s, Sun/Earth exclusion 30°, acquisition 10 s,
10″ bias, 5 % dropout, sigma_static 0, mount cant 53.5° / azim 145°.

---

## 1. The port

`catalogue_port.CatalogueStarTracker().step(q_true, omega, r_i, sun_dir_i, t)`
returns `q_meas, valid, fresh, n_st, sigma` (plus `err_vs_input_deg`,
`sig_star_rad`). It follows `frame_step()` line by line:

| stage | implementation |
|---|---|
| catalogue | `std::mt19937(cat_seed)` + libc++ `normal_distribution`, 1500 unit vectors |
| mounting | `A_SB` from (cant, azim), `x_S = z_body × b`, rows `[x_S, y_S, b]` |
| selection | `b_N = (A_SB A_BN)(3,:)`, `b_N·v > cos(fov_half)`, first `n_max` in catalogue order |
| validity | `|w| < w_max`, `n_st ≥ n_min`, Sun cone, Earth limb `acos(-b_N·r̂) − asin(R_E/|r|)` |
| acquisition | consecutive good-frame counter, `round(t_acq/frame)` frames |
| extras | failure / periodic-acquisition timers, Bernoulli dropout |
| noise | per star `normalize(A_eps·o_id + σ_star·Z)`, `Z ~ N(0,1)³`, fresh distribution per frame |
| bias | `θ ~ U(±bias_max)³`, `A_eps = A_SBᵀ(I−[θ×])A_SB`, `bias_body = −A_SBᵀθ` |
| solve | Davenport `K` (same ordering), `eigh`, eigenvector of the largest eigenvalue, scalar last, `q4 ≥ 0` |
| reported σ | `max(band_sigma(|w|), sigma_static) · sigma_report_scale` |

`step()` also implements the C++ cadence logic (`dt ≥ 1.5·Ts` multi-frame,
`dt < 0.5·Ts` hold/`fresh=false`), so `fresh` is meaningful at any caller rate.

**The RNG is reproduced, not approximated.** `Rng` reimplements
`std::mt19937` (numpy block twist, identical word stream), libc++
`generate_canonical<double,53>` and the Marsaglia-polar
`normal_distribution` (u returned, v saved, new distribution per frame).
Verified against a standalone dump compiled with the same `/usr/bin/c++`:
20 000 raw words, the uniform sequence and the normal sequence match
**exactly**; the 4 500 catalogue draws match exactly once the C++ FMA in the
rejection radius (`s = fma(u,u,v*v)`, emulated with exact `Fraction`
arithmetic only for the catalogue) is reproduced. The resulting 1 500 unit
vectors agree with the C++ table to **≤ 2.2e-16** (one ulp of Eigen's
`norm()`); `n_st` is identical on every compared frame (16 408 sweep cases,
57 186 mission frames and four tier runs over the 57 186-frame history), so
no star ever flips across the FOV edge.

For the per-frame noise the plain `u*u+v*v` radius is kept (no Fraction in
the hot path): a value can differ from the C++ by one ulp, i.e. ~2e-16
relative on a unit normal, which after ×σ_star ≈ 3e-7 rad is ~1e-22 rad of
attitude. The draw *sequence* is identical, which is what makes the 1.6e-13
rad q agreement possible; the exact-FMA mode is used wherever the difference
would be visible (the catalogue).

---

## 2. Exactness ledger

| output | status | evidence |
|---|---|---|
| `valid` | **exact** | 0 mismatches: 56 701/56 701 (noise-free), 53 876/53 876 and 53 780/53 780 (target), 11 430 s mission |
| `fresh` | **exact** | 0 mismatches at dt = 0.2 (always fresh), dt = 0.1 (always fresh), dt = 0.05 (25 % fresh, 2 250 holds) and the mission export |
| `n_st` | **exact** | 0 mismatches on 4 × 57 186 frames + 16 408 sweep cases + 57 186 mission frames; mean 11.9, range 2…20 |
| `sigma` | **exact** (bit) | 3 values 2.7473 / 8.0805 / 29.0886 µrad (0.567/1.667/6.000″) on 55 433/1 387/366 frames, diff 0 |
| geometry | **exact** | 16 408 held-attitude cases (Sun cone 28–32° at 4 azimuths, Earth limb 28–32° beyond the limb, 400 random sky): 0 valid mismatches |
| counters | **exact** | mission export: frames 57 186, geom_ok 25 927, dropout 2 704, bad_rate 42, bad_earth 31 250, unacquired 118, valid 24 621 — all equal |
| `err_vs_input_deg` | **exact** | 0.0 difference on every valid mission frame |
| `q_meas` | **statistical** (eigensolver) | max 1.6e-13 rad, RMS 1.9e-14 rad, p99 6.0e-14 rad; target RMS 1.89e-14 |
| bias | **exact** (draw), validated via q | mean frame error = **−bias_body** to 0.006″ (noise-limited); C++ and port means agree to 1e-10″ |
| catalogue table | **reproduced** | not exposed by pybind; same generator, vectors ≤ 2.2e-16, `n_st` exact |
| `sig_star_rad` | not comparable | not bound in pybind; the port computes it (σ_att/√N_avg) |

The q residual is the eigen-decomposition: the C++ `K` and the port `K` are
the same matrix to the last bit of the inputs, but Eigen's implicit-QL and
LAPACK's `dsyev` round differently. It depends only weakly on `n_st` (RMS
2.4e-14 at 4–5 stars, 1.8e-14 at 11–20), which is what round-off looks like,
not a model difference.

---

## 3. Validation detail

Truth streams: the recorded C++ mission history `data/pilot_07100.npz`
(t, r, q, w at 0.2 s, 57 186 frames / 11 430 s) plus the analytic
`sun_step` direction, and — for the mission-level tier — the history of a
fresh `run_mission_batch`.

### 3.1 Static pieces

| check | result |
|---|---|
| `catalogue_ASB_from_angles` vs port, 5 mounts (incl. 0°, 180°, negative azim) | **0.0** max abs diff |
| `wahba_quat` vs port, 400 random star sets, 3–20 stars | max 4.3e-15 rad, RMS 7.4e-16 rad |

### 3.2 Geometry sweep

8 004 Sun-cone cases (boresight 28→32° from the Sun in 0.002° steps at four
azimuths), 8 004 Earth-limb cases (28→32° beyond the limb), 400 random
boresights, each stepped twice with `t_acq = 0` (so `valid` is exactly the
geometric decision): **16 408/16 408 valid and n_st decisions identical**
(68.1 % valid). This covers the two exclusions and the `n_min` edge at a
resolution where a one-frame boundary flip would be visible; none occurred.

### 3.3 Full mission history (tiers)

Per-frame comparison over the whole 11 430 s history. Tier A removes the RNG
(`sig3 = 0`, bias 0, no dropout) to isolate catalogue + A_SB + selection +
Wahba; tier B is the target sensor.

| tier | valid / frames | n_st mismatch | σ diff | q max [rad] | q RMS [rad] | q p99 [rad] |
|---|---:|---:|---:|---:|---:|---:|
| A noise-free, seed 7100 | 56 701 / 56 701 | 0 | 0 | 1.52e-13 | 1.89e-14 | 5.9e-14 |
| A noise-free, seed 7101 | 56 701 / 56 701 | 0 | 0 | 1.52e-13 | 1.89e-14 | 5.9e-14 |
| B target, seed 7100 | 53 876 / 53 876 | 0 | 0 | **1.61e-13** | **1.89e-14** | 6.0e-14 |
| B target, seed 7101 | 53 780 / 53 780 | 0 | 0 | 1.33e-13 | 1.87e-14 | 5.8e-14 |

Tier A and tier B have the same q residual: the noise stream is reproduced
and adds nothing. Rate coverage: 55 433 frames in the 1.7″ band, 1 387 in the
5″ band, 366 in the 18″ band, 83 above w_max. Port counters: geom_ok 56 864
(99.4 %), bad_rate 83, bad_stars 2, bad_earth 286, dropout 2 845, unacquired
163.

### 3.4 Mission-level stream

`run_mission_batch` exports its own sensor stream (`hist_st_fresh`,
`hist_st_n_st`, `hist_st_sigma`, `hist_q_meas`, `hist_st_err_deg`; its
`hist_st_valid` is only driven by the estimator path and is all-zero with the
estimator off) and the nine counters. A port replay over the recorded truth
(with the sensor stepped on the pre-step state, see §5) gives:

| item | result |
|---|---|
| frames | 57 186 |
| `n_st` / `fresh` / `sigma` mismatches | **0 / 0 / 0** |
| `q_meas` max | **2.21e-14 rad** |
| `err_vs_input_deg` max diff | **0.0** |
| counters | identical (see ledger) |

This is the only tier that exercises `fresh`, the counters and
`err_vs_input_deg`, none of which the pybind sensor state exposes. It also
exercises a harsher geometry than the pilot history: 31 250 Earth-excluded
frames (55 %) and 42 rate-gate frames.

### 3.5 Cadence paths

3 000 frames with `dt` ≠ `sensor_ts`:

| dt [s] | fresh | holds | valid mismatch | n_st mismatch | q max [rad] |
|---|---:|---:|---:|---:|---:|
| 0.10 | 100 % | 0 | 0 | 0 | 9.9e-14 |
| 0.05 | 25 % | 2 250 | 0 | 0 | 6.4e-14 |

(The C++ test is `dt < 0.5·Ts`, so 0.1 s still frames every call; 0.05 s
fires every fourth call and holds the previous frame, exactly as the port.)

### 3.6 Bias, sigma and error statistics (target tier, seed 7100)

Error-vs-truth over the 53 876 valid frames, rotated into the sensor frame
(z = boresight):

| quantity | C++ | port |
|---|---:|---:|
| rms angle [″] | 9.975 | 9.975 |
| mean error vector [″] (= −bias_body) | (8.9324, 3.9403, −1.9692) | identical to 1e-10 |
| centred rms [″] | 0.5583 | 0.5583 |
| transverse σ [″] | 0.0663 / 0.0659 | identical |
| boresight σ [″] | 0.5504 | identical |
| anisotropy (boresight/transverse) | 8.326 | 8.326 |

The drawn bias is `bias_body = (−8.928, −3.943, 1.966)″`; the empirical mean
measurement error is `(8.932, 3.940, −1.969)″ = −bias_body` (the C++
convention: the measurement is rotated by `q(−bias_body)`), matching to
0.006″ — the standard error of the noise mean at 53 876 frames. The 8.3×
boresight anisotropy is the expected geometric signature of a 20° FOV (roll
is set by the star-pattern spread); the reported 0.567″ σ sits at the
boresight σ and is conservative for the transverse axes.

Seed 7101: mean error 2.44″, centred rms 0.556″, anisotropy 8.18 — the same
noise level with a different 10″-uniform bias draw.

### 3.7 Statistical fallback (what a non-reproducible RNG would give)

The target C++ stream (seed 7100) against the port driven by an
**independent** noise seed (7101), 51 105 common valid frames:

| quantity | value |
|---|---:|
| per-frame q difference RMS | 10.11″ (dominated by the 10.08″ bias difference) |
| difference of the two centred noise fields | 0.776″ |
| √2 × centred RMS (0.558″) | 0.789″ |
| centred RMS ratio port/C++ | 0.9957 |
| anisotropy C++ / port | 8.33 / 8.18 |

So even without the RNG reproduction the port would match the *statistics*
(noise scale within 0.4 %, anisotropy within 2 %, bias within one draw
length). The exact-stream result above is stronger and is what is delivered.

---

## 4. What the pybind interface does not expose

`CatalogueStarTrackerState` binds only `params, q_meas, valid, n_st, sigma,
t, k_ok`; `CatalogueStarTrackerOutput` only `valid, q_meas, sigma, n_st`.
Not reachable from Python:

| item | consequence | how it was covered here |
|---|---|---|
| `cat` (1 500 × 3 star table) | cannot diff the table | same generator + RNG; `n_st` exact on every compared frame: 16 408 sweep cases, 57 186 mission frames, four tier runs over the 57 186-frame history |
| `A_SB`, `A_eps`, `bias_rotvec`, `bias_body` | cannot diff the bias matrix | `A_SB` checked against `catalogue_ASB_from_angles` (0.0); bias checked through the mean q error = −bias_body to 0.006″ and the 10.08″ independent-stream difference |
| `n_frames, n_geom_ok, n_bad_rate/stars/sun/earth, n_unacquired, n_dropout, n_valid` | duty-cycle counters not comparable through the sensor | recovered from the mission batch summary (`st_frames_total`, `st_geom_frac`, `st_bad_*`, `st_dropout`, `st_unacquired`, `st_frames_valid`) — all exact |
| `fresh`, `err_vs_input_deg`, `sig_star_rad` | frame timing and the solve diagnostic | `fresh` and `err_vs_input_deg` from `hist_st_fresh` / `hist_st_err_deg` (exact); `sig_star_rad` not exported anywhere, not compared |
| `noise_scale`, `sigma_report_scale` | diagnostics | implemented in the port but not bound; both are 1.0 in the target, so not exercised |
| `rng` / `cat_rng` state | cannot snapshot/restore the stream | reproduced by construction; a differing stream would show as a ~1e-6 rad q difference and as different dropouts |

**Additive export that would close the gap:** `catalogue_stars()` (the `cat`
vector), `bias_body`/`A_eps`, and `n_dropout`/`n_geom_ok` on the state. With
those the catalogue and bias would be checkable directly instead of through
`n_st` and the mean error. Nothing else is needed: everything else is already
validated exactly.

---

## 5. Mission-level findings (config, not port)

The catalogue sensor inside `run_mission_batch` is **not** the datasheet
sensor, because `sad_single_run.cpp` overwrites two fields from the legacy
`StarTrackerParams`:

```
csp.w_max       = spec.star.rate_cap   // 0.1 rad/s = 5.73 °/s, not 3 °/s
csp.sigma_static = spec.star.sigma     // 1e-4 rad (× st_sigma_mult if disperse), not 0
```

Consequences, confirmed by the mission counters: with 5.73 °/s only 42
frames trip the rate gate instead of 83; and the reported σ is the constant
floor — `1e-4 rad` without dispersion, `9.5424e-5 rad` for seed 7100 with
`bp.disperse = true` — which masks the 1.7/5/18″ band table entirely. The
mission-level port check runs with the mission's effective values
(`w_max = 0.1`, `sigma_static = 1e-4`, `disperse = false`) and then matches
bit for bit. **The band-table σ is validated in the direct pybind tiers**,
where `sigma_static = 0`, as three exact values.

Two replay conventions in the mission tier: the sensor is stepped with the
state at the *start* of the plant step, while the history records the state
after it (`hist_q[k−1]`); and `settle_substeps = 1` is used so the settle
phase is 1:1 with the recorded history (with the default 10 substeps the
tracker frames every 0.2 s inside 0.01 s plant steps and the per-substep
truth is not recorded, so the noise stream cannot be replayed). The tracker
does not feed control in that run (`ctrl_use_est = false`), so the truth is
unaffected. Sample 0 (the initial state, not recorded) is consumed but not
compared.

---

## 6. Verdict and implications for the MLX work

**PASS.** The catalogue tracker is portable: deterministic outputs exact,
`q_meas` at the eigensolver floor (1.6e-13 rad max / 1.9e-14 RMS, i.e. 3e-8
arcsec), no fp32 or GPU used.

What this means for batching/GPU:

* the **branchy** parts are the star selection (`n_st` varies 2…20 and the
  `n_max` cut is data-dependent) and the acquisition/dropout state machine.
  For MLX they need a fixed-size mask: select all `n_st ≤ n_max` stars with a
  boolean FOV mask, and carry `k_ok`/`valid` as scalars per batch lane;
* the **4×4 symmetric eigensolve** is the dominant non-elementwise step per
  frame and has a closed form or needs a few Jacobi sweeps; the
  scalar-last/`q4 ≥ 0` convention must be kept;
* the RNG is a per-frame sequential stream (one mt19937 per lane), so a GPU
  port should either pre-generate the noise (frame, star, axis) or keep a
  keyed/blocked generator; the *bias* is drawn once per run and is a lane
  constant;
* the port is a scalar-per-frame fp64 reference for those kernels. It is
  ~13× slower than C++ (68 µs/frame vs 5 µs) and is not itself a speed path.

---

## 7. Reproduce

```sh
cd <repo root>
PYTHONPATH=.:Python/SAD_Project:Python/SAD_Project/python \
  ./Python/env/bin/python feasibility/mlx_hybrid/phase2_catalogue.py        # ~31 s
# quick subset (4 000 frames): add --quick
```

`phase2_catalogue.json` holds every number quoted here, plus the per-tier
counters, sigma values, rate-band coverage, geometry sweep and verdict.

No C++ file was changed and `sad_py` was not rebuilt. The only generated
artefacts are `catalogue_port.py`, `phase2_catalogue.py`,
`phase2_catalogue.json` and this file.