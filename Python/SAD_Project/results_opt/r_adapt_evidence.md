# R-adaptation evidence

Per-run data: `r_adapt_evidence.csv` (columns: `suite`, `case`, `seed`, `noise_scale`, `report_scale`, `adapt`, `freeze`, `r_reported_as`, `r_used_as`, `r_last20_as`, `true_frame_sigma_as`, `var_d_over_sqrt2_as`, `quiet_p50_as`, `quiet_p90_as`, `track_rms_as`, `settle_rms_as`, `nis_mean`, `nis_diff_per_dof`, `nis_common_per_dof`, `pt_quiet_p50_as`, `bias_diff_as`).

Units: arcsec for the angle columns, degrees for nothing; `nis_diff_per_dof` / `nis_common_per_dof` are the two modes of the joint update, each /3: diff tests R (independent of P), common tests P. 1 = calibrated.  `pt_quiet_p50_as` is the pointing (in-cone, quiet).

## Fixed-noise R curve (the report scale changes only what the filter is told; the noise stays at the sensor value)

| case | R used | true noise | quiet p50 | track rms | NIS diff/3 | NIS comm/3 |
| --- | --- | --- | --- | --- | --- | --- |
| report x0.3 | 6.0 | 8.9 | 17.5 | 20 | 2.28 | 0.12 |
| report x0.5 | 10.0 | 8.9 | 17.5 | 20 | 0.82 | 0.11 |
| report x0.7 | 14.0 | 8.9 | 17.4 | 20 | 0.42 | 0.11 |
| report x1.0 | 20.0 | 8.9 | 17.3 | 20 | 0.20 | 0.10 |
| report x1.5 | 30.0 | 8.9 | 17.4 | 20 | 0.09 | 0.08 |
| report x2.0 | 40.1 | 8.9 | 17.5 | 20 | 0.05 | 0.06 |

## Adaptation modes

| case | R used | quiet p50 | track rms | NIS diff/3 | NIS comm/3 | var(d)/sqrt2 |
| --- | --- | --- | --- | --- | --- | --- |
| noise x1 adapt off | 20.0 | 17.3 | 20 | 0.20 | 0.10 | 9.4 |
| noise x1 adapt on | 9.7 | 17.4 | 20 | 1.01 | 0.11 | 9.4 |
| noise x1 freeze@100 | 16.4 | 17.4 | 20 | 0.31 | 0.10 | 9.4 |
| noise x1 freeze@500 | 9.6 | 17.5 | 20 | 1.20 | 0.12 | 9.4 |
| noise x1 freeze@2000 | 8.7 | 17.5 | 20 | 1.77 | 0.12 | 9.4 |
| noise x2 adapt off | 20.0 | 21.9 | 27 | 0.82 | 0.21 | 17.7 |
| noise x2 adapt on | 18.1 | 21.9 | 26 | 1.05 | 0.21 | 17.7 |
| noise x2 freeze@100 | 19.3 | 22.0 | 27 | 0.89 | 0.21 | 17.7 |
| noise x2 freeze@500 | 17.7 | 22.0 | 27 | 1.22 | 0.22 | 17.7 |
| noise x2 freeze@2000 | 15.7 | 22.0 | 27 | 1.78 | 0.22 | 17.8 |

## Synthetic estimator check

| case | R used |
| --- | --- |
| true 9 report 9 | 9.59 |
| true 9 report 18 | 9.59 |
| true 18 report 9 | 19.17 |
| true 18 report 18 | 19.17 |
