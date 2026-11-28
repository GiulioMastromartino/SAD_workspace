# R-adaptation evidence

Per-run data: `r_adapt_evidence.csv` (columns: `suite`, `case`, `seed`, `noise_scale`, `report_scale`, `adapt`, `freeze`, `r_reported_as`, `r_used_as`, `r_last20_as`, `true_frame_sigma_as`, `var_d_over_sqrt2_as`, `quiet_p50_as`, `quiet_p90_as`, `track_rms_as`, `settle_rms_as`, `nis_mean`, `nis_per_dof`, `bias_diff_as`).

Units: arcsec for the angle columns, degrees for nothing; `nis_per_dof` is the raw NIS mean divided by 6 (the design point runs the joint 6-d update; 1 = calibrated).

## Fixed-noise R curve (the report scale changes only what the filter is told; the noise stays at the sensor value)

| case | R used | true noise | quiet p50 | track rms | NIS/dof |
| --- | --- | --- | --- | --- | --- |
| report x0.3 | 6.0 | 8.9 | 17.5 | 20 | 0.92 |
| report x0.5 | 10.0 | 8.9 | 17.5 | 20 | 0.37 |
| report x0.7 | 14.0 | 8.9 | 17.4 | 20 | 0.21 |
| report x1.0 | 20.0 | 8.9 | 17.3 | 20 | 0.13 |
| report x1.5 | 30.0 | 8.9 | 17.4 | 20 | 0.07 |
| report x2.0 | 40.1 | 8.9 | 17.5 | 20 | 0.05 |

## Adaptation modes

| case | R used | quiet p50 | track rms | NIS/dof | var(d)/sqrt2 |
| --- | --- | --- | --- | --- | --- |
| noise x1 adapt off | 20.0 | 17.3 | 20 | 0.13 | 9.4 |
| noise x1 adapt on | 10.6 | 18.0 | 21 | 0.19 | 9.4 |
| noise x1 freeze@100 | 16.7 | 17.5 | 20 | 0.14 | 9.4 |
| noise x1 freeze@500 | 10.6 | 18.0 | 21 | 0.19 | 9.4 |
| noise x1 freeze@2000 | 10.6 | 18.0 | 21 | 0.19 | 9.4 |
| noise x2 adapt off | 20.0 | 21.9 | 27 | 0.42 | 17.7 |
| noise x2 adapt on | 10.9 | 23.4 | 29 | 0.64 | 17.8 |
| noise x2 freeze@100 | 16.9 | 22.2 | 27 | 0.48 | 17.7 |
| noise x2 freeze@500 | 10.8 | 23.2 | 29 | 0.64 | 17.9 |
| noise x2 freeze@2000 | 11.3 | 23.2 | 29 | 0.62 | 17.8 |

## Synthetic estimator check

| case | R used |
| --- | --- |
| true 9 report 9 | 9.59 |
| true 9 report 18 | 9.59 |
| true 18 report 9 | 18.00 |
| true 18 report 18 | 19.17 |
