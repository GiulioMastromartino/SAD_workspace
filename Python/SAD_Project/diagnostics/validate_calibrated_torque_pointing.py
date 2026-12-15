"""Paired closed-loop comparison of unit and per-seed fitted command torque gains."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import (
    PROJECT, SEED, run_case, waveform,
)

OUT = PROJECT / 'Python/SAD_Project/results_diagnostics'


def measure(history, period):
    _, volume = waveform(history, period)
    t = np.asarray(history['hist_t'])
    visible = np.asarray(history['hist_point_vis'], dtype=bool)
    angle = np.asarray(history['hist_point_raw_ang_deg']) * 3600.
    pass_masks = (visible & (t < period), visible & (t >= period) & (t < 2*period))
    metrics = dict(
        angle_median_arcsec=[float(np.median(angle[use])) for use in pass_masks],
        ground_r95_m=history['ground_pass_r95_m'][0],
        ground_50m_coverage_pct=(100.*np.asarray(history['ground_pass_coverage'][0])).tolist(),
    )
    return metrics, volume


def run(fit):
    offset = fit['seed'] - SEED
    result = dict(seed=fit['seed'], gains=fit['gains'])
    for name, gain in [('unit', None), ('fitted', fit['gains'])]:
        metrics, volume, status = run_case(
            'Low-elevation intercept', True, offset, measure, command_torque_gain=gain)
        result[name] = dict(metrics, pass_tb=volume.tolist(), status=status)
    return result


def main():
    source = OUT / 'calibrated_torque_response_small_mc.json'
    fits = json.loads(source.read_text())['per_seed']
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(run, fits))
    metrics = {}
    for key in ('angle_median_arcsec', 'ground_r95_m', 'ground_50m_coverage_pct', 'pass_tb'):
        unit, fitted = (np.array([r[arm][key] for r in rows]) for arm in ('unit', 'fitted'))
        metrics[key] = dict(unit=unit.mean(axis=0).tolist(), fitted=fitted.mean(axis=0).tolist())
    delta = np.array([sum(r['fitted']['pass_tb'])-sum(r['unit']['pass_tb']) for r in rows])
    summary = dict(runs=len(rows), metrics=metrics, mean_delta_gb=float(1000*delta.mean()),
                   wins=int((delta > 0).sum()),
                   nominal_status={arm:sum(r[arm]['status'] == [0,1] for r in rows)
                                   for arm in ('unit','fitted')})
    path = OUT / 'calibrated_torque_pointing_small_mc.json'
    path.write_text(json.dumps(dict(summary=summary, per_seed=rows), indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
