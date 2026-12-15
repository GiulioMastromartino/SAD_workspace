"""Compare pointing laws with a TBIRD-anchored optical score over two passes."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict

import numpy as np

from SAD_Project.diagnostics.compare_original_feedback import (
    METHODS, PROJECT, SEED, build_pointing_batch,
)
from SAD_Project.diagnostics.joint_ground_calibration import BLOCKS, fit_joint
from SAD_Project.diagnostics.score_optical_link import PROFILES, score_history

RATE_GBPS = 200.
TB_PER_EQUIVALENT_SECOND = RATE_GBPS / 8000.  # decimal TB
CALIBRATED = 'Low-elevation intercept + calibration'
LOW = 'Low-elevation intercept'
CASES = (
    *METHODS, 'Angle-to-distance cascade', 'Target-frame task PD',
    'LOS anisotropic PID', 'Direct ground intercept', LOW, CALIBRATED,
)
REFERENCE = {'Reference': PROFILES['Reference']}


def configure(name, offset):
    special = ('Angle-to-distance cascade', 'Target-frame task PD', 'LOS anisotropic PID')
    base = 'Original PID' if name in special else name
    bp = build_pointing_batch(base, False, 50., True, True)
    bp.run_offset = offset
    bp.record_history = True
    if name == 'Angle-to-distance cascade':
        bp.point_error_mode = 2
    elif name == 'Target-frame task PD':
        bp.point_controller = 1
        bp.point_task_floor_deg = 1.
    elif name == 'LOS anisotropic PID':
        bp.point_controller_v2 = 1
        bp.point_los_gain_cross = 2.
        bp.point_los_gain_inplane = 1.
    return bp


def score(result, bp):
    period = 2*np.pi*np.sqrt(bp.R_ORBIT**3/bp.MU)
    history = score_history(result, period, bp.R_ORBIT, orbit_count=2, profiles=REFERENCE)
    optical = history['link']['Reference']
    return [history['failed'], history['reached'],
            *(np.asarray(optical['j_s'])*TB_PER_EQUIVALENT_SECOND),
            *(np.asarray(optical['ideal_s'])*TB_PER_EQUIVALENT_SECOND)]


def run(offset):
    import sad_py

    rows = []
    for name in CASES[:-1]:
        bp = configure(name, offset)
        result = sad_py.run_mission_batch(1, SEED, bp)
        rows.append(score(result, bp))
        if name != LOW:
            del result
            continue
        first, _ = fit_joint(result, BLOCKS[:1])
        if first is not None:
            bp.ctrl_st_common_bias_epoch_s = BLOCKS[0][1]
            bp.ctrl_st_common_bias = first.tolist()
            del result
            result = sad_py.run_mission_batch(1, SEED, bp)
        second, _ = fit_joint(result, BLOCKS)
        if second is not None:
            bp.ctrl_st_common_bias_second_epoch_s = BLOCKS[1][1]
            bp.ctrl_st_common_bias_second = second.tolist()
            del result
            result = sad_py.run_mission_batch(1, SEED, bp)
        rows.append(score(result, bp))
        del result
    return offset, np.array(rows, dtype=float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=100)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.runs < 1 or args.workers < 1:
        parser.error('runs and workers must be positive')
    out = PROJECT / 'Python/SAD_Project/results_diagnostics' / f'pointing_optical_score_{args.runs}'
    out.mkdir(parents=True, exist_ok=True)
    records = {}
    checkpoint = out/'checkpoint.npz'
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            if tuple(saved['cases']) != CASES:
                raise ValueError('Saved checkpoint has a different controller set')
            records.update(dict(zip(saved['offsets'].tolist(), saved['rows'])))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, i) for i in range(args.runs) if i not in records]
        for future in as_completed(futures):
            i, rows = future.result()
            records[i] = rows
            if len(records) % 10 == 0 or len(records) == args.runs:
                keys = sorted(records)
                temp = out/'checkpoint_new.npz'
                np.savez(temp, offsets=keys, cases=CASES, rows=np.stack([records[k] for k in keys]))
                temp.replace(checkpoint)
                print(f'Matched optical-score seeds completed {len(records)}/{args.runs}', flush=True)
    data = np.stack([records[i] for i in range(args.runs)])
    summary = dict(runs_per_case=args.runs, seed=SEED, peak_rate_gbps=RATE_GBPS,
                   modeled_delivery_not_flight_data=True, optical_profile=asdict(PROFILES['Reference']),
                   arms={})
    baseline = data[:, 0, 2:4].sum(axis=1)
    rng = np.random.default_rng(20261214)
    draws = rng.integers(args.runs, size=(5000, args.runs))
    with (out/'runs.csv').open('w', newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['seed','controller','failed','reached_track','pass1_tb','pass2_tb',
                         'total_tb','pass1_zero_pointing_loss_tb','pass2_zero_pointing_loss_tb'])
        for j, name in enumerate(CASES):
            rows = data[:, j]
            total = rows[:, 2:4].sum(axis=1)
            difference = total-baseline
            summary['arms'][name] = dict(
                failed=int(rows[:, 0].sum()), reached_track=int(rows[:, 1].sum()),
                mean_pass_tb=rows[:, 2:4].mean(axis=0).tolist(),
                mean_total_tb=float(total.mean()), aggregate_tb=float(total.sum()),
                paired_mean_delta_tb=float(difference.mean()),
                paired_ci95_tb=np.quantile(difference[draws].mean(axis=1), [.025, .975]).tolist(),
                mean_zero_pointing_loss_tb=float(rows[:, 4:6].sum(axis=1).mean()))
            for i, row in enumerate(rows):
                writer.writerow([SEED+i,name,*row[:4],total[i],*row[4:]])
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ranking = sorted(summary['arms'].items(), key=lambda p:p[1]['mean_total_tb'])
    y = np.arange(len(ranking))
    fig,ax=plt.subplots(figsize=(10,7),layout='constrained')
    first,second=np.array([r['mean_pass_tb'] for _,r in ranking]).T
    ax.barh(y,first,color='#005A9C',edgecolor='#202020',hatch='//',label='Pass 1')
    bars=ax.barh(y,second,left=first,color='#624498',edgecolor='#202020',hatch='xx',label='Pass 2')
    ax.bar_label(bars,labels=[f'{v:.2f}' for v in first+second],padding=3,fontsize=9)
    ax.set(yticks=y,yticklabels=[name for name,_ in ranking],
           xlim=(0,max(first+second)*1.13),xlabel='Mean modeled data delivered [TB per mission]',
           title=f'Optical link score · {args.runs} matched seeds · 200 Gbps peak rate')
    ax.grid(axis='x',alpha=.2)
    ax.legend(loc='lower right')
    fig.savefig(PROJECT/'Report/Figures'/f'fig_pointing_optical_score_{args.runs}_mc.png',dpi=180)
    checkpoint.unlink(missing_ok=True)
    for name, row in reversed(ranking):
        print(name, row['mean_total_tb'], row['aggregate_tb'], row['reached_track'], flush=True)


if __name__ == '__main__':
    main()
