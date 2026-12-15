"""Tune the calibrated intercept tracking PID for modeled data delivered."""
import argparse
import csv
import json
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial

import numpy as np

from SAD_Project.diagnostics import compare_optical_throughput_bands as optical
from SAD_Project.optimization.qraukf_optimizer import bounded_cma_rounds
from SAD_Project.optimization.two_head_pointing_tune import BOUNDS, NAMES

CONTROLLER = 'Low-elevation intercept'
BASELINE = optical.CASES[0][2]
TRAIN_SEED, SELECTION_SEED = 994000, 995000
TRAIN_RUNS, SELECTION_RUNS = 8, 32
VALIDATION_RUNS = 1000
OUT = optical.PROJECT / 'Python/SAD_Project/results_diagnostics/intercept_throughput_cma'
INTERCEPT_NAMES = (
    'intercept_horizon_s', 'intercept_capture_m', 'intercept_low_horizon_s',
    'intercept_low_capture_m', 'intercept_torque_fraction',
)
INTERCEPT_BOUNDS = ((.3, 2.), (2., 80.), (.15, 1.2), (1., 40.), (.05, .6))
BASE = OUT.parent / 'optical_throughput_bands_1000'


def evaluate_run(offset, *, gains, seed):
    intercept = dict(zip(INTERCEPT_NAMES, gains[3:]))
    trace, volume, status = optical.run_case(
        CONTROLLER, True, offset, seed=seed, gains=gains[:3], intercept=intercept,
        live_calibration=bool(intercept))
    if status != [0, 1]:
        trace.fill(0.)
        volume.fill(0.)
    return trace, volume, status


def training_score(gains, seed, runs):
    results = [evaluate_run(i, gains=gains, seed=seed) for i in range(runs)]
    return -float(np.mean([volume.sum() for _, volume, _ in results]))


def select(gains, names, bounds, out, workers, generations, popsize):
    baseline_cost = training_score(gains, TRAIN_SEED, TRAIN_RUNS)
    candidates = [(baseline_cost, gains)]
    history = []
    lower, upper = np.log(np.array(bounds).T)
    for gen, vectors, _, costs, sigma in bounded_cma_rounds(
            lambda v: (training_score(v, TRAIN_SEED, TRAIN_RUNS),),
            np.log(gains), lower, upper, generations=generations, popsize=popsize,
            sigma0=.85, seed=1751, workers=workers):
        candidates.extend(zip(costs, vectors))
        history.append(dict(generation=gen, sigma=sigma, candidates=[
            dict(gains=v.tolist(), mean_tb=-c) for c, v in zip(costs, vectors)]))
        print(f'CMA generation {gen} · best {-min(costs):.6f} TB/mission', flush=True)
    shortlist = [gains, *(v for _, v in sorted(candidates[1:], key=lambda c: c[0])[:4])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [list(pool.map(partial(evaluate_run, gains=v, seed=SELECTION_SEED),
                              range(SELECTION_RUNS))) for v in shortlist]
    selection = []
    for vector, batch in zip(shortlist, jobs):
        total = np.array([volume for _, volume, _ in batch])
        selection.append(dict(gains=vector.tolist(), mean_tb=total.sum(axis=1).mean(),
                              pass_tb=total.mean(axis=0).tolist()))
    best = int(np.argmax([entry['mean_tb'] for entry in selection]))
    record = dict(gain_names=names, bounds=bounds, training_seed=TRAIN_SEED,
                  training_runs=TRAIN_RUNS, selection_seed=SELECTION_SEED,
                  selection_runs=SELECTION_RUNS, baseline_train_tb=-baseline_cost,
                  history=history, shortlist=selection, selected=best)
    (out / 'search.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    print(f'Selected {selection[best]}', flush=True)
    return shortlist[best]


def evaluate_group(start, gains):
    return [evaluate_run(i, gains=gains, seed=optical.SEED)
            for i in range(start, min(start + 5, VALIDATION_RUNS))]


def validate(gains, workers, out):
    started = perf_counter()
    cache = out / 'validation_chunks'
    cache.mkdir(exist_ok=True)
    starts = list(range(0, VALIDATION_RUNS, 5))
    paths = {i: cache / f'{i:04}.npz' for i in starts}
    pending = [i for i in starts if not paths[i].exists()]
    done = VALIDATION_RUNS - 5*len(pending)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(evaluate_group, i, gains): i for i in pending}
        for f in as_completed(futures):
            path = paths[futures[f]]
            traces, volumes, status = zip(*f.result())
            temp = path.with_suffix('.tmp.npz')
            np.savez(temp, traces=np.stack(traces), volumes=np.stack(volumes),
                     status=np.stack(status))
            temp.replace(path)
            done += len(traces)
            if done % 50 == 0:
                print(f'Validation · {done}/{VALIDATION_RUNS} seeds', flush=True)
    traces, volumes, statuses = [], [], []
    for path in paths.values():
        with np.load(path) as data:
            traces.append(data['traces'])
            volumes.append(data['volumes'])
            statuses.append(data['status'])
    return np.concatenate(traces), np.concatenate(volumes), np.concatenate(statuses), perf_counter()-started


def report(traces, volumes, status, seconds, gains, names, out):
    with (BASE / 'runs.csv').open() as stream:
        baseline = [r for r in csv.DictReader(stream) if r['case'] == BASELINE]
    seeds = optical.SEED + np.arange(VALIDATION_RUNS)
    np.testing.assert_array_equal([int(r['seed']) for r in baseline], seeds)
    reference = np.array([[float(r[key]) for key in ('pass1_tb', 'pass2_tb')] for r in baseline])
    delta = (volumes - reference).sum(axis=1)
    margin = 1.962 * delta.std(ddof=1) / np.sqrt(len(delta))
    summary = dict(runs=VALIDATION_RUNS, seed=optical.SEED, gains=dict(zip(names, gains)), validation_wall_s=seconds,
                   failed=int(status[:, 0].sum()), reached_track=int(status[:, 1].sum()),
                   baseline_pass_tb=reference.mean(axis=0).tolist(),
                   cma_pass_tb=volumes.mean(axis=0).tolist(),
                   mean_delta_tb=float(delta.mean()), percent_delta=float(100*delta.mean()/reference.sum(axis=1).mean()),
                   paired_95_ci_tb=[float(delta.mean()-margin), float(delta.mean()+margin)],
                   wins=int((delta > 0).sum()))
    with (out / 'runs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['seed', 'baseline_pass1_tb', 'baseline_pass2_tb', 'cma_pass1_tb',
                         'cma_pass2_tb', 'delta_tb', 'failed', 'reached_track'])
        writer.writerows((s, *b, *v, d, *st) for s,b,v,d,st in zip(seeds, reference, volumes, delta, status))
    with (BASE / 'throughput_quantiles.csv').open() as stream:
        base_bands = np.array([[float(r[f'p{p}_gbps']) for p in optical.QUANTILES]
                               for r in csv.DictReader(stream) if r['case'] == BASELINE]).T
    tuned_bands = np.percentile(traces, optical.QUANTILES, axis=0)
    period = optical.period_of(optical.build(CONTROLLER, True, 0))
    stem = 'intercept_throughput_cma' if len(names) == 3 else 'intercept_joint_throughput_cma'
    figure = optical.PROJECT / 'Report/Figures' / f'fig_{stem}_1000_mc.png'
    optical.plot_bands(np.stack([base_bands, tuned_bands]),
                       np.stack([reference.mean(axis=0), volumes.mean(axis=0)]),
                       period, VALIDATION_RUNS, figure,
                       labels=['Baseline calibrated intercept', 'CMA-ES calibrated intercept'])
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generations', type=int, default=8)
    parser.add_argument('--popsize', type=int, default=8)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--joint-intercept', action='store_true')
    args = parser.parse_args()
    names = [*NAMES, *INTERCEPT_NAMES] if args.joint_intercept else NAMES
    bounds = [*BOUNDS, *INTERCEPT_BOUNDS] if args.joint_intercept else BOUNDS
    out = OUT.with_name('intercept_joint_throughput_cma') if args.joint_intercept else OUT
    out.mkdir(parents=True, exist_ok=True)
    search = out / 'search.json'
    if search.exists():
        record = json.loads(search.read_text())
        gains = np.array(record['shortlist'][record['selected']]['gains'])
    else:
        bp = optical.build(CONTROLLER, True, 0)
        gains = select(np.array([getattr(bp, key) for key in names]), names, bounds, out,
                       args.workers, args.generations, args.popsize)
    report(*validate(gains, args.workers, out), gains, names, out)


if __name__ == '__main__':
    main()
