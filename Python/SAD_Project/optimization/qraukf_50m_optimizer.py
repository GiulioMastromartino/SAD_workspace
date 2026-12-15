"""Tune the active QRAUKF on 50 m coverage using the existing bounded CMA loop."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from SAD_Project.diagnostics.compare_original_feedback import (
    PROJECT, SEED, build_pointing_batch, paired, plot,
)
from SAD_Project.optimization.qraukf_optimizer import bounded_cma_rounds


NAMES = ('attitude_q_scale', 'gyro_bias_q_scale', 'assumed_tracker_sigma_scale',
         'huber_threshold_scale', 'bias_gate_scale')
LOW = np.array([.003, .001, .2, .5, .5])
HIGH = np.array([4., 4., 5., 5., 5.])
TRAIN_SEED, SELECTION_SEED = 992000, 993000
TRAIN_N, SELECTION_N, VALIDATION_N = 8, 24, 50
FIELDS = ('failed', 'reached_track', 'ground_pass_coverage', 'ground_pass_r95_m')


def evaluate(vector, seed, count, offset=0):
    import sad_py

    bp = build_pointing_batch('Low-elevation intercept', False, 50., True, True)
    bp.run_offset = offset
    bp.qraukf_q_gyro *= vector[0]
    bp.qraukf_q_bias *= vector[1]
    bp.est_primary_sigma_scale = float(vector[2])
    bp.qraukf_huber_delta *= vector[3]
    bp.qraukf_gate_bias_sigma *= vector[4]
    r = sad_py.run_mission_batch(count, seed, bp)
    return {k: np.asarray(r[k]) for k in FIELDS}


def score(result):
    coverage = result['ground_pass_coverage']
    failed = (result['failed'] != 0) | (result['reached_track'] != 1)
    # Weight both full visible passes equally. The squared deficit puts
    # more weight on the worse pass and poorer seeds.
    loss = np.mean(np.maximum(.9 - coverage, 0.)**2)
    return float(loss + 2. * failed.mean())


def summarize(result):
    cover = result['ground_pass_coverage']
    return dict(score=score(result), reached_track=int(result['reached_track'].sum()),
                failed=int(result['failed'].sum()), mean_coverage_pct=(100*cover.mean(axis=0)).tolist(),
                median_r95_m=np.nanmedian(result['ground_pass_r95_m'], axis=0).tolist(),
                meets_both=int(np.all(cover >= .9, axis=1).sum()))


def evaluate_batch(pool, vector, seed, total):
    jobs = [pool.submit(evaluate, vector, seed, min(TRAIN_N, total-i), i)
            for i in range(0, total, TRAIN_N)]
    chunks = [future.result() for future in jobs]
    return {key: np.concatenate([r[key] for r in chunks]) for key in FIELDS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generations', type=int, default=6)
    parser.add_argument('--popsize', type=int, default=8)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    out = PROJECT / 'Python/SAD_Project/results_diagnostics/qraukf_retune_50m'
    out.mkdir(parents=True, exist_ok=True)
    incumbent = np.ones(len(NAMES))

    def train(vector):
        result = evaluate(vector, TRAIN_SEED, TRAIN_N)
        return score(result), summarize(result)

    v0, s0 = train(incumbent)
    candidates = [(v0, incumbent, s0)]
    history = []
    for generation, vectors, results, costs, sigma in bounded_cma_rounds(
            train, np.zeros(len(NAMES)), np.log(LOW), np.log(HIGH),
            generations=args.generations, popsize=args.popsize, sigma0=1.1,
            seed=1751, workers=args.workers):
        candidates += [(cost, vector, result[1]) for cost, vector, result in zip(costs, vectors, results)]
        j = int(np.argmin(costs))
        history.append(dict(generation=generation, best=results[j][1], sigma=sigma))
        print(f'CMA generation {generation}: best score {costs[j]:.5f}, '
              f'coverage {results[j][1]["mean_coverage_pct"]}', flush=True)

    shortlist = [incumbent]
    for _, vector, _ in sorted(candidates, key=lambda x: x[0]):
        if any(np.allclose(vector, v) for v in shortlist):
            continue
        shortlist.append(vector)
        if len(shortlist) == 5:
            break

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        selection = []
        # Submit all shortlist batches together to keep the workers busy.
        jobs = [[pool.submit(evaluate, vector, SELECTION_SEED, TRAIN_N, i)
                 for i in range(0, SELECTION_N, TRAIN_N)] for vector in shortlist]
        for vector, group in zip(shortlist, jobs):
            chunks = [f.result() for f in group]
            values = {key: np.concatenate([r[key] for r in chunks]) for key in FIELDS}
            selection.append(dict(params=dict(zip(NAMES, vector.tolist())), **summarize(values)))
        best = min(range(len(selection)), key=lambda i: selection[i]['score'])
        selected = shortlist[best]
        (out / 'search.json').write_text(json.dumps(dict(
            training_seed=TRAIN_SEED, training_n=TRAIN_N, selection_seed=SELECTION_SEED,
            selection_n=SELECTION_N, history=history, incumbent=s0, shortlist=selection,
            selected=best, candidates=[
                dict(params=dict(zip(NAMES, vector.tolist())), **result)
                for _, vector, result in candidates]), indent=2, allow_nan=False) + '\n')
        print('Selected', selection[best], flush=True)
        baseline = evaluate_batch(pool, incumbent, SEED, VALIDATION_N)
        tuned = evaluate_batch(pool, selected, SEED, VALIDATION_N) if best else baseline

    arms = {'Current QRAUKF': baseline, 'CMA-selected QRAUKF': tuned}
    summary = dict(seed=SEED, runs=VALIDATION_N, requirement_m=50,
                   goal_visible_fraction=.9, selected=best, params=dict(zip(NAMES, selected.tolist())),
                   arms={k: summarize(r) for k, r in arms.items()},
                   paired_coverage=paired(tuned, baseline))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    with (out / 'runs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case', 'seed', 'failed', 'reached_track', 'pass1_coverage',
                         'pass2_coverage', 'pass1_r95_m', 'pass2_r95_m'])
        for name, result in arms.items():
            for i in range(VALIDATION_N):
                writer.writerow([name, SEED+i, result['failed'][i], result['reached_track'][i],
                                 *result['ground_pass_coverage'][i], *result['ground_pass_r95_m'][i]])
    plot(arms, PROJECT / 'Report/Figures/fig_qraukf_retune_50m.png',
         runs=VALIDATION_N, requirement_m=50,
         title='CMA-ES QRAUKF retuning · unchanged sensor errors and disturbances · 50 held-out seeds')
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
