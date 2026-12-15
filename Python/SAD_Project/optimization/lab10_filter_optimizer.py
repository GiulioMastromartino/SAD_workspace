"""Warm-start the active QRAUKF bank members in the Lab 10 closed loop."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cma
import numpy as np

from SAD_Project.diagnostics import mc_bank2
from SAD_Project.optimization import bank_params as BP
from SAD_Project.optimization import mission_dashboard as dashboard
from SAD_Project.optimization import st_mounting as SM
from SAD_Project.optimization.bank_optimizer import EST_MAX_ERR_DEG

RESULTS = Path(__file__).resolve().parents[1] / 'results_opt'
INCUMBENT = RESULTS / 'bank_result_bank4_twohead_v2.json'
FIELDS = ('failed', 'reached_track', 'est_att_rms_track', 'est_att_rms_settle',
          'point_raw_rms_deg', 'point_ground_p95_m', 'fuel_used')


# Known slew timeouts and extreme pointing errors from the previous paired MC.
# Keep separate stress cases for training and selection. Final validation uses
# a third, unselected population and never replays these stress seeds.
TRAIN_STRESS = (7, 15, 73, 84)
SELECT_STRESS = (91, 96, 196, 227, 239, 242)


def evaluate(theta, n, seed, lab10=True, stress=()):
    bp = mc_bank2.make_bp(theta=theta)
    bp.initial_body_rate = np.deg2rad([3.0, -2.0, 4.0])
    bp.lab10_detumble = lab10
    bp.lab10_pointing = lab10
    res = dashboard.sad_py.run_mission_batch(n, seed, bp)
    samples = [res]
    for offset in stress:
        bp.run_offset = offset
        samples.append(dashboard.sad_py.run_mission_batch(1, 700000, bp))
    n += len(stress)
    data = {k: np.concatenate([np.asarray(row[k]) for row in samples]) for k in FIELDS}
    track, settle = data['est_att_rms_track'], data['est_att_rms_settle']
    valid = ((data['failed'] == 0) & (data['reached_track'] == 1) &
             np.isfinite(track) & np.isfinite(settle) &
             (track <= EST_MAX_ERR_DEG) & (settle <= EST_MAX_ERR_DEG))
    count = int(valid.sum())
    est = (0.5 * track[valid].mean() + 0.5 * settle[valid].mean() +
           0.25 * track[valid].max()) if count else EST_MAX_ERR_DEG
    mount = SM.cost(res)
    # A missing full mission costs one degree times its share of the batch.
    # This keeps a failed candidate ranked worse without making every
    # candidate with a timeout indistinguishable to CMA-ES.
    score = float(est + mount + EST_MAX_ERR_DEG * (1.0 - count / n))
    medians = {}
    completed = (data['failed'] == 0) & (data['reached_track'] == 1)
    for key in FIELDS[2:]:
        values = data[key][completed & np.isfinite(data[key])]
        medians[key] = float(np.median(values)) if values.size else None
    return dict(score=score, estimator_loss_deg=float(est), mounting_cost_deg=float(mount),
                valid=count, runs=n, failed=int(data['failed'].sum()),
                completed=int(completed.sum()),
                over_estimator_limit=int(completed.sum()) - count, medians=medians)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generations', type=int, default=8)
    parser.add_argument('--popsize', type=int, default=12)
    parser.add_argument('--runs', type=int, default=8)
    parser.add_argument('--validation-runs', type=int, default=60)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--out', type=Path, default=RESULTS / 'bank_result_lab10_mc.json')
    args = parser.parse_args()
    names, bounds, _ = BP.space(4)
    active = np.array([name.startswith(('m0_', 'm3_')) or
                       name in ('w_lo', 'coast_enter', 'coast_exit') for name in names])
    lower, upper = np.log(np.array(bounds).T[:, active])
    incumbent = dashboard.theta(INCUMBENT)
    x0 = np.clip(np.log(incumbent[active]), lower, upper)

    def decode(x):
        vector = incumbent.copy()
        vector[active] = np.exp(np.clip(x, lower, upper))
        return vector

    es = cma.CMAEvolutionStrategy(x0, 0.25, {
        'popsize': args.popsize, 'seed': args.seed, 'verbose': -9,
    })
    train_seed = 810000
    selection_seed = 820000
    validation_seed = 610000
    started = perf_counter()
    history = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        initial = evaluate(incumbent, args.runs, train_seed, stress=TRAIN_STRESS)
        print('Lab 10 warm start: %s' % json.dumps(initial), flush=True)
        finalists = [incumbent]
        for gen in range(args.generations):
            xs = es.ask()
            vectors = [decode(x) for x in xs]
            outcomes = list(pool.map(lambda x: evaluate(x, args.runs, train_seed, stress=TRAIN_STRESS), vectors))
            scores = [r['score'] for r in outcomes]
            es.tell(xs, scores)
            best = int(np.argmin(scores))
            finalists.append(vectors[best])
            history.append(dict(generation=gen + 1, **outcomes[best]))
            print('generation %d/%d: score %.6f, valid %d/%d, %.1f s'
                  % (gen + 1, args.generations, scores[best],
                     outcomes[best]['valid'], outcomes[best]['runs'], perf_counter() - started), flush=True)
        selection = list(pool.map(
            lambda x: evaluate(x, 2 * args.runs, selection_seed, stress=SELECT_STRESS),
            finalists))
        chosen = 1 + int(np.argmin([r['score'] for r in selection[1:]]))
        best = finalists[chosen]
        print(f'Selected generation {chosen} on the independent selection batch', flush=True)
        cases = {'project_original': (incumbent, False), 'lab10_original': (incumbent, True),
                 'lab10_retuned': (best, True)}
        jobs = {k: pool.submit(evaluate, x, args.validation_runs, validation_seed, lab10)
                for k, (x, lab10) in cases.items()}
        validation = {k: f.result() for k, f in jobs.items()}

    setup = mc_bank2.make_bp(theta=best)
    result = dict(filter='bank', members=4, active_bank_members=[0, 3],
                  optimized_params=[name for name, enabled in zip(names, active) if enabled],
                  controller='lab10', two_head=True,
                  params=dict(zip(names, best.tolist())), incumbent=INCUMBENT.name,
                  track_dt_s=setup.track_dt, roll_max_deg=setup.point_roll_max_deg,
                  roll_rate_deg_s=setup.point_roll_rate_deg_s, imu_model=setup.imu_model,
                  tracker_performance='v3',
                  release_rate_deg_s=[3, -2, 4], ctrl_use_est=True,
                  generations=args.generations, popsize=args.popsize, train_runs=args.runs,
                  cma_seed=args.seed, train_seed=train_seed, selection_seed=selection_seed,
                  validation_seed=validation_seed, selected_generation=chosen,
                  train_stress_offsets=TRAIN_STRESS, selection_stress_offsets=SELECT_STRESS,
                  selection_improved=selection[chosen]['score'] < selection[0]['score'],
                  initial=initial, history=history, selection=selection,
                  validation=validation, wall_s=perf_counter() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(validation, indent=2), flush=True)
    print(f'wrote {args.out}', flush=True)


if __name__ == '__main__':
    main()
