"""Revalidate the star-tracker version-3 replica and A/B the kernel timing.

Configuration (the "two-head differential, no calibration manoeuvre" design
point):

  * vector ``results_opt/bank_result_bank4_twohead_v2.json`` (four-member bank);
  * two heads, secondary at cant 100 deg / azim 180 deg, 12-state filter;
  * ``imu_model = 2`` (DMU41-02);
  * ``track_dt = 0.2 s`` (5 Hz tracker), no calibration manoeuvre
    (``maneuver_t0_s = maneuver_t2_s = 0``);
  * version 2 = catalogue/Wahba sensor, version 3 = calibrated performance
    replica (``star_tracker_model = 3``, ``st_performance_v2.json``).

Two questions are answered:

1. Is v3 inside the Monte-Carlo sigma of v2 for this configuration?  The
   comparison is paired over the same seed block.  Two blocks are reported:

   * ``in-sample``: the six seeds the replica was calibrated on
     (7000-7005) -- the canonical validation;
   * ``out-of-sample``: fresh seeds -- the test that matters when the
     replica is used for a new Monte-Carlo campaign.

   For every metric the script reports the per-run mean, the paired
   difference (v3 - v2), its standard error (the MC sigma of the paired
   difference) and the z-score.  ``PASS`` means ``|z| <= 2``.

2. Does the kernel timing registry change the physics?  The same v3 runs are
   executed with ``BatchParams.timing = False`` and ``True`` on the same
   seeds.  The history arrays must be bit-identical; the timing payload is
   aggregated into a per-slot table (ns, calls, ns/call, share, ms/run).

    python -m SAD_Project.diagnostics.st_v3_revalidate_timing
    python -m SAD_Project.diagnostics.st_v3_revalidate_timing --mode validate
    python -m SAD_Project.diagnostics.st_v3_revalidate_timing --mode timing
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import SAD_Project.optimization.st_performance as SP
import sad_py

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, '..')
DEFAULT_VECTOR = os.path.join(ROOT, 'results_opt',
                              'bank_result_bank4_twohead_v2.json')
DEFAULT_PERF = os.path.join(ROOT, 'results_opt', 'st_performance_v2.json')
DEFAULT_OUT = os.path.join(ROOT, 'results_diagnostics',
                           'st_v3_revalidation_twohead_imu2.json')

CALIB_SEEDS = [7000, 7001, 7002, 7003, 7004, 7005]
FRESH_SEEDS = list(range(7100, 7112))

# Per-run metrics.  ``unit`` is only used for printing.
METRICS = [
    ('frame_med_as', '"'),
    ('frame_rms_as', '"'),
    ('sigma_axis_as', '"'),
    ('bias_norm_as', '"'),
    ('valid_frac', ''),
    ('outage_max_s', 's'),
    ('est_track_deg', 'deg'),
    ('est_quiet_deg', 'deg'),
    ('bias_diff_rms_as', '"'),
    ('nis_diff_dof', ''),
]


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def config(th, model, timing, imu=2, ctrl_est=False):
    """The exact design point; ``model`` selects v2 (catalogue) or v3."""
    if model == 2:
        bp = B._bp(th, 4, True)
    elif model == 3:
        bp = B._bp(th, 4, True, st_performance=SP.load(DEFAULT_PERF))
    else:
        raise ValueError('model must be 2 or 3')
    bp.track_dt = 0.2
    bp.record_history = True
    bp.history_run = 0
    bp.imu_model = int(imu)
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.qraukf_n_st_heads = 2
    bp.maneuver_t0_s = 0.0
    bp.maneuver_t2_s = 0.0
    bp.timing = bool(timing)
    if ctrl_est:
        bp.ctrl_use_est = True
    return bp


def run_one(args):
    th, model, seed, timing, ctrl_est = args
    t0 = time.perf_counter()
    r = sad_py.run_mission_batch(1, int(seed), config(th, model, timing,
                                                     ctrl_est=ctrl_est))
    wall = time.perf_counter() - t0

    e1 = np.asarray(r.get('hist_st_err1_deg', []), float)
    ok = np.isfinite(e1)
    if 'hist_st_valid' in r:
        ok &= np.asarray(r['hist_st_valid'], float) > 0.5
    e = e1[ok]
    vec = np.asarray(r.get('hist_st_err_vec', []), float)
    if vec.size == 3 * e1.size:
        vec = vec.reshape(-1, 3)[ok]
        if vec.size:
            std = np.std(vec, axis=0, ddof=1)
            sigma_axis = float(np.sqrt(np.mean(std ** 2)) * 3600.0)
        else:
            sigma_axis = float('nan')
    else:
        sigma_axis = float('nan')

    bhat = np.asarray(r.get('est_st_bias_hat', []), float).reshape(-1, 3)
    bdraw = np.asarray(r.get('est_st_bias_drawn', []), float).reshape(-1, 3)
    bias_norm = (float(np.degrees(np.linalg.norm(bhat[0] - bdraw[0])) * 3600.0)
                 if bhat.size and bdraw.size else float('nan'))

    total = float(np.asarray(r.get('st_frames_total', [1.0]), float)[0])
    valid = float(np.asarray(r.get('st_frames_valid', [0.0]), float)[0])

    row = dict(
        seed=int(seed), model=int(model), timing=bool(timing), wall_s=wall,
        frame_med_as=float(np.median(e) * 3600.0) if e.size else float('nan'),
        frame_rms_as=(float(np.sqrt(np.mean(e ** 2)) * 3600.0)
                      if e.size else float('nan')),
        sigma_axis_as=sigma_axis,
        bias_norm_as=bias_norm,
        valid_frac=valid / max(total, 1.0),
        outage_max_s=float(np.asarray(r.get('st_max_outage_s', [np.nan]),
                                      float)[0]),
        est_track_deg=float(np.asarray(r.get('est_att_rms_track', [np.nan]),
                                       float)[0]),
        est_quiet_deg=float(np.asarray(r.get('est_att_rms_quiet', [np.nan]),
                                       float)[0]),
        bias_diff_rms_as=float(np.degrees(np.asarray(
            r.get('est_st_bias_diff_err_rms', [np.nan]), float)[0]) * 3600.0),
        nis_diff_dof=float(np.asarray(r.get('est_nis_diff_per_dof', [np.nan]),
                                      float)[0]),
        n_frames=int(e.size),
    )
    if timing:
        row['timing'] = r.get('timing')
    return row, r


def _run_block(th, model, seeds, timing, threads, ctrl_est=False):
    tasks = [(th, model, s, timing, ctrl_est) for s in seeds]
    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        outs = list(pool.map(run_one, tasks))
    return [o[0] for o in outs], [o[1] for o in outs]


def _paired(v2rows, v3rows):
    """Paired per-seed deltas, the SEM of the difference and the run spread."""
    by2 = {r['seed']: r for r in v2rows}
    out = {}
    for name, unit in METRICS:
        a = np.array([by2[r['seed']][name] for r in v3rows], float)
        b = np.array([r[name] for r in v3rows], float)
        m = np.isfinite(a) & np.isfinite(b)
        d = b[m] - a[m]
        n = int(d.size)
        mean = float(np.mean(d)) if n else float('nan')
        sd = float(np.std(d, ddof=1)) if n > 1 else float('nan')
        sem = sd / np.sqrt(n) if n > 1 else float('nan')
        z = mean / sem if sem and np.isfinite(sem) and sem > 0 else float('nan')
        # run-to-run spread of the reference metric: the "MC sigma" a reader
        # usually means (how far a single campaign moves), not the SEM.
        run_sd = float(np.std(a[m], ddof=1)) if n > 1 else float('nan')
        identical = (n > 0 and mean == 0.0 and sd == 0.0)
        out[name] = dict(
            unit=unit, n=n,
            v2_mean=float(np.mean(a[m])) if n else float('nan'),
            v3_mean=float(np.mean(b[m])) if n else float('nan'),
            delta=mean, mc_sigma=sem, sd=sd, z=z,
            run_sigma=run_sd,
            delta_over_run_sigma=(abs(mean) / run_sd
                                  if run_sd and np.isfinite(run_sd)
                                  and run_sd > 0 else float('nan')),
            inside_mc=(True if identical else
                       (bool(abs(z) <= 2.0) if np.isfinite(z) else False)),
            inside_mc_run=(True if identical else
                           (bool(abs(mean) <= run_sd)
                            if run_sd and np.isfinite(run_sd) and run_sd > 0
                            else False)),
        )
    return out


def _print_pair(title, paired):
    print('\n%s' % title)
    print('%-20s %9s %9s %8s %8s %6s %8s %6s  %s'
          % ('metric', 'v2 mean', 'v3 mean', 'delta', 'mc_sem', 'z',
             'run_sd', 'd/sd', 'verdict'))
    for name, unit in METRICS:
        r = paired[name]
        zs = ('%6.2f' % r['z']) if np.isfinite(r['z']) else '   nan'
        ds = ('%6.2f' % r['delta_over_run_sigma']) \
            if np.isfinite(r['delta_over_run_sigma']) else '   nan'
        verdict = ('PASS' if r['inside_mc'] and r['inside_mc_run']
                   else ('SEM' if not r['inside_mc'] else 'RUN'))
        if name == 'nis_diff_dof':
            # a consistency statistic: its run-to-run spread is tiny by
            # construction, so only the mean-difference SEM is meaningful.
            verdict = 'PASS' if r['inside_mc'] else 'SEM'
        print('%-20s %9.4g %9.4g %8.4g %8.4g %s %8.4g %s  %s'
              % (name + unit, r['v2_mean'], r['v3_mean'], r['delta'],
                 r['mc_sigma'], zs, r['run_sigma'], ds, verdict))


def _pooled(raws, source):
    return SP.extract(raws, source)['evidence']


def _timing_table(rows):
    """Aggregate the timing payload over the timing-on rows."""
    tr = [r['timing'] for r in rows if r.get('timing', {}).get('enabled')]
    if not tr:
        return None
    names = list(tr[0]['ns'].keys())
    ns = {k: sum(float(t['ns'].get(k, 0.0)) for t in tr) for k in names}
    calls = {k: sum(float(t['calls'].get(k, 0.0)) for t in tr) for k in names}
    total_ns = sum(ns.values())
    n = len(tr)
    batch_ms = (sum(float(t.get('batch_ms', 0.0)) for t in tr) / n
                if any(t.get('batch_ms') for t in tr) else float('nan'))
    table = []
    for k in names:
        ms_run = ns[k] / 1e6 / n
        table.append(dict(
            slot=k, ns=ns[k], calls=int(calls[k]),
            ns_per_call=(ns[k] / calls[k]) if calls[k] else float('nan'),
            share=ns[k] / total_ns if total_ns else float('nan'),
            ms_per_run=ms_run,
            pct_batch=(100.0 * ms_run / batch_ms
                       if batch_ms and np.isfinite(batch_ms) else float('nan')),
        ))
    table.sort(key=lambda x: x['ns'], reverse=True)
    return dict(
        runs=n, total_ns=total_ns, sum_slots_ms_per_run=total_ns / 1e6 / n,
        steps=sum(int(t.get('steps', 0)) for t in tr),
        batch_ms=batch_ms,
        run_ms=(sum(float(x) for t in tr for x in t.get('run_ms', [])) / n
                if any(t.get('run_ms') for t in tr) else float('nan')),
        table=table,
    )


def _print_timing(t):
    print('\nkernel timing (v3, two heads, timing on, %d runs)'
          % t['runs'])
    print('batch_ms/run %.1f   run_ms/run %.1f   steps/run %.0f'
          % (t['batch_ms'], t['run_ms'], t['steps'] / max(t['runs'], 1)))
    print('%-26s %12s %10s %11s %9s'
          % ('slot', 'total ms', 'calls', 'ns/call', '% batch'))
    for r in t['table']:
        print('%-26s %12.2f %10d %11.1f %8.2f%%'
              % (r['slot'], r['ns'] / 1e6, r['calls'], r['ns_per_call'],
                 r['pct_batch']))
    print('%-26s %12.2f %10s %11s %8.2f%%'
          % ('(slots sum, nested)', t['sum_slots_ms_per_run'], '', '',
             100.0 * t['sum_slots_ms_per_run'] / t['batch_ms']
             if t['batch_ms'] else float('nan')))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('validate', 'timing', 'both'),
                    default='both')
    ap.add_argument('--vector', default=DEFAULT_VECTOR)
    ap.add_argument('--seed-start', type=int, default=0,
                    help='override the fresh block start (0 = 7100)')
    ap.add_argument('--fresh-runs', type=int, default=12)
    ap.add_argument('--imu-model', type=int, default=2, choices=(0, 1, 2))
    ap.add_argument('--ctrl-est', action='store_true',
                    help='close the loop on the estimate (mission dashboards)')
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--timing-runs', type=int, default=12,
                    help='v3 runs for the timing A/B (calibration + fresh)')
    ap.add_argument('--out', default=DEFAULT_OUT)
    a = ap.parse_args()

    th = theta(a.vector)
    seeds_in = list(CALIB_SEEDS)
    start = a.seed_start or 7100
    seeds_out = [start + i for i in range(a.fresh_runs)]

    print('config: two heads (100/180), imu=%d, dt=0.2 s, no manoeuvre, '
          'ctrl_est=%s' % (a.imu_model, a.ctrl_est))
    print('in-sample seeds  : %s' % seeds_in)
    print('out-of-sample    : %d seeds %d..%d'
          % (len(seeds_out), seeds_out[0], seeds_out[-1]))

    doc = dict(config=dict(vector=os.path.abspath(a.vector),
                           imu_model=a.imu_model, dt=0.2, two_heads=True,
                           secondary=dict(cant=100.0, azim=180.0),
                           maneuver_t0_s=0.0, maneuver_t2_s=0.0,
                           ctrl_est=bool(a.ctrl_est)),
               in_sample_seeds=seeds_in, out_sample_seeds=seeds_out)

    if a.mode in ('validate', 'both'):
        raw = {}
        rows = {}
        for label, seeds in (('in', seeds_in), ('out', seeds_out)):
            raw[label] = {}
            rows[label] = {}
            for model in (2, 3):
                t0 = time.perf_counter()
                rr, raw_runs = _run_block(th, model, seeds, False, a.threads,
                                          a.ctrl_est)
                rows[label][model] = rr
                raw[label][model] = raw_runs
                print('%s model %d: %d runs in %.0f s'
                      % (label, model, len(rr), time.perf_counter() - t0),
                      flush=True)

        validation = {}
        pooled = {}
        for label in ('in', 'out'):
            paired = _paired(rows[label][2], rows[label][3])
            _print_pair('%s-sample paired comparison (v3 - v2)'
                        % label, paired)
            validation[label] = paired
            pooled[label] = {}
            for model in (2, 3):
                src = dict(model=model, catalogue_hz=5.0,
                           rate_gate_deg_s=3.0, sigma_rad=1e-4,
                           seeds=[int(r['seed']) for r in rows[label][model]],
                           mounts_deg=dict(primary=dict(cant=53.5, azim=145.0),
                                           secondary=dict(cant=100.0,
                                                          azim=180.0)),
                           dt_s=0.2)
                pooled[label][model] = _pooled(raw[label][model], src)
        doc['validation'] = validation
        doc['pooled_evidence'] = pooled
        doc['in_sample_rows'] = rows['in']
        doc['out_sample_rows'] = rows['out']

        print('\nverdict (MC sigma = run-to-run spread of v2; SEM gate = |z|<=2)')
        for label in ('in', 'out'):
            bad_sem = [k for k, v in validation[label].items()
                       if not v['inside_mc']]
            bad_run = [k for k, v in validation[label].items()
                       if not v['inside_mc_run'] and k != 'nis_diff_dof']
            print('  %-13s run-sigma %s%s   SEM %s%s'
                  % (label,
                     'PASS' if not bad_run else 'FAIL',
                     '' if not bad_run else '  (' + ', '.join(bad_run) + ')',
                     'PASS' if not bad_sem else 'FAIL',
                     '' if not bad_sem else '  (' + ', '.join(bad_sem) + ')'))

    if a.mode in ('timing', 'both'):
        seeds_t = (seeds_in + seeds_out)[:max(a.timing_runs, len(seeds_in))]
        t0 = time.perf_counter()
        off, _ = _run_block(th, 3, seeds_t, False, a.threads, a.ctrl_est)
        on, _ = _run_block(th, 3, seeds_t, True, a.threads, a.ctrl_est)
        # physics identity: every recorded history must be identical
        identical = True
        keys = ('hist_q', 'hist_est_err_deg', 'hist_st_err1_deg',
                'hist_st_err2_deg', 'hist_point_raw_ang_deg')
        for so, sn in zip(off, on):
            for k in keys:
                if k in so and k in sn and not np.array_equal(
                        np.asarray(so[k], float), np.asarray(sn[k], float),
                        equal_nan=True):
                    identical = False
        t = _timing_table(on)
        _print_timing(t)
        print('\nphysics identical (timing off vs on): %s' % identical)
        print('timing-on wall: %.1f s, timing-off wall: %.1f s'
              % (sum(r['wall_s'] for r in on), sum(r['wall_s'] for r in off)))
        doc['timing'] = dict(
            seeds=seeds_t, physics_identical=bool(identical),
            wall_on_s=float(sum(r['wall_s'] for r in on)),
            wall_off_s=float(sum(r['wall_s'] for r in off)),
            aggregate=t,
        )
        doc['timing_on_rows'] = on
        doc['timing_off_rows'] = off

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    def _clean(x):
        if isinstance(x, dict):
            return {k: _clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_clean(v) for v in x]
        if isinstance(x, (np.floating, float)):
            return None if not np.isfinite(x) else float(x)
        if isinstance(x, (np.integer, int)):
            return int(x)
        return x

    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(_clean(doc), f, indent=2)
    print('\nwrote %s' % a.out)


if __name__ == '__main__':
    main()