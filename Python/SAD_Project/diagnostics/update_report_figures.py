"""Regenerate every data figure of the report, resumably.

Each entry names the module that produces it, the arguments, the generated file
in ``results_opt`` and the file the report includes (they are not always the
same name -- the report renamed several).  A figure is skipped when it was
completed on a previous run and its report copy is still newer than the state
entry, so an interrupted multi-hour sweep can be resumed with the same command.

    python -m SAD_Project.diagnostics.update_report_figures --list
    python -m SAD_Project.diagnostics.update_report_figures
    python -m SAD_Project.diagnostics.update_report_figures --only mount
    python -m SAD_Project.diagnostics.update_report_figures --force joint_mount
    python -m SAD_Project.diagnostics.update_report_figures --pdf

The two online/offline Monte-Carlo figures are listed as manual: they come from
a separate study (``validate_offline_online_1000mc.py``) that does not persist
the per-run arrays the histograms need, and their captions state that they are
pre-correction and retained for the comparison.

Exit code: 0 when every selected step is done (or skipped), 1 otherwise.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))   # Project/
PY_ROOT = os.path.join(ROOT, 'Python')
RESULTS = os.path.join(ROOT, 'Python', 'SAD_Project', 'results_opt')
FIGS = os.path.join(ROOT, 'Report', 'Figures')
REPORT = os.path.join(ROOT, 'Report')
STATE = os.path.join(RESULTS, 'report_figures_state.json')
LOGS = os.path.join(RESULTS, 'logs')
VECTOR = os.path.join(RESULTS, 'bank_result_bank4_twohead_v2.json')

OFF = 'SAD_Project.optimization.'

# key, module, args, outputs [(results_opt name, report name)], manual note
FIGURES = [
    dict(key='dashboard', module=OFF + 'mission_dashboard',
         args=['--runs', '60'],
         out=[('fig_mission_dashboard.png', 'fig_mission_dashboard.png')],
         desc='mission dashboard, flight + fused design point (60 runs)'),
    dict(key='dashboard_roll90', module=OFF + 'mission_dashboard',
         args=['--runs', '60', '--roll-avoid', '--roll-max', '90',
               '--roll-rate', '2',
               '--out', os.path.join(RESULTS, 'fig_mission_dashboard_roll90.png')],
         out=[('fig_mission_dashboard_roll90.png',
               'fig_mission_dashboard_roll90.png')],
         desc='mission dashboard with the roll-avoid 90 deg clamp (60 runs)'),
    dict(key='pointing_map', module=OFF + 'pointing_map',
         args=['--runs', '6'],
         out=[('fig_pointing_map.png', 'fig_pointing_map.png'),
              ('fig_pointing_map_ground.png', 'fig_pointing_map_ground.png'),
              ('fig_pointing_map_ground_log.png',
               'fig_pointing_map_ground_log.png'),
              ('fig_pointing_map_ground_m.png',
               'fig_pointing_map_ground_m.png'),
              ('fig_pointing_map_ground_p90.png',
               'fig_pointing_map_ground_p90.png')],
         desc='sky-plane and ground pointing maps (5 views)'),
    dict(key='steady_floor', module=OFF + 'steady_floor_study',
         args=['--result', VECTOR],
         out=[('fig_steady_floor.png', 'fig_steady_floor.png')],
         desc='steady-state floor study'),
    dict(key='est_budget', module=OFF + 'plot_error_budget_fusion',
         args=[],
         out=[('fig_error_budget_fusion.png', 'fig_est_budget_twohead.png')],
         desc='two-head error budget (gap 422 -> 22 s)'),
    dict(key='rate_variants', module=OFF + 'variant_comparison',
         args=['--result', VECTOR],
         out=[('fig_variants.png', 'fig_rate_variants.png')],
         desc='rate-source variant comparison'),
    dict(key='pointing_cone', module=OFF + 'plot_pointing_error',
         args=['--out', os.path.join(RESULTS, 'fig_pointing_cone.png')],
         out=[('fig_pointing_cone.png', 'fig_pointing_cone.png')],
         desc='pointing error to the commanded target, one vs two heads'),
    dict(key='guidance', module=OFF + 'guidance_audit',
         args=['--figure', os.path.join(RESULTS, 'fig_guidance_handover.png'),
               '--runs', '5', '--vector', VECTOR],
         out=[('fig_guidance_handover.png', 'fig_guidance_handover.png')],
         desc='guidance hand-over into a pass'),
    dict(key='roll_avoid', module=OFF + 'roll_avoid_study',
         args=['--result', VECTOR],
         out=[('fig_roll_avoid.png', 'fig_roll_avoid.png')],
         desc='roll-avoid study'),
    dict(key='thruster', module=OFF + 'thruster_preset_study',
         args=['--n', '8'],
         out=[('fig_thruster_presets.png', 'fig_thruster_presets.png')],
         desc='thruster presets'),
    dict(key='joint_mount', module=OFF + 'joint_mount_sweep',
         args=[],
         out=[('fig_joint_mount.png', 'fig_joint_mount.png')],
         desc='joint mount sweep (full: 30 deg grid, 2 runs/cell, 2 rounds)',
         heavy=True),
    dict(key='mount_cost', module=OFF + 'mount_floor_sweep',
         args=[],
         out=[('fig_mount_floor.png', 'fig_mount_cost.png')],
         desc='mounting surface (full: 2.5 deg grid, 2 runs/cell)',
         heavy=True),
    dict(key='mc_track_rms', module=None, args=None,
         out=[('', 'fig_mc_track_rms.png')],
         desc='online/offline MC histograms (manual: raw arrays not persisted)'),
    dict(key='mc_summary', module=None, args=None,
         out=[('', 'fig_mc_summary.png')],
         desc='online/offline MC p50 by variant (manual)'),
]


def load_state():
    if os.path.exists(STATE):
        try:
            return json.load(open(STATE))
        except Exception:
            pass
    return {}


def save_state(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump(st, open(STATE, 'w'), indent=1)


def _cmd(entry):
    return ' '.join([sys.executable, '-m', entry['module']] + list(entry['args']))


def done(entry, st):
    rec = st.get(entry['key'])
    if not rec or not rec.get('ok'):
        return False
    # A changed command (new args/vector) or a newer producer invalidates the
    # figure: the old state only compared output mtimes, so a vector/config
    # change was silently skipped.
    if rec.get('cmd') != _cmd(entry):
        return False
    if entry['module'] is not None:
        mod = os.path.join(PY_ROOT, *entry['module'].split('.')) + '.py'
        if os.path.exists(mod) and os.path.getmtime(mod) > rec.get('finished_at', 0.0) + 1.0:
            return False
    for _, report_name in entry['out']:
        p = os.path.join(FIGS, report_name)
        if not os.path.exists(p):
            return False
        # the copy must be at least as new as the recorded completion
        if os.path.getmtime(p) + 1.0 < rec.get('finished_at', 0.0):
            return False
    return True


def one(entry, st, dry):
    key = entry['key']
    if entry['module'] is None:
        print('%-14s MANUAL  %s' % (key, entry['desc']))
        return None
    cmd = [sys.executable, '-m', entry['module']] + list(entry['args'])
    print('%-14s RUN     %s' % (key, entry['desc']))
    if dry:
        print('               ' + ' '.join(cmd))
        return None
    os.makedirs(LOGS, exist_ok=True)
    log = os.path.join(LOGS, 'update_%s.log' % key)
    t0 = time.time()
    with open(log, 'w') as fh:
        fh.write('$ ' + ' '.join(cmd) + '\n')
        fh.flush()
        r = subprocess.run(cmd, cwd=PY_ROOT, stdout=fh,
                           stderr=subprocess.STDOUT)
    dt = time.time() - t0
    rec = dict(ok=(r.returncode == 0), returncode=r.returncode,
               finished_at=time.time(), seconds=round(dt, 1),
               cmd=' '.join(cmd), log=os.path.relpath(log, ROOT))
    missing = [src for src, _ in entry['out'] if not os.path.exists(
        os.path.join(RESULTS, src))]
    if missing:
        rec['ok'] = False
        rec['missing'] = missing
    if rec['ok']:
        for src, report_name in entry['out']:
            shutil.copyfile(os.path.join(RESULTS, src),
                            os.path.join(FIGS, report_name))
        print('%-14s OK      %.0f s  log %s' % (key, dt, rec['log']))
    else:
        print('%-14s FAILED  rc=%d  log %s' % (key, r.returncode, rec['log']))
    st[key] = rec
    save_state(st)
    return rec


def compile_pdf():
    print('pdf            tectonic full_disturbance.tex')
    log = os.path.join(LOGS, 'update_pdf.log')
    os.makedirs(LOGS, exist_ok=True)
    with open(log, 'w') as fh:
        r = subprocess.run(['tectonic', 'full_disturbance.tex'], cwd=REPORT,
                           stdout=fh, stderr=subprocess.STDOUT)
    print('pdf            %s  log %s' % ('OK' if r.returncode == 0 else 'FAILED',
                                        os.path.relpath(log, ROOT)))
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--key', '--only', dest='only', action='append', default=[],
                    help='substring(s) of the figure key to run')
    ap.add_argument('--force', action='append', default=[],
                    help='key(s) to redo even when marked done')
    ap.add_argument('--force-all', action='store_true')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--skip-heavy', action='store_true',
                    help='leave out the two multi-hour mount sweeps')
    ap.add_argument('--pdf', action='store_true',
                    help='recompile the report with tectonic at the end')
    ap.add_argument('--continue-on-error', action='store_true')
    args = ap.parse_args()

    selected = [e for e in FIGURES
                if (not args.only or any(o in e['key'] for o in args.only))
                and not (args.skip_heavy and e.get('heavy'))]
    if args.list:
        st = load_state()
        for e in FIGURES:
            mark = 'manual' if e['module'] is None else (
                'done' if done(e, st) else 'todo')
            print('%-14s %-6s %s' % (e['key'], mark, e['desc']))
        return 0

    st = load_state()
    ok_all = True
    for e in selected:
        force = args.force_all or e['key'] in args.force
        if not force and e['module'] is not None and done(e, st):
            print('%-14s SKIP    done (use --force %s to redo)'
                  % (e['key'], e['key']))
            continue
        rec = one(e, st, args.dry_run)
        if rec is not None and not rec['ok']:
            ok_all = False
            if not args.continue_on_error:
                break

    if args.pdf and not args.dry_run:
        ok_all = compile_pdf() and ok_all
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())