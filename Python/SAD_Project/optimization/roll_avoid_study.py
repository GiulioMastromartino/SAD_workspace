"""Roll about the target line of sight against the Earth-limb keep-out.

The payload fixes where body +X points; the roll is free.  Rolling about +X
sweeps the canted tracker boresight on a cone of half-angle `st_mount_cant_deg`,
so the roll can hold that boresight out of the limb keep-out (30 deg above the
horizon) that costs the primary head 421 s of one pass.

    python -m SAD_Project.optimization.roll_avoid_study
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import sad_py

RE = 6378.137e3
CASES = [('off (flight)', False, 0.0, 0.0, '#c2302b'),
         ('roll <= 40 deg', True, 40.0, 1.0, '#c9a227'),
         ('roll <= 60 deg', True, 60.0, 1.0, '#1e7f4f'),
         ('roll <= 90 deg', True, 90.0, 2.0, '#4a6d8c')]


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def dcm_bqi(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def clearance(t, q, r, cant, azim):
    c, a = np.radians(cant), np.radians(azim)
    b_body = np.array([np.sin(c) * np.cos(a), np.sin(c) * np.sin(a), np.cos(c)])
    rn = np.linalg.norm(r, axis=1)
    out = np.empty(len(t))
    for i in range(len(t)):
        M = dcm_bqi(q[i])
        b = M @ b_body
        ang = np.degrees(np.arccos(np.clip(-np.dot(b, r[i]) / rn[i], -1.0, 1.0)))
        out[i] = ang - np.degrees(np.arcsin(RE / rn[i]))
    return out


def main():
    import argparse
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--result', default=os.path.join(
        here, '..', 'results_opt', 'bank_result_bank4_twohead_v2.json'))
    a = ap.parse_args()
    path = a.result
    th = theta(path)
    seed = 830000

    fig, axs = plt.subplots(1, 2, figsize=(13.2, 4.6),
                            gridspec_kw=dict(width_ratios=[1.55, 1.0]))
    rows = []
    for lbl, avoid, maxdeg, rate, col in CASES:
        bp = B._bp(th, 4, True)
        bp.point_roll_avoid = avoid
        bp.point_roll_max_deg = maxdeg
        bp.point_roll_rate_deg_s = rate
        bp.point_roll_release_deg_s = 0.25 if avoid else 0.0
        bp.record_history = True
        r = sad_py.run_mission_batch(1, seed, bp)
        t = np.array(r['hist_t'])
        q = np.array(r['hist_q']).reshape(len(t), 4)
        rv = np.array(r['hist_r']).reshape(len(t), 3)
        cl = clearance(t, q, rv, 53.5, 145.0)
        bias = np.array(r['hist_point_roll_deg'], float)
        m = (t >= 7800) & (t <= 8500)
        axs[0].plot(t[m], cl[m], lw=1.1, color=col, label=lbl)
        axs[1].plot(t[m], bias[m], lw=1.1, color=col, label=lbl)
        rows.append((lbl, float(r['st_max_outage_s'][0]),
                     100.0 * float(np.mean(np.array(r['hist_st_valid'], float) > 0.5)),
                     3600.0 * float(r['est_att_rms_track'][0]),
                     float(np.max(np.abs(bias))), 1e3 * float(r['fuel_used'][0])))
        print('%-16s longest gap %4.0f s   valid %5.1f %%   est %5.0f"   '
              'max|roll| %4.0f deg   fuel %.3f mg' % rows[-1])

    axs[0].axhline(30.0, ls='--', lw=1.0, color='#333333')
    axs[0].text(8500, 31.5, '30 deg keep-out', ha='right', fontsize=9, color='#333333')
    axs[0].set_xlabel('mission time [s]')
    axs[0].set_ylabel('boresight clearance above the Earth limb [deg]')
    axs[0].set_title('a — primary head clearance through the second pass', fontsize=10.5)
    axs[0].grid(alpha=0.22); axs[0].legend(fontsize=8.5, loc='lower left')

    axs[1].set_xlabel('mission time [s]')
    axs[1].set_ylabel('roll bias about +X [deg]')
    axs[1].set_title('b — what the payload is asked to roll', fontsize=10.5)
    axs[1].grid(alpha=0.22); axs[1].legend(fontsize=8.5, loc='upper left')

    fig.suptitle('Roll about the target line of sight against the limb keep-out '
                 '(seed %d)' % seed, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(here, '..', 'results_opt', 'fig_roll_avoid.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print('wrote %s' % out)


if __name__ == '__main__':
    main()
