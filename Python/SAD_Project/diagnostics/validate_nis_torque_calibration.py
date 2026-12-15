"""Train an inertia/torque correction policy offline and test its NIS gate."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.stats import spearmanr

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT, build, period_of
from SAD_Project.diagnostics.fit_dynamic_torque import fit_dynamic
from SAD_Project.diagnostics.joint_ground_calibration import BLOCKS, fit_joint_with_gyro
from SAD_Project.diagnostics.validate_calibrated_torque_pointing import measure
from SAD_Project.diagnostics.validate_calibrated_torque_response import nominal_inertia
from SAD_Project.diagnostics.validate_inertia_torque_pointing import (
    EXPERIMENT_OFFSETS, fit_inertia, fit_powered, inertia_rows,
)

TRAIN_SEED, TEST_SEED = 996000, 997000
TRAIN_N, TEST_N = 12, 8
WEIGHTS = tuple(product((0., .5, 1.), repeat=2))
OUTPUT = PROJECT/'Python/SAD_Project/results_diagnostics/nis_torque_calibration'


def finite_mean(values):
    values = np.asarray(values)
    good = np.isfinite(values)
    if not good.any():
        raise ValueError('No valid filter consistency samples in the scoring window')
    return float(values[good].mean())


def run(seed, policy, trace=False, *, observer_tau_s=0., observer_rate=False,
        observer_attitude=True, rigid_body_midpoint=False, disturbance_rejection=False,
        diagnose_increment=False):
    import sad_py

    bp = build('Low-elevation intercept', True, 0)
    bp.record_torque_diag = True
    bp.est_disturbance_observer_tau_s = observer_tau_s
    bp.est_disturbance_observer_epoch_s = BLOCKS[0][1]
    bp.est_disturbance_observer_rate = observer_rate
    bp.est_disturbance_observer_attitude = observer_attitude
    bp.est_rigid_body_midpoint = rigid_body_midpoint
    bp.ctrl_disturbance_rejection = disturbance_rejection
    nominal = nominal_inertia(bp)
    coasts = [[lo+delta for delta in EXPERIMENT_OFFSETS] for lo, _ in BLOCKS]
    bp.inertia_coast_start_s = [start for episode in coasts for start in episode]
    fits = []

    def calibrate(index, history):
        lo, hi = BLOCKS[index]
        time = np.asarray(history['hist_t']) - bp.track_dt
        nis = finite_mean(np.asarray(history['hist_nis'])[(time >= lo) & (time < hi)])
        if isinstance(policy, tuple):
            weights = policy
        else:
            rule = policy[index]
            below = rule['threshold'] is None or nis <= rule['threshold']
            weights = WEIGHTS[rule['low'] if below else rule['high']]
        mount, _, gyro = fit_joint_with_gyro(history, BLOCKS[:index+1])
        if gyro is None:
            raise RuntimeError(f'Gyro bias fit failed for seed {seed}, pass {index+1}')
        inertia, _ = fit_inertia(inertia_rows(history, coasts[index], gyro[index], bp.track_dt),
                                 nominal)
        gain, _ = fit_powered(history, BLOCKS[index], coasts[index], inertia, gyro[index], bp.track_dt)
        dynamic = fit_dynamic(history, BLOCKS[index], coasts[index], inertia, gyro[index],
                              bp.track_dt, gain)
        inertia_weight, torque_weight = weights
        effective_inertia = nominal + inertia_weight*(inertia-nominal)
        effective_gain = 1.+torque_weight*(np.asarray(dynamic['torque_gain'])-1.)
        lag = torque_weight*np.asarray(dynamic['lag_s'])
        deadband = torque_weight*np.asarray(dynamic['deadband_nm'])
        fits.append(dict(prepass_nis=nis, weights=list(weights),
                         fitted_inertia=inertia.tolist(), applied_inertia=effective_inertia.tolist(),
                         fitted_gain=dynamic['torque_gain'], applied_gain=effective_gain.tolist(),
                         applied_lag_s=lag.tolist(), applied_deadband_nm=deadband.tolist()))
        return dict(inertia=effective_inertia, torque_gain=effective_gain, mount_bias=mount,
                    lag_s=lag, deadband_nm=deadband)

    h = sad_py.run_mission_batch(1, seed, bp, calibration_epochs=[hi for _,hi in BLOCKS],
                                 calibration=calibrate)
    if h['failed'][0] or not h['reached_track'][0]:
        raise RuntimeError(f'Mission tracking failed on seed {seed}')
    period = period_of(bp)
    pointing, volume = measure(h, period)
    t = np.asarray(h['hist_t'])
    visible = np.asarray(h['hist_point_vis'], dtype=bool)
    pa = np.asarray(h['hist_point_raw_ang_deg'])*3600.
    nis, nees = (np.asarray(h[k]) for k in ('hist_nis','hist_nees_att'))
    actual = h['hist_actuator_tau'].reshape(-1,3)
    predicted = h['hist_model_tau'].reshape(-1,3)
    net = h['hist_net_tau'].reshape(-1,3)
    command = np.asarray(h['hist_tau_cmd']).reshape(-1,3)
    truth_i = np.asarray(h['plant_inertia_diag'])
    rate_error = (h['hist_feedback_rate'].reshape(-1,3) -
                  np.asarray(h['hist_w']).reshape(-1,3)) * (180.*3600./np.pi)
    if diagnose_increment:
        from scipy.spatial.transform import Rotation

        q = Rotation.from_quat(np.asarray(h['hist_q']).reshape(-1,4))
        rotation_step = (q[:-1].inv()*q[1:]).as_rotvec()
        w = np.asarray(h['hist_w']).reshape(-1,3)[:-1]
        dt = np.diff(t)[:,None]
        euler = np.cross(w,w*truth_i)
        # Truth initial rate is used only here to isolate propagation error
        # from gyro noise, feedback changes, and filter bias.
        increments = {
            'command_simple': w*dt+.5*dt**2*command[1:]/nominal,
            'net_model_simple': w*dt+.5*dt**2*predicted[1:]/nominal,
            'command_rigid': w*dt+.5*dt**2*(command[1:]-euler)/nominal,
            'net_model_rigid': w*dt+.5*dt**2*(predicted[1:]-euler)/nominal,
        }
    traces = []
    for j,f in enumerate(fits):
        active = visible & (t >= j*period) & (t < (j+1)*period)
        def rms(x):
            return np.sqrt(np.mean(x*x,axis=0))
        f.update(postpass_nis=finite_mean(nis[active]),
                 attitude_nees_per_dof=finite_mean(nees[active])/3.,
                 truth_pointing_rms_arcsec=float(rms(pa[active])),
                 feedback_rate_rmse_arcsec_s=float(np.sqrt(finite_mean(
                     np.sum(rate_error[active]**2,axis=1)))),
                 actual_torque_rms_nm=rms(actual[active]).tolist(),
                 model_torque_rms_nm=rms(predicted[active]).tolist(),
                 model_torque_rmse_nm=rms(predicted[active]-actual[active]).tolist(),
                 command_torque_rmse_nm=rms(command[active]-actual[active]).tolist(),
                 model_vs_net_torque_rmse_nm=rms(predicted[active]-net[active]).tolist(),
                 command_vs_net_torque_rmse_nm=rms(command[active]-net[active]).tolist())
        if diagnose_increment:
            use = active[1:] & active[:-1]
            f['truth_initialized_increment_rms_arcsec'] = {
                name: float((180.*3600./np.pi)*np.sqrt(
                    np.mean(np.sum((delta[use]-rotation_step[use])**2,axis=1))))
                for name,delta in increments.items()
            }
        if trace:
            indices = np.flatnonzero(active)
            level = np.linalg.norm(actual[indices],axis=1)
            center_index = np.argsort(level)[int(.90*len(indices))]
            center = t[indices[center_index]]
            show = active & (abs(t-center) <= 5.)
            traces.append(dict(time=t[show].tolist(), actual=actual[show].tolist(),
                               predicted=predicted[show].tolist(), command=command[show].tolist(),
                               net=net[show].tolist()))
    return dict(seed=seed, nominal_inertia=nominal.tolist(), truth_inertia=truth_i.tolist(),
                passes=fits, pass_tb=volume.tolist(), pointing=pointing, torque_traces=traces)


def job(args):
    return run(*args)


def train_policy(score, feature):
    """Select a one-split NIS rule with at least four training seeds per side."""
    fixed = int(np.argmin(score.mean(axis=0)))
    best = dict(threshold=None, low=fixed, high=fixed)
    best_cost = float(score[:,fixed].mean())
    sort = np.argsort(feature)
    for k in range(4,len(feature)-3):
        left,right = sort[:k],sort[k:]
        if feature[left[-1]] == feature[right[0]]:
            continue
        low = int(np.argmin(score[left].mean(axis=0)))
        high = int(np.argmin(score[right].mean(axis=0)))
        cost = float((score[left,low].sum()+score[right,high].sum())/len(feature))
        if cost < best_cost:
            best_cost = cost
            best = dict(threshold=float((feature[left[-1]]+feature[right[0]])/2), low=low, high=high)
    return dict(fixed=fixed, **best)


def summarize(rows):
    fields = ('postpass_nis','attitude_nees_per_dof','truth_pointing_rms_arcsec',
              'model_torque_rmse_nm','command_torque_rmse_nm',
              'model_vs_net_torque_rmse_nm','command_vs_net_torque_rmse_nm')
    data = {field:np.mean([[f[field] for f in r['passes']] for r in rows],axis=0).tolist()
            for field in fields}
    data['coverage_50m_pct'] = np.mean([r['pointing']['ground_50m_coverage_pct'] for r in rows],axis=0).tolist()
    data['pass_tb'] = np.mean([r['pass_tb'] for r in rows],axis=0).tolist()
    errors = [[np.asarray(f['applied_inertia'])/r['truth_inertia']-1. for f in r['passes']]
              for r in rows]
    data['inertia_relative_rmse_pct'] = (100.*np.sqrt(np.mean(np.square(errors),axis=(0,2)))).tolist()
    return data


def plot_truth(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    ax = axes[0, 0]
    colors = ('#005A9C', '#624498', '#BD7300')
    for r in rows:
        for color, nominal, truth, fit, applied in zip(
                colors, r['nominal_inertia'], r['truth_inertia'],
                r['passes'][1]['fitted_inertia'], r['passes'][1]['applied_inertia']):
            x = 100.*(truth/nominal-1.)
            ax.scatter(x, 100.*(fit/nominal-1.), color=color, marker='o', s=28)
            ax.scatter(x, 100.*(applied/nominal-1.), color=color, marker='x', s=30)
    lo = min(*ax.get_xlim(), *ax.get_ylim())
    hi = max(*ax.get_xlim(), *ax.get_ylim())
    ax.plot([lo,hi],[lo,hi],':',color='.45')
    ax.set(title='Pass 2 inertia across held-out seeds', xlabel='Plant vs nominal [%]',
           ylabel='Estimated vs nominal [%]', xlim=(lo,hi), ylim=(lo,hi))
    ax.legend(handles=[
        *(Line2D([], [], color=c, marker='o', linestyle='none', label=a)
          for c,a in zip(colors,'XYZ')),
        Line2D([], [], color='.3', marker='x', linestyle='none', label='Applied by NIS'),
    ], ncols=2, fontsize=8)
    trace = rows[0]['torque_traces'][1]
    time = np.array(trace['time'])
    time -= time[0]
    for i,ax in enumerate(axes.flat[1:]):
        for field,color,style in (('net','#222222','-'), ('predicted','#005A9C','--'),
                                  ('actual','#624498',':')):
            delta = np.asarray(trace[field])[:,i] - np.asarray(trace['command'])[:,i]
            ax.plot(time, 1.e6*delta, style, color=color,
                    label={'actual':'Plant actuator', 'predicted':'NIS-guided estimate',
                           'net':'Net plant torque'}[field])
        ax.set(title=f"Torque {'XYZ'[i]} · seed {rows[0]['seed']}, pass 2",
               ylabel='Torque minus command [µN m]', xlabel='Time in excerpt [s]')
        ax.grid(alpha=.21)
    axes[0,1].legend(fontsize=8)
    fig.savefig(PROJECT/'Report/Figures/fig_nis_calibration_inertia_torque_truth.png', dpi=180)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        train = list(pool.map(job, [(s,w) for s in range(TRAIN_SEED,TRAIN_SEED+TRAIN_N)
                                    for w in WEIGHTS]))
        train = [train[i:i+len(WEIGHTS)] for i in range(0,len(train),len(WEIGHTS))]
        policies, correlations = [], []
        for j in range(2):
            rows = [[r['passes'][j] for r in family] for family in train]
            ass = np.array([[f['attitude_nees_per_dof'] for f in family] for family in rows])
            pointing = np.array([[f['truth_pointing_rms_arcsec'] for f in family] for family in rows])
            feature = np.array([family[0]['prepass_nis'] for family in rows])
            post = np.array([[f['postpass_nis'] for f in family] for family in rows])
            # Equal weight on multiplicative NEES calibration error and
            # multiplicative pointing RMS relative to the same seed's baseline.
            score = abs(np.log(np.maximum(ass,1e-12)))+np.log(np.maximum(pointing,1e-12)/pointing[:, :1])
            policies.append(train_policy(score,feature))
            correlations.append(dict(
                post_nis_vs_nees_delta=float(spearmanr((post[:,1:]-post[:,:1]).ravel(),
                                                        (ass[:,1:]-ass[:,:1]).ravel()).statistic),
                post_nis_vs_objective_delta=float(spearmanr((post[:,1:]-post[:,:1]).ravel(),
                                                           (score[:,1:]-score[:,:1]).ravel()).statistic),
                candidate_mean_score=score.mean(axis=0).tolist()))
        fixed = [dict(p, threshold=None, low=p['fixed'], high=p['fixed']) for p in policies]
        validation = list(pool.map(job, [(s,p,s==TEST_SEED) for s in range(TEST_SEED,TEST_SEED+TEST_N)
                                          for p in (WEIGHTS[0], fixed, policies)]))
    arms = dict(zip(('off','fixed','nis_guided'), (validation[i::3] for i in range(3))))
    print('NIS rules', policies, flush=True)
    summary = {k:summarize(v) for k,v in arms.items()}
    path = OUTPUT/'results.json'
    path.write_text(json.dumps(dict(train_seed=TRAIN_SEED, train_n=TRAIN_N, test_seed=TEST_SEED,
                                    test_n=TEST_N, weights=WEIGHTS, policies=policies,
                                    training_correlations=correlations, summary=summary,
                                    training=train, validation=arms), allow_nan=False,indent=2)+'\n')
    plot_truth(arms['nis_guided'])
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
