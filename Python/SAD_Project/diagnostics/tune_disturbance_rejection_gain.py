"""Audit the full-gain result and tune feedback disturbance cancellation."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from SAD_Project.diagnostics.validate_disturbance_rejection_mc import PROJECT, OUT, evaluate, interval

GAINS = (0., .125, .25, .5, .75, 1.)
TRAIN_SEED, VALID_SEED = 999100, 999500
TRAIN_N, VALID_N = 32, 64
FIELDS = ('coverage_50m_pct', 'ground_r95_m', 'pointing_median_arcsec', 'pointing_rms_arcsec',
          'pass_tb', 'truth_disturbance_rms_uNm', 'estimated_disturbance_rms_uNm',
          'disturbance_error_rms_uNm', 'estimate_dot_truth_uNm2', 'estimate_energy_uNm2')
TARGET = OUT.with_name('disturbance_rejection_gain')


def run(job):
    seed, offset, gain = job
    _, data, status = evaluate(offset, gain is not None, seed=seed,
                               rejection_gain=0. if gain is None else gain,
                               torque_diagnostics=True)
    if status != [0,1] or not np.isfinite(data).all():
        raise ValueError(f'Invalid tracking result for {seed}+{offset}, gain {gain}')
    return data


def run_batch(pool, seed, n, gains):
    jobs = [(seed,i,gain) for i in range(n) for gain in gains]
    result = np.stack(list(pool.map(run,jobs))).reshape(n,len(gains),len(FIELDS),2)
    return result


def audit_original():
    with (OUT/'runs.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    data = {}
    for p in (1,2):
        coverage, volume = (np.array([float(r[f'{key}_pass{p}']) for r in rows]).reshape(-1,2)
                            for key in ('coverage_50m_pct','pass_tb'))
        delta=coverage[:,1]-coverage[:,0]
        data[f'pass{p}'] = dict(
            improved=int(np.sum(delta>0)),
            by_original_coverage_quartile=[
                dict(mean_original=float(coverage[q,0].mean()), coverage_change=interval(delta[q]),
                     volume_delta_gb=interval((volume[q,1]-volume[q,0])*1000))
                for q in np.array_split(np.argsort(coverage[:,0]),4)])
    return data


def compare(test, gains):
    output=[]
    base = test[:,0]
    for j,g in enumerate(gains):
        data = test[:,j]
        delta = (data[:,FIELDS.index('pass_tb')]-base[:,FIELDS.index('pass_tb')]).sum(axis=1)*1000
        dot = data[:,FIELDS.index('estimate_dot_truth_uNm2')].mean(axis=0)
        energy = data[:,FIELDS.index('estimate_energy_uNm2')].mean(axis=0)
        output.append(dict(
            gain=g, means=dict(zip(FIELDS,data.mean(axis=0).tolist())),
            coverage_delta=[interval(d) for d in (data[:,0]-base[:,0]).T],
            throughput_delta_gb=interval(delta),
            throughput_wins=int((delta>0).sum()),
            truth_least_squares_rejection_gain=np.divide(
                dot,energy,out=np.zeros_like(dot),where=energy>0.).tolist()))
    return output


def plot(training, test):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,ax=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for j,(color,style) in enumerate((('#005A9C','-'),('#624498','--'))):
        ax[0].plot(GAINS,[t['coverage_pct'][j] for t in training],style,
                   color=color,marker='o',label=f'Pass {j+1}')
        x=np.arange(len(test))
        ax[1].plot(x,[t['means']['coverage_50m_pct'][j] for t in test],style,
                   color=color,marker='o',label=f'Pass {j+1}')
    ax[0].set(title=f'Gain sweep · {TRAIN_N} training seeds',xlabel='Rejection gain',
              ylabel='Mean visible time within 50 m [%]')
    labels=['Observer off' if t['gain'] is None else f"Gain {t['gain']:g}" for t in test]
    ax[1].set(title=f'Validation · {VALID_N} separate seeds',xticks=np.arange(len(test)),
              xticklabels=labels)
    for a in ax:
        a.grid(alpha=.22)
        a.legend()
    fig.savefig(PROJECT/'Report/Figures/fig_disturbance_rejection_gain.png',dpi=180)


def main():
    TARGET.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        training=run_batch(pool,TRAIN_SEED,TRAIN_N,GAINS)
        means=training[:,:,0,:].mean(axis=0)
        selected=GAINS[int(np.argmax(means.mean(axis=1)))]
        gains=tuple(dict.fromkeys((None,0.,selected,1.)))
        print('Training mean coverage',means.tolist(),'selected',selected,flush=True)
        validation=run_batch(pool,VALID_SEED,VALID_N,gains)
    sweep=[dict(gain=g,coverage_pct=means[i].tolist(),
                pass_tb=training[:,i,FIELDS.index('pass_tb'),:].mean(axis=0).tolist())
           for i,g in enumerate(GAINS)]
    results=compare(validation,gains)
    summary=dict(training_seed=TRAIN_SEED,training_n=TRAIN_N,validation_seed=VALID_SEED,
                 validation_n=VALID_N,selected=selected,training=sweep,
                 original_audit=audit_original(),validation=results)
    (TARGET/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    with (TARGET/'runs.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['phase','seed_base','offset','gain',
                         *(f'{k}_pass{p}' for k in FIELDS for p in (1,2))])
        for phase,seed,values,weights in [('train',TRAIN_SEED,training,GAINS),
                                         ('validation',VALID_SEED,validation,gains)]:
            for i,rows in enumerate(values):
                for gain,row in zip(weights,rows):
                    writer.writerow([phase,seed,i,gain,*row.ravel()])
    plot(sweep,results)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
