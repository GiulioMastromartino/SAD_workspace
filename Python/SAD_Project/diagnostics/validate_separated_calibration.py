"""Compare colocated and separate inertia and tracker-mount calibration arcs."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.joint_ground_calibration import BLOCKS
from SAD_Project.diagnostics.validate_disturbance_rejection_mc import interval
from SAD_Project.diagnostics.validate_inertia_torque_pointing import (
    COAST_END_S, EXPERIMENT_OFFSETS, SEPARATED_OFFSETS, run_case,
)

SEED, RUNS = 998000, 12
ARMS = {
    'Mount only, original schedule': ((), False),
    'Overlapping, both corrections': (EXPERIMENT_OFFSETS, True),
    'Separated, mount correction only': (SEPARATED_OFFSETS, False),
    'Separated, both corrections': (SEPARATED_OFFSETS, True),
}


def run(args):
    offset, arm = args
    coast_offsets, corrections = ARMS[arm]
    return run_case(offset, corrections, coast_offsets=coast_offsets, seed=SEED, audit=True)


def plot(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes = plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    x = np.arange(2)
    for i, (name,result) in enumerate(summary.items()):
        color = ('#333333','#BD7300','#624498','#005A9C')[i]
        for ax, key in zip(axes,('mean_coverage_pct','accepted_mount_fits')):
            ax.bar(x+(i-1.5)*.19,result[key],.19,color=color,
                   hatch=('', '//', '..', 'xx')[i],label=name)
    for ax in axes:
        ax.set(xticks=x,xticklabels=['Pass 1','Pass 2'])
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Visible time within 50 m [%]')
    axes[1].set(ylim=(0,RUNS+1),ylabel='Accepted mount fits [seeds]')
    axes[0].legend(fontsize=7)
    fig.savefig(PROJECT/'Report/Figures/fig_separated_calibration_12_mc.png',dpi=180)
    plt.close(fig)


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        values=list(pool.map(run,[(i,a) for i in range(RUNS) for a in ARMS]))
    rows={a:values[j::len(ARMS)] for j,a in enumerate(ARMS)}
    overlap=np.array([r['ground_50m_coverage_pct'] for r in rows['Overlapping, both corrections']])
    summary={}
    for name,records in rows.items():
        coverage=np.array([r['ground_50m_coverage_pct'] for r in records])
        arr=lambda field:np.array([[f[field] for f in r['mount_fits']] for r in records])
        status=sum(r['status']==[0,1] for r in records)
        result=dict(accepted_mount_fits=arr('accepted').sum(axis=0).tolist(),
                    median_residual_mount_arcsec=np.median(arr('residual_arcsec'),axis=0).tolist(),
                    mean_coverage_pct=coverage.mean(axis=0).tolist(),
                    coverage_delta_vs_overlap=[interval(x) for x in (coverage-overlap).T],
                    mean_pass_tb=np.mean([r['pass_tb'] for r in records],axis=0).tolist(),
                    tracked=status)
        if ARMS[name][1]:
            e=np.array([[np.asarray(f['inertia_kg_m2'])/r['truth_inertia_kg_m2']-1.
                         for f in r['fits']] for r in records])
            result['inertia_relative_rmse_pct']=(100*np.sqrt(np.mean(e**2,axis=(0,2)))).tolist()
        summary[name]=result
    path=PROJECT/'Python/SAD_Project/results_diagnostics/separated_calibration_12_mc.json'
    path.write_text(json.dumps(dict(seed=SEED,runs=RUNS,summary=summary,per_seed=rows,
                                    mount_windows=BLOCKS,inertia_windows=[
                                        [[lo+off,lo+off+COAST_END_S] for off in SEPARATED_OFFSETS]
                                        for lo,_ in BLOCKS]),indent=2,allow_nan=False)+'\n')
    plot(summary)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
