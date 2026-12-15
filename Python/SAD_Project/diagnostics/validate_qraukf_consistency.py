"""Compare the corrected QRAUKF against the saved 50 m commanded-torque baseline."""
import csv,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from SAD_Project.diagnostics.compare_original_feedback import PROJECT, SEED, paired, plot, run_chunk

def main():
    root=PROJECT/'Python/SAD_Project/results_diagnostics'
    previous=root/'ground_command_midpoint_50m'/'runs.csv'
    out=root/'ground_qraukf_fixes_50m'
    out.mkdir(parents=True,exist_ok=True)
    with previous.open() as stream:
        rows=[r for r in csv.DictReader(stream) if r['case']=='Commanded rate and attitude midpoint']
    assert [int(r['seed']) for r in rows]==list(range(SEED,SEED+50))
    baseline={k:np.array([float(r[k]) for r in rows]) for k in ('failed','reached_track')}
    baseline.update({f'ground_pass_{field}':np.array([[float(r[f'pass{i}_{field}']) for i in [1,2]] for r in rows])
                     for field in ('r95_m','coverage')})
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(run_chunk,'Low-elevation intercept',i,False,50.,True,True) for i in [0,25]]
        chunks=[f.result()[2] for f in futures]
    fixed={key:np.concatenate([r[key] for r in chunks]) for key in chunks[0]}
    arms={'Previous filter':baseline,'Filter with three fixes':fixed}
    d=dict(seed=SEED,runs=50,requirement_m=50,errors='original',disturbances='original',arms={},
           paired_coverage=paired(fixed,baseline))
    for k,r in arms.items():
        d['arms'][k]=dict(reached=int(r['reached_track'].sum()),failed=int(r['failed'].sum()),
                         mean_coverage_pct=(100*r['ground_pass_coverage'].mean(axis=0)).tolist(),
                         median_r95_m=np.nanmedian(r['ground_pass_r95_m'],axis=0).tolist(),
                         meets_both=int(np.all(r['ground_pass_coverage']>=.9,axis=1).sum()))
    (out/'summary.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    with (out/'runs.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['case','seed','failed','reached_track','pass1_coverage','pass2_coverage','pass1_r95_m','pass2_r95_m'])
        for k,r in arms.items():
            for i in range(50):
                writer.writerow([k,SEED+i,r['failed'][i],r['reached_track'][i],
                                 *r['ground_pass_coverage'][i],*r['ground_pass_r95_m'][i]])
    plot(arms,PROJECT/'Report/Figures/fig_ground_qraukf_fixes_50m.png',runs=50,requirement_m=50,
         title='QRAUKF consistency fixes · original errors and disturbances · 50 matched seeds')
    print(json.dumps(d,indent=2))

if __name__=='__main__':
    main()
