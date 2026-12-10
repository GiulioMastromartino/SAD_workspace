"""Linear-scale PDF of truth-control ground error from saved samples."""
import os, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__))
ROOT=os.path.join(HERE,'..')
D=os.path.join(ROOT,'results_diagnostics','target_frame','distributions')
OUT=os.path.join(D,'pdf_truth_pid_linear.png')
REPORT=os.path.join(ROOT,'..','..','Report','Figures')
d=np.load(os.path.join(D,'samples.npz'))

CASES=[('PID angle (truth)',0),('PID distance (truth)',1)]
fig,axs=plt.subplots(2,2,figsize=(11,8.2),constrained_layout=True)
bins=np.linspace(0,1000,81)
for pr in (0,1):
    for j,(name,_) in enumerate(CASES):
        ax=axs[pr,j]
        x=d[f'{name}_p{pr+1}_total']
        n=len(x); inb=x<=1000
        ax.hist(x[inb],bins=bins,density=True,histtype='step',lw=1.7,color='#2f7fc1')
        ax.axvline(np.percentile(x,50),color='#555',ls=':',lw=1)
        ax.axvline(np.percentile(x,95.5),color='#b23b3b',ls='--',lw=1)
        ax.set_xlim(0,1000); ax.set_ylim(bottom=0); ax.grid(alpha=.25)
        ax.set_title(f'{name} — pass {pr+1}')
        ax.set_xlabel('ground error [m]'); ax.set_ylabel('density [1/m]')
        ax.text(.98,.94,f'n={n}\np50 {np.percentile(x,50):.0f} m\np95 {np.percentile(x,95.5):.0f} m\nclipped >1 km: {100*(1-inb.mean()):.2f}%',
                transform=ax.transAxes,ha='right',va='top',fontsize=8,
                bbox=dict(fc='white',ec='none',alpha=.85))
fig.suptitle('Truth-controlled ground error PDF — linear scale, 6 runs, no estimator',y=1.03)
fig.savefig(OUT,dpi=160,bbox_inches='tight')
os.makedirs(REPORT,exist_ok=True)
shutil.copyfile(OUT,os.path.join(REPORT,'fig_ground_error_pdf_truth_pid_linear.png'))
print('written',OUT)
