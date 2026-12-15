"""Generate the optical throughput companion to the pointing disks."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from SAD_Project.diagnostics import angle_ground_map as source
from SAD_Project.diagnostics.compare_optical_throughput_bands import RATE_GBPS
from SAD_Project.diagnostics.score_optical_link import PROFILES, link_terms

LINK = PROFILES['Reference']


def throughput(angle, frame):
    sine = np.sin(np.deg2rad(frame['elev']))
    margin, pointing = link_terms(frame['range_m'], sine, angle, LINK)
    return RATE_GBPS * ndtr((margin - pointing) / LINK.fade_sigma_db)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pass', dest='pass_number', type=int, choices=(1, 2), default=2)
    pass_number = parser.parse_args().pass_number
    meta = json.loads((Path(source.RESULTS) / 'angle_ground_map.json').read_text())
    source.PM.NST = 2
    frames = source.collect(source.design_theta(), meta['seed'], meta['frames'])[pass_number]
    np.testing.assert_allclose([f['t'] for f in frames],
                               [f['t'] for f in meta['passes'][str(pass_number)]], atol=.1, rtol=0)
    plt = source.plt
    limit = source.WINDOW_AS
    grid = np.linspace(-limit, limit, source.GRID)
    east, north = np.meshgrid(grid, grid)
    angle = np.arctan(np.hypot(east, north) / source.PM.AS)
    fig, axes = plt.subplots(2, 5, figsize=(13.2, 5.5), layout='constrained',
                             sharex=True, sharey=True)
    for ax, frame in zip(axes.flat, frames, strict=True):
        field = np.where(np.isfinite(frame['field']), throughput(angle, frame), np.nan)
        im = ax.imshow(field, origin='lower', extent=[-limit, limit, -limit, limit],
                       cmap='cividis', vmin=0, vmax=RATE_GBPS)
        for radius in (25, 50, 75, 100):
            ax.add_patch(plt.Circle((0, 0), radius, fill=False, lw=.55, ls='--',
                                    color='white', alpha=.65))
        ax.set(title=f"t = {frame['t']:.0f} s", xlim=(-limit, limit),
               ylim=(-limit, limit), aspect='equal')
        ax.tick_params(labelsize=8)
        text = f"Elev. {frame['elev']:.1f}°\nOn axis {throughput(0., frame):.1f} Gbps"
        if frame['ang'] <= limit:
            actual = throughput(np.arctan(frame['ang'] / source.PM.AS), frame)
            ax.plot(frame['u1'], frame['u2'], '+k', ms=8, mew=1.1,
                    markeredgecolor='white')
            text += f'\nActual offset {actual:.1f} Gbps'
        ax.text(.025, .975, text, transform=ax.transAxes, ha='left', va='top',
                fontsize=7, bbox=dict(fc='white', ec='none', alpha=.9, pad=2))
    for ax in axes[-1, :]:
        ax.set_xlabel('u₁ along-track [arcsec]')
    for ax in axes[:, 0]:
        ax.set_ylabel('u₂ cross-track [arcsec]')
    fig.colorbar(im, ax=axes, label='Modeled throughput [Gbps]', shrink=.88)
    fig.suptitle(f'Optical throughput across pointing offsets · Pass {pass_number}')
    fig.savefig(Path(source.FIGS) / f'fig_angle_ground_pass{pass_number}_throughput.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
