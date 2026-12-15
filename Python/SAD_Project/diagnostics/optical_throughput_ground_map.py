"""Plot the two-pass ground pointing samples colored by modeled downlink rate."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import (
    CASES, PROJECT, RATE_GBPS, SEED, optical_samples, run,
)
from SAD_Project.optimization import pointing_map as pm

RUNS = 6


def ground_samples(result, period):
    time, _, position, bore, earth, rate = optical_samples(result, period)
    lat0, lon0 = pm.C.EARTH_TARGET_LAT_DEG, pm.C.EARTH_TARGET_LON_DEG
    fixed_position = earth.apply(position, inverse=True)
    fixed_bore = earth.apply(bore, inverse=True)
    samples = []
    for r, d, gbps, pass2 in zip(fixed_position, fixed_bore, rate, time >= period):
        hit = pm.ellipsoid_hit(r, d)
        if hit is None:
            continue
        lat, lon = pm.geodetic(hit)
        east, north = pm.enu_km(lat0, lon0, lat, lon)
        radius = max(1., 1000. * np.hypot(east, north))
        azimuth = np.arctan2(north, east)
        samples.append((np.log10(radius)*np.cos(azimuth),
                        np.log10(radius)*np.sin(azimuth), gbps, pass2))
    return np.asarray(samples).reshape(-1, 4), None


def main():
    with ProcessPoolExecutor(max_workers=RUNS) as pool:
        results = list(pool.map(partial(run, measure=ground_samples), range(RUNS)))
    fig, axes = plt.subplots(2, 2, figsize=(10, 9.4), layout='constrained',
                             sharex=True, sharey=True)
    norm = matplotlib.colors.Normalize(0., RATE_GBPS)
    for i, ax in enumerate(axes.flat):
        data = np.concatenate([traces[i] for _, traces, _, _ in results])
        for pass2, marker in ((False, 'o'), (True, 'x')):
            points = data[data[:, 3] == pass2]
            points = points[np.argsort(points[:, 2])]
            ax.scatter(points[:, 0], points[:, 1], c=points[:, 2], norm=norm,
                       cmap='cividis', marker=marker, s=9 if pass2 else 6,
                       linewidths=.6 if pass2 else 0, rasterized=True)
        for radius, label in enumerate(('1 m', '10 m', '100 m', '1 km', '10 km', '100 km')):
            ax.add_patch(plt.Circle((0, 0), radius, fill=False, lw=.7, ls='--',
                                    color='.63', zorder=0))
            if radius:
                ax.text(radius/np.sqrt(2), -radius/np.sqrt(2), label,
                        fontsize=7, rotation=-45, color='.33', ha='center',
                        bbox=dict(fc='white', ec='none', alpha=.8, pad=1))
        ax.plot(0, 0, 'k+', markersize=12, markeredgewidth=1.6)
        ax.set(title=CASES[i][2], xlim=(-5.4, 5.4), ylim=(-5.4, 5.4), aspect='equal')
        ax.grid(alpha=.14)
    for ax in axes[-1, :]:
        ax.set_xlabel('Log radius, east positive')
    for ax in axes[:, 0]:
        ax.set_ylabel('Log radius, north positive')
    axes[0, 0].legend(handles=[
        Line2D([], [], color='.25', marker=marker, linestyle='none', label=f'Pass {i}')
        for i, marker in enumerate(('o', 'x'), 1)
    ], loc='upper left', fontsize=8)
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap='cividis'), ax=axes,
                 shrink=.85, label='Modeled throughput [Gbps]')
    fig.suptitle(f'Ground pointing colored by modeled optical throughput\n'
                 f'{RUNS} matched seeds ({SEED}–{SEED + RUNS - 1}) · nominal orbit')
    out = PROJECT / 'Report/Figures/fig_ground_pointing_optical_throughput.png'
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(out)


if __name__ == '__main__':
    main()
