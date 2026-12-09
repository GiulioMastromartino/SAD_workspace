"""Cheap finite-difference / Adam optimisers for post-CMA refinement.

The CMA-ES campaigns in this project are expensive because each candidate is a
full mission batch.  Once a CMA optimum exists, a low-dimensional correction
(e.g. the scalar commanded-torque feedforward scale of hybrid-FF v2) can be
refined with a handful of finite-difference evaluations instead of a new CMA
campaign.
"""
from __future__ import annotations

import numpy as np


def finite_difference_gradient(f, x, h=0.05, bounds=None):
    """Central-difference gradient of a scalar ``f(x)``.

    ``h`` may be a scalar or an array.  ``bounds`` is an optional
    ``(lower, upper)`` pair used only for one-sided differences at the edges.
    """
    x = np.asarray(x, float).copy()
    h = np.broadcast_to(np.asarray(h, float), x.shape).copy()
    g = np.zeros_like(x)
    for i in range(x.size):
        hi = float(h[i])
        lo = x.copy()
        up = x.copy()
        lo[i] -= hi
        up[i] += hi
        if bounds is not None:
            lb, ub = bounds
            if lo[i] < lb[i]:
                lo[i] = x[i]
                hi_eff = up[i] - x[i]
            else:
                hi_eff = hi
            if up[i] > ub[i]:
                up[i] = x[i]
                hi_eff = x[i] - lo[i]
        else:
            hi_eff = 2.0 * hi
        g[i] = (float(f(up)) - float(f(lo))) / max(hi_eff, 1e-12)
    return g


def adam_fd(f, x0, steps=10, lr=0.1, h=0.05, bounds=None,
            beta1=0.9, beta2=0.999, eps=1e-8, verbose=True):
    """Adam on a scalar objective using central finite differences.

    Returns ``(x_best, f_best, history)``.  The best evaluated point is kept,
    so a noisy step cannot make the returned point worse than the start.
    """
    x = np.asarray(x0, float).copy()
    lb = np.asarray(bounds[0], float) if bounds is not None else None
    ub = np.asarray(bounds[1], float) if bounds is not None else None
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    f0 = float(f(x))
    best_x, best_f = x.copy(), f0
    hist = [{'step': 0, 'x': x.tolist(), 'f': f0}]
    for k in range(1, int(steps) + 1):
        g = finite_difference_gradient(f, x, h=h, bounds=bounds)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        mh = m / (1.0 - beta1 ** k)
        vh = v / (1.0 - beta2 ** k)
        x = x - lr * mh / (np.sqrt(vh) + eps)
        if lb is not None:
            x = np.clip(x, lb, ub)
        fx = float(f(x))
        if fx < best_f:
            best_x, best_f = x.copy(), fx
        hist.append({'step': k, 'x': x.tolist(), 'f': fx,
                     'grad': g.tolist(), 'best_f': best_f})
        if verbose:
            print(f"  grad step {k:2d}: f={fx:.6g}  best={best_f:.6g}  "
                  f"x={np.array2string(x, precision=5)}", flush=True)
    return best_x, best_f, hist