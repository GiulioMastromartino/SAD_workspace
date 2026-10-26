"""Generate a HIL trace for the STM32 SAD kernel (Approach 3).

Produces:
    hil/trace.bin    -- N steps of inputs (64 bytes/step, little-endian)
    hil/expected.bin -- N steps of reference q_hat (32 bytes/step)

The trace is a simple, deterministic scenario: a slow rotation about Z at
0.01 rad/step with an exact (noise-free) star-tracker measurement, so both
estimators should track the truth to ~1e-12 (Tier-B style golden trace).

The reference estimates are computed with the host's sad_py (the same
algorithms, in C++), so a bit-exact MCU run reproduces them.

Usage:
    cd Python/SAD_Project/Embedded/stm32
    PYTHONPATH=../../.. python3 host_hil.py [--steps N] [--outdir hil]
"""
import argparse, os, struct, sys
import numpy as np

SAD_PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PYTHON_ROOT = os.path.dirname(SAD_PROJECT)
sys.path.insert(0, os.path.join(SAD_PROJECT, 'python'))
sys.path.insert(0, PYTHON_ROOT)
import sad_py

def quat_from_rotvec(r):
    a = np.linalg.norm(r)
    if a < 1e-14:
        return np.array([0.0, 0.0, 0.0, 1.0])
    s = np.sin(0.5*a)/a
    return np.array([r[0]*s, r[1]*s, r[2]*s, np.cos(0.5*a)])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--outdir', default='hil')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # Params
    up = sad_py.AttUkfParams()
    for k,v in sad_py.default_ukf_params().items():
        if hasattr(up,k): setattr(up,k,v)
    up.enabled = True
    # AttUkf rate_source defaults to Imu (0); not exposed via pybind.

    qp = sad_py.QraUkfParams()
    for k,v in sad_py.default_qraukf_params().items():
        if k == 'rate_source':
            continue
        if hasattr(qp,k): setattr(qp,k,v)
    qp.enabled = True
    qp.rate_source = sad_py.QraRateSource.Imu

    st_att = sad_py.AttUkfState()
    st_qra = sad_py.QraUkfState()
    sad_py.att_ukf_init(st_att, up)
    sad_py.qraukf_init(st_qra, qp)

    dt = 0.1
    omega = np.array([0.0, 0.0, 0.1])  # rad/s about Z
    trace = bytearray()
    expected = bytearray()
    q = np.array([0.0, 0.0, 0.0, 1.0])
    for k in range(args.steps):
        # truth: rotate about Z
        ang = 0.01*(k+1)
        q_true = np.array([0.0, 0.0, np.sin(ang/2), np.cos(ang/2)])
        w_true = omega.copy()
        tau = np.array([0.0, 0.0, 0.0])
        q_meas = q_true.copy()   # exact measurement
        valid = 1
        # frame: q_true(4) w_true(3) tau(3) q_meas(4) valid(uint32) dt(float)
        trace += struct.pack('<16fI', *q_true, *w_true, *tau, *q_meas, valid, dt) if False else b''
        # struct format: 16 floats + 1 uint32 = 16*4 + 4 = 68? wait 4+3+3+4=14 floats +1 float dt =15 floats +1 uint32 = 64 bytes
        # Let me recompute: q_true 4 + w_true 3 + tau 3 + q_meas 4 + dt 1 = 15 floats = 60 bytes + valid uint32 = 4 => 64
        frame = struct.pack('<16f', *q_true, *w_true, *tau, *q_meas, float(valid), dt)
        trace += frame

        # host reference step
        ui = sad_py.AttUkfInput()
        ui.omega_meas = list(w_true); ui.q_meas = list(q_true); ui.q_valid = bool(valid); ui.dt = dt
        uo = sad_py.AttUkfOutput()
        sad_py.att_ukf_step(ui, st_att, uo, dt)

        qi = sad_py.QraUkfInput()
        qi.omega_meas = list(w_true); qi.q_meas = list(q_true); qi.q_valid = bool(valid); qi.torque_cmd = list(tau); qi.dt = dt
        qo = sad_py.QraUkfOutput()
        sad_py.qraukf_step(qi, st_qra, qo, dt)

        expected += struct.pack('<8f', *uo.q_hat, *qo.q_hat)

    with open(os.path.join(args.outdir, 'trace.bin'), 'wb') as f:
        f.write(trace)
    with open(os.path.join(args.outdir, 'expected.bin'), 'wb') as f:
        f.write(expected)
    print("wrote %d steps -> %s/trace.bin (%d bytes), expected.bin (%d bytes)" %
          (args.steps, args.outdir, len(trace), len(expected)))

if __name__ == '__main__':
    main()
