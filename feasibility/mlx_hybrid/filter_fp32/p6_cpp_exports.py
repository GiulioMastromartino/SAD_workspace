#!/usr/bin/env python3
"""Step 6: compare the existing C++ filter exports with the V5 port at
steps 13150-13160, 2 lanes, in step order.

C++ exports (record_filter_diag): innov, R, S (3x3), S_full (6x6), nz, heads,
st_bias prior, qpred.  Port: zbar, S, r_diag, bst pre-update, q_pre, nis.
Also recomputes the NIS from the exported innov/S and compares it with the
reported hist_nis (the 13.41 vs 9.18 question).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))

import mlx.core  # noqa: F401,E402
from target_config import target_bp  # noqa: E402
from mission_lanes import make_mission_lanes  # noqa: E402
from qraukf_port import params_from_bp  # noqa: E402
from v5_deviation_ukf import DevUKF  # noqa: E402
import sad_py  # noqa: E402

WIN = list(range(13150, 13161))


def cpp_run(seed):
    bp = target_bp(history=True)
    bp.est_qraukf = True
    bp.est_bank_n = 1
    bp.est_decimate = True
    bp.qraukf_adapt = False
    bp.record_history = True
    bp.record_filter_diag = True
    return sad_py.run_mission_batch(1, int(seed), bp)


def main():
    L = make_mission_lanes(2, True)
    p = params_from_bp(target_bp())
    out = {"window": WIN, "lanes": {}}
    for lane, seed in enumerate((L["seeds"][0], L["seeds"][1])):
        r = cpp_run(seed)
        T = len(r["hist_t"])
        widths = {"t": 1, "innov": 3, "innov2": 3, "r": 3, "S": 9,
                  "S_full": 36, "nz": 1, "heads": 1, "st_bias": 6, "qpred": 4}
        filt = {k: np.asarray(r["hist_filt_" + k]).reshape(-1, w)
                for k, w in widths.items()}
        print("lane", lane, "hist len", len(filt["t"]), "mission T", L["t"].shape[1],
              "hist_t0..2", filt["t"][:3].ravel(), "lane t0..2", L["t"][lane, :3])
        f = DevUKF(p)
        recs = {}
        for k in range(max(WIN) + 1):
            bst_pre = f.bst.copy()
            f.step(bool(L["st_valid"][lane, k]), L["q_meas"][lane, k],
                   L["omega"][lane, k], L["sigma"][lane, k],
                   float(L["dt_arr"][lane, k]))
            if k in WIN:
                last = dict(f.last)
                recs[k] = {"q_pre": last.get("q_pre"), "zbar": last.get("zbar"),
                           "S": last.get("S"), "r": np.asarray(f.r_diag),
                           "bst": np.asarray(bst_pre), "nis": last.get("nis")}
        rows = []
        for k in WIN:
            rr = recs[k]
            if rr["zbar"] is None:
                continue
            ic = filt["innov"][k].reshape(3)
            if not np.all(np.isfinite(ic)):
                continue
            Sc = filt["S"][k].reshape(3, 3)
            Rc = filt["r"][k].reshape(3)
            qc = filt["qpred"][k].reshape(4)
            nis_c = float(ic @ np.linalg.solve(Sc, ic))
            hn = np.asarray(r.get("hist_nis", []))
            nis_reported = float(hn.reshape(-1)[k]) if hn.size > k else None
            row = {
                "k": k, "t": float(filt["t"][k].reshape(1)[0]),
                "dzbar": float(np.linalg.norm(ic - rr["zbar"])),
                "dzbar_rel": float(np.linalg.norm(ic - rr["zbar"]) /
                                   max(np.linalg.norm(rr["zbar"]), 1e-300)),
                "dS": float(np.linalg.norm(Sc - rr["S"])),
                "dS_rel": float(np.linalg.norm(Sc - rr["S"]) /
                                max(np.linalg.norm(rr["S"]), 1e-300)),
                "dR": float(np.linalg.norm(Rc - rr["r"])),
                "dqpred_deg": float(2.0 * np.degrees(np.arctan2(
                    np.linalg.norm(qc[:3] - rr["q_pre"][:3]),
                    abs(float(qc @ rr["q_pre"]))))),
                "dbst": float(np.linalg.norm(filt["st_bias"][k].reshape(6)[:3] - rr["bst"])),
                "nis_cpp_export": nis_c, "nis_cpp_reported": nis_reported,
                "nis_port": rr["nis"],
                "nz": int(filt["nz"][k].reshape(1)[0]),
                "heads": int(filt["heads"][k].reshape(1)[0]),
                "S_full33_equals_S": float(np.linalg.norm(
                    filt["S_full"][k].reshape(6, 6)[:3, :3] - Sc)),
            }
            rows.append(row)
        out["lanes"][str(lane)] = {"seed": int(seed), "rows": rows}
        print("lane", lane, "seed", seed)
        for row in rows:
            print("  k %d t %.2f |dzbar| %.2e rel %.2e |dS| %.2e rel %.2e "
                  "dqpred %.2e dR %.2e dbst %.2e NIS cpp %.4f rep %s port %.4f "
                  "nz %d heads %d"
                  % (row["k"], row["t"], row["dzbar"], row["dzbar_rel"],
                     row["dS"], row["dS_rel"], row["dqpred_deg"], row["dR"],
                     row["dbst"], row["nis_cpp_export"],
                     "%.4f" % row["nis_cpp_reported"] if row["nis_cpp_reported"] is not None else "n/a",
                     row["nis_port"], row["nz"], row["heads"]), flush=True)
    json.dump(out, open(os.path.join(HERE, "p6_cpp_exports.json"), "w"), indent=1)
    print("DONE p6_cpp_exports.json", flush=True)


if __name__ == "__main__":
    main()