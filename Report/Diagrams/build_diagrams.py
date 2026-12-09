#!/usr/bin/env python3
"""Build the QRAUKF interaction diagrams and export them with the draw.io CLI.

Sources: Report/Diagrams/*.drawio
Exports: Report/Figures/fig_qraukf_*.pdf
The drawio files are the editable authority; the PDFs are what LaTeX includes.
"""
from __future__ import annotations

import html
import os
import subprocess
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "Figures")
DRAWIO = "/Applications/draw.io.app/Contents/MacOS/draw.io"

# Palette
BLUE = "rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor=#dae8fc;strokeColor=#6c8ebf;fontSize=17;"
GREEN = "rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=17;"
ORANGE = "rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor=#ffe6cc;strokeColor=#d79b00;fontSize=17;"
PURPLE = "rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor=#e1d5e7;strokeColor=#9673a6;fontSize=17;"
RED = "rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor=#f8cecc;strokeColor=#b85450;fontSize=17;"
YELLOW = "rhombus;whiteSpace=wrap;html=1;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=17;"
YBOX = "rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=17;"
GREY = "rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#666666;fontSize=17;"
NOTE = "text;html=1;align=left;verticalAlign=top;whiteSpace=wrap;fontSize=15;fontColor=#334155;"
TITLE = "text;html=1;align=left;verticalAlign=middle;fontSize=26;fontStyle=1;fontColor=#0f172a;"
EDGE = "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;endFill=1;strokeWidth=1.4;fontSize=14;labelBackgroundColor=#ffffff;"
EDGE_DASH = EDGE + "dashed=1;"
EDGE_RED = EDGE + "strokeColor=#b85450;"
EDGE_GREEN = EDGE + "strokeColor=#82b366;"


def esc(s: str) -> str:
    """XML-escape the value; draw.io decodes it back to an HTML label.

    The value attribute must not contain raw '<' or '>', so the HTML tags are
    escaped here and reconstructed by the draw.io XML parser before the HTML
    label renderer sees them.
    """
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Diagram:
    def __init__(self, name: str, title: str, w: int, h: int):
        self.name = name
        self.w = w
        self.h = h
        self.cells = []
        self.n = 0
        self.add("title", title, 30, 20, 1200, 44, TITLE)

    def add(self, key: str, label: str, x: int, y: int, w: int, h: int,
            style: str = GREEN) -> str:
        self.n += 1
        cid = f"n{self.n}_{key}"
        self.cells.append(
            f'<mxCell id="{cid}" value="{esc(label)}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
        )
        return cid

    def edge(self, src: str, dst: str, label: str = "", style: str = EDGE,
             points=None) -> None:
        self.n += 1
        cid = f"e{self.n}"
        if points:
            pts = '<Array as="points">' + ''.join(
                f'<mxPoint x="{x}" y="{y}"/>' for x, y in points) + '</Array>'
            geo = f'<mxGeometry relative="1" as="geometry">{pts}</mxGeometry>'
        else:
            geo = '<mxGeometry relative="1" as="geometry"/>'
        self.cells.append(
            f'<mxCell id="{cid}" value="{esc(label)}" style="{style}" edge="1" parent="1" '
            f'source="{src}" target="{dst}">{geo}</mxCell>'
        )

    def write(self) -> str:
        path = os.path.join(HERE, f"{self.name}.drawio")
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<mxfile host="app.diagrams.net" agent="qraukf-diagrams" version="32.7.4">\n'
            f'<diagram id="{self.name}" name="Page-1">\n'
            f'<mxGraphModel dx="{self.w}" dy="{self.h}" grid="1" gridSize="10" guides="1" '
            'tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" '
            f'pageWidth="{self.w}" pageHeight="{self.h}" math="0" shadow="0">\n'
            '<root><mxCell id="0"/><mxCell id="1" parent="0"/>\n'
            + "\n".join(self.cells)
            + "\n</root></mxGraphModel></diagram></mxfile>\n"
        )
        with open(path, "w", encoding="utf-8") as f:
            f.write(xml)
        return path


def export(path: str) -> None:
    out = os.path.join(FIG, os.path.basename(path).replace(".drawio", ".pdf"))
    subprocess.run(
        [DRAWIO, "-x", "-f", "pdf", "--crop", "--theme", "light",
         "-o", out, path],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print(f"{path} -> {out}")


# ---------------------------------------------------------------------------
# 1. Overall cycle
# ---------------------------------------------------------------------------
d = Diagram("fig_qraukf_cycle", "QRAUKF step: update-then-predict cycle", 1500, 1350)

i1 = d.add("st1", "<b>Primary head</b><br>q_meas, q_valid", 40, 90, 250, 70, BLUE)
i2 = d.add("st2", "<b>Second head</b><br>q_meas2, q_valid2", 320, 90, 250, 70, BLUE)
i3 = d.add("imu", "<b>IMU</b><br>omega_meas", 600, 90, 210, 70, GREEN)
i4 = d.add("tau", "<b>Actuator / orbit</b><br>tau_cmd, r_orbit_i", 840, 90, 270, 70, ORANGE)

valid = d.add("valid", "<b>Effective validity & noise base</b><br>q_valid_eff, q_valid2_eff "
                        "<br>r_base, r_base2", 260, 215, 430, 82, YBOX)
initq = d.add("initq", "initialized?", 350, 345, 250, 95, YELLOW)
init = d.add("init", "<b>Initialize</b><br>q = q_meas<br>b_g = 0, b_st = 0<br>P = P0<br><i>then continue at Predict</i>", 60, 500, 250, 120, PURPLE)
upd = d.add("upd", "<b>Measurement update</b><br>joint NZ=6 if both heads<br>"
                    "and distinct, else NZ=3<br><i>(Fig. 2)</i>", 400, 490, 330, 110, GREEN)
gauge = d.add("gauge", "<b>Gauge projection (N=2)</b><br>q &larr; q &otimes; Exp(&minus;c)<br>"
                       "b_st,j &larr; b_st,j &minus; c", 400, 660, 330, 85, PURPLE)
rate = d.add("rate", "<b>Hybrid rate update</b><br>ImuAndActuator only<br>"
                     "z = omega_meas &minus; omega_nom", 400, 790, 330, 85, ORANGE)
post = d.add("post", "<b>Posterior</b><br>q_post, bias_post, st_bias_post<br>NEES snapshot", 400, 910, 330, 92, BLUE)
pred = d.add("pred", "<b>Predict</b><br>P = D W D<sup>T</sup> + Q", 400, 1030, 330, 90, GREEN)
frame = d.add("frame", "frame from<br>either head?", 790, 1030, 220, 105, YELLOW)
coast = d.add("coast", "<b>Coast</b><br>inflate P<sub>&theta;&theta;</sub>, P<sub>gg</sub><br>"
                       "cap at coast_cap", 1080, 1000, 260, 100, RED)
nom = d.add("nom", "<b>Nominal rate (non-IMU)</b><br>omega_nom integration<br>"
                   "substep 0.02 s, 10 rad/s bound", 1080, 1145, 260, 85, ORANGE)
out = d.add("out", "<b>Output</b><br>q_hat, bias_hat, st_bias_hat, omega_hat", 790, 1260, 330, 82, BLUE)

d.edge(i1, valid)
d.edge(i2, valid)
d.edge(valid, initq)
d.edge(initq, init, "No")
d.edge(initq, upd, "Yes")
d.edge(upd, gauge)
d.edge(gauge, rate)
d.edge(rate, post)
d.edge(post, pred)
d.edge(pred, frame, "", EDGE + "exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
d.edge(frame, out, "Yes")
d.edge(frame, coast, "No")
d.edge(coast, nom)
d.edge(nom, out)

note = d.add("note", "<b>Order matters:</b> the frame is fused at t, then the state is "
                     "propagated to t+&Delta;t. q_hat is the propagated state; q_post is the "
                     "posterior at the measurement epoch. IMU/torque feed the predict (predict diagram); "
                     "the star tracker feeds the update.", 790, 780, 550, 95, GREY)
d.write()

# ---------------------------------------------------------------------------
# 2. Measurement update
# ---------------------------------------------------------------------------
d = Diagram("fig_qraukf_measurement", "Measurement update: from sigma points to the posterior", 1500, 1420)

s1 = d.add("sigma", "<b>Sigma points</b><br>P = L L<sup>T</sup>, c = n + &lambda;<br>"
                    "q<sub>i</sub><sup>&plusmn;</sup> = q &otimes; Exp(&plusmn;&radic;c L<sub>i</sub>)",
           500, 85, 420, 90, GREEN)
s2 = d.add("model", "<b>Measurement model per head</b><br>"
                    "z<sub>r,i</sub> = Log(q_meas,r &otimes; conj(Exp(&minus;b_st,r,i)) &otimes; q<sub>i</sub><sup>&minus;1</sup>)",
           460, 210, 500, 80, BLUE)
s3 = d.add("stats", "<b>Innovation statistics</b><br>z&#772; = &Sigma; w<sub>m</sub> z<sub>i</sub>; "
                    "S = &Sigma; w<sub>c</sub> dz dz<sup>T</sup> + R0<br>"
                    "P<sub>xz</sub> = &Sigma; w<sub>c</sub> (x<sub>i</sub>&minus;x<sub>0</sub>) dz<sup>T</sup>",
           460, 330, 500, 90, GREEN)
s4 = d.add("modes", "<b>Mode-resolved NIS (2 heads)</b><br>d = (z1&minus;z2)/&radic;2, c = (z1+z2)/&radic;2<br>"
                    "S<sub>dd</sub>, S<sub>cc</sub>", 460, 455, 500, 80, ORANGE)
gate = d.add("gate", "NIS &gt; &sigma;<sub>g</sub><sup>2</sup> &middot; NZ/3 ?", 560, 580, 300, 95, YELLOW)

hard = d.add("hard", "<b>Hard reject</b><br>counters, streak<br>JAE flag", 990, 580, 260, 95, RED)
resetq = d.add("resetq", "reset?<br><font style='font-size:13px'>No: rejected</font>", 960, 720, 260, 95, YELLOW)
reset = d.add("reset", "<b>Reset</b><br>clear windows/coast/omega<br>P = P0; hard_reject = false",
              940, 1010, 380, 105, PURPLE)
huber = d.add("huber", "<b>Huber weight</b><br>w = min(1, &delta;/&radic;NIS)<br>"
                       "S_eff = S0 + R0/w<sup>2</sup><br>reuse LDLT when w = 1",
              500, 720, 400, 100, GREEN)
bias = d.add("bias", "<b>Bias gate</b><br>NIS &gt; &sigma;<sub>b</sub><sup>2</sup> ?<br>"
                     "dx<sub>b</sub> = 0; update continues", 500, 860, 400, 85, YBOX)
gain = d.add("gain", "<b>Gain & update</b><br>K = P<sub>xz</sub> S_eff<sup>&minus;1</sup>, dx = &minus;K z<br>"
                     "q &larr; q &otimes; Exp(dx<sub>&theta;</sub>), b &larr; b + dx<sub>b</sub><br>"
                     "P &larr; P &minus; K S_eff K<sup>T</sup>", 500, 990, 400, 110, GREEN)
adapt = d.add("adapt", "<b>R adaptation</b><br>2 heads: d = z1&minus;z2, R = &frac12; var(d)<br>"
                       "1 head: v &minus; S0; clamp / freeze", 500, 1140, 400, 90, ORANGE)
ret = d.add("ret", "<b>Return</b><br>updated / rejected<br>q_post, post_valid", 500, 1270, 400, 75, BLUE)

d.edge(s1, s2)
d.edge(s2, s3)
d.edge(s3, s4)
d.edge(s4, gate)
d.edge(gate, huber, "pass")
d.edge(gate, hard, "NIS too large", EDGE_RED)
d.edge(hard, resetq)
d.edge(resetq, reset, "Yes")
d.edge(reset, gain, "fuse reset frame", EDGE_DASH)
d.edge(huber, bias)
d.edge(bias, gain)
d.edge(gain, adapt)
d.edge(adapt, ret)

d.add("note", "<b>Counters:</b> hard reject, bias-gated, JAE and rate-rejected are "
              "separate from the total; a bias-gated or JAE frame still updates the attitude.",
      960, 1160, 460, 80, GREY)
d.write()

# ---------------------------------------------------------------------------
# 3. Two-head modes and gauge
# ---------------------------------------------------------------------------
d = Diagram("fig_qraukf_twohead", "Two-head joint update, modes and common-bias gauge", 1450, 800)

h1 = d.add("h1", "<b>Head 1</b><br>z1, b_st,1", 40, 80, 170, 75, BLUE)
h2 = d.add("h2", "<b>Head 2</b><br>z2, b_st,2", 40, 210, 170, 75, BLUE)
joint = d.add("joint", "<b>Joint update</b><br>z = [z1; z2] &isin; R<sup>6</sup><br>"
                       "S &isin; R<sup>6&times;6</sup>, P<sub>xz</sub> &isin; R<sup>12&times;6</sup>",
              280, 130, 290, 105, GREEN)
split = d.add("split", "<b>Orthonormal modes</b><br>rotate the 6-vector", 650, 145, 230, 75, ORANGE)
common = d.add("common", "<b>Common mode</b><br>c = (z1+z2)/&radic;2<br>"
                         "S<sub>cc</sub> = &frac12;(S11+S22+S12+S21)<br>contains P &rarr; tests attitude/gyro",
               970, 45, 400, 105, BLUE)
diff = d.add("diff", "<b>Differential mode</b><br>d = (z1&minus;z2)/&radic;2<br>"
                     "S<sub>dd</sub> = &frac12;(S11+S22&minus;S12&minus;S21)<br>P cancels &rarr; tests R",
             970, 220, 400, 105, GREEN)
adapt = d.add("adapt", "<b>Differential R estimator</b><br>R = &frac12; var<sub>win</sub>(d)<br>"
                       "winsorize at 3&sigma;<sub>d</sub>, clamp, freeze", 970, 390, 400, 90, ORANGE)
gauge = d.add("gauge", "<b>Common-bias gauge</b><br>only b_st,1&minus;b_st,2 is observable<br>"
                       "q &larr; q &otimes; Exp(&minus;c), b_st,j &larr; b_st,j &minus; c<br>"
                       "P is not transformed: the gauge direction has no likelihood curvature",
              280, 430, 520, 110, PURPLE)
nees = d.add("nees", "<b>NEES</b><br>6&times;6 attitude + gyro/rate<br>tracker-bias blocks excluded",
             850, 560, 380, 85, GREY)

d.edge(h1, joint)
d.edge(h2, joint)
d.edge(joint, split)
d.edge(split, common)
d.edge(split, diff)
d.edge(diff, adapt, "1 update")
d.edge(joint, gauge, "after update", EDGE_DASH)
d.edge(gauge, nees, "gauge-fixed posterior", EDGE_DASH)
d.edge(common, nees, "P consistency", EDGE_DASH)

d.add("note", "The joint update is the only form in which both innovations are formed against "
              "the same prior; the differential mode then cancels the shared attitude error.",
      280, 610, 760, 55, GREY)
d.write()

# ---------------------------------------------------------------------------
# 4. Predict and rate sources
# ---------------------------------------------------------------------------
d = Diagram("fig_qraukf_predict", "Predict: rate sources, sigma propagation and process noise", 1500, 950)

st = d.add("st", "<b>Star tracker</b><br>q_meas, q_valid", 40, 80, 210, 70, BLUE)
meas = d.add("meas", "<b>Measurement update</b><br>(Fig. 2)<br>attitude only", 40, 190, 210, 80, BLUE)
imu = d.add("imu", "<b>IMU</b><br>omega_meas", 40, 330, 210, 70, GREEN)
act = d.add("act", "<b>Actuator</b><br>tau_cmd, omega_nom", 40, 450, 210, 70, ORANGE)
hyb = d.add("hyb", "<b>Hybrid</b><br>omega_meas + omega_nom", 40, 570, 210, 70, PURPLE)

r_imu = d.add("r_imu", "<b>IMU rate</b><br>w<sub>i</sub> = omega_meas &minus; b<sub>g,i</sub><br>"
                       "+ &frac12; &alpha; dt + &frac12; I<sup>&minus;1</sup> tau dt<br>"
                       "+ &frac12; I<sub>wrong</sub><sup>&minus;1</sup> tau_dist dt",
              330, 320, 330, 95, GREEN)
r_act = d.add("r_act", "<b>Actuator rate</b><br>w<sub>i</sub> = omega_nom + b<sub>i</sub><br>"
                       "b = rate error", 330, 450, 330, 70, ORANGE)
r_hyb = d.add("r_hyb", "<b>Hybrid rate</b><br>w<sub>i</sub> = omega_nom + b<sub>i</sub><br>"
                       "plus 3-D rate update<br>z = omega_meas &minus; omega_nom", 330, 570, 330, 85, PURPLE)

prop = d.add("prop", "<b>Sigma propagation</b><br>q<sub>i</sub><sup>+</sup> = q<sub>i</sub> &otimes; "
                     "Exp(w<sub>i</sub> dt)<br>b<sub>i</sub><sup>+</sup> = b<sub>i</sub>, "
                     "b_st<sup>+</sup> = b_st", 760, 390, 340, 95, GREEN)
mean = d.add("mean", "<b>Tangent mean</b><br>&delta;x&#772; = &Sigma; w<sub>m</sub> d<sub>i</sub><br>"
                     "q<sup>+</sup> = q<sub>0</sub><sup>+</sup> &otimes; Exp(&delta;&theta;&#772;)",
             760, 520, 340, 85, ORANGE)
cov = d.add("cov", "<b>Covariance</b><br>P&#772; = D W D<sup>T</sup> + Q<br>"
                   "Q<sub>&theta;&theta;</sub> = &gamma; q<sub>gyro</sub> dt q<sub>f</sub><br>"
                   "Q<sub>gg</sub> = &gamma; q<sub>bias</sub> dt q<sub>f</sub><br>"
                   "Q<sub>st</sub> = q<sub>st</sub> dt q<sub>f</sub>", 760, 645, 340, 115, GREEN)
reset = d.add("reset", "<b>State reset</b><br>q<sup>+</sup>, b<sup>+</sup>, b_st<sup>+</sup><br>"
                       "P = P&#772;", 760, 800, 340, 70, BLUE)

d.edge(st, meas)
d.edge(imu, r_imu)
d.edge(act, r_act)
d.edge(hyb, r_hyb)
d.edge(r_imu, prop)
d.edge(r_act, prop)
d.edge(r_hyb, prop)
d.edge(prop, mean)
d.edge(mean, cov)
d.edge(cov, reset)
d.edge(meas, reset, "posterior q_post", EDGE_DASH)

d.add("note", "<b>Optional IMU terms:</b> constant-acceleration midpoint, commanded-torque "
              "midpoint, onboard gravity-gradient feedforward. The star tracker contributes to the "
              "update; it is not a rate source.", 330, 710, 380, 78, GREY)
d.add("note", "<b>Coast:</b> if neither head has a frame, inflate P<sub>&theta;&theta;</sub> "
              "and P<sub>gg</sub> after the predict, up to coast_cap.", 1130, 800, 330, 70, GREY)
d.write()

# ---------------------------------------------------------------------------
# 5. Filter bank
# ---------------------------------------------------------------------------
d = Diagram("fig_qraukf_bank", "Filter bank: primary, extras, schedule and handover", 1500, 720)

sensors = d.add("sensors", "<b>Plant / sensors</b><br>frames, IMU, torque", 40, 170, 220, 80, BLUE)
prim = d.add("prim", "<b>Primary QRAUKF</b><br>member 0<br>12-state joint update", 340, 80, 300, 90, GREEN)
extras = d.add("extras", "<b>Extras 1..3</b><br>QRAUKF / AttUkf<br>9-state sequential", 340, 250, 300, 90, ORANGE)
sched = d.add("sched", "<b>Schedule</b><br>|omega| bands: w_lo, w_hi<br>"
                       "t_since_valid coast hysteresis", 720, 80, 300, 90, PURPLE)
sel = d.add("sel", "<b>Select published member</b><br>band or pinned index<br>clamp to last", 720, 230, 300, 80, YELLOW)
hand = d.add("hand", "<b>Handover on switch</b><br>q, bias<br>QRAUKF&rarr;QRAUKF: full 12&times;12 P<br>"
                     "+ both b_st; AttUkf: 6&times;6", 700, 360, 390, 120, RED)
out = d.add("out", "<b>Published estimate</b><br>q, bias, omega<br>&rarr; controller / telemetry", 1100, 230, 300, 85, BLUE)
nees = d.add("nees", "<b>NEES / NIS</b><br>primary filter only<br>extras store_nees = false", 1100, 390, 300, 85, GREY)

d.edge(sensors, prim)
d.edge(sensors, extras)
d.edge(sched, sel)
d.edge(sel, hand, "cold target", EDGE_DASH)
d.edge(sel, out)

d.add("note", "The primary is stepped by the caller; the bank steps every extra on the same inputs. "
              "A warm member keeps its own state; only a cold member inherits q/bias (and the full "
              "QRAUKF covariance/both biases).", 40, 420, 620, 70, GREY)
d.write()

# ---------------------------------------------------------------------------
# 6. Robustness state machine
# ---------------------------------------------------------------------------
d = Diagram("fig_qraukf_robustness", "Robustness layer: gate, Huber, bias gate, JAE, reset and coast", 1350, 850)

normal = d.add("normal", "<b>Normal update</b><br>sigma points + measurement model", 380, 80, 360, 75, GREEN)
gate = d.add("gate", "NIS gate<br>&sigma;<sub>g</sub><sup>2</sup> NZ/3", 420, 200, 280, 95, YELLOW)
huber = d.add("huber", "<b>Huber</b><br>w = min(1, &delta;/&radic;NIS)", 380, 330, 360, 70, GREEN)
update = d.add("update", "<b>Gain / update</b><br>K, dx, q retraction, P", 380, 450, 360, 70, GREEN)
adapt = d.add("adapt", "<b>R adaptation</b><br>differential / single-head", 380, 570, 360, 70, ORANGE)
hard = d.add("hard", "<b>Hard reject</b><br>streak++, JAE flag", 830, 200, 260, 80, RED)
resetq = d.add("resetq", "reset?", 860, 325, 190, 75, YELLOW)
reset = d.add("reset", "<b>Reset</b><br>P0, clear windows/coast/omega<br>fuse triggering frame", 760, 440, 380, 105, PURPLE)
bias = d.add("bias", "<b>Bias gate</b><br>dx<sub>b</sub> = 0, still update", 830, 570, 300, 75, YBOX)
jae = d.add("jae", "<b>JAE fault</b><br>flag + counter, still update", 830, 680, 300, 70, ORANGE)
coast = d.add("coast", "<b>Coast</b><br>no frame from either head<br>inflate P, cap", 40, 200, 300, 85, RED)

d.edge(normal, gate)
d.edge(gate, huber, "pass")
d.edge(huber, update)
d.edge(update, adapt)
d.edge(gate, hard, "NIS too large", EDGE_RED)
d.edge(hard, resetq)
d.edge(resetq, reset, "Yes")
d.edge(reset, update, "fuse reset frame", EDGE_DASH)
d.edge(update, bias, "bias-gate branch", EDGE_DASH)
d.edge(bias, adapt, "no adaptation", EDGE_DASH)
d.edge(jae, adapt, "flag only", EDGE_DASH)
d.edge(normal, coast, "no frame", EDGE_DASH)
d.edge(coast, normal, "frame returns", EDGE_DASH)
d.write()


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    for name in (
        "fig_qraukf_cycle",
        "fig_qraukf_measurement",
        "fig_qraukf_twohead",
        "fig_qraukf_predict",
        "fig_qraukf_bank",
        "fig_qraukf_robustness",
    ):
        export(os.path.join(HERE, f"{name}.drawio"))