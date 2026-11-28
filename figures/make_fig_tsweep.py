#!/usr/bin/env python3
"""fig_tsweep.pdf -- distillation-temperature sweep under the primary
Mondrian certificate (ICNC camera-ready).

Data: results/agg_evsemcom_window_pooled_n20.json
(20 seeds; produced by evsemcom_icnc_r7.py + evsemcom_icnc_r7_agg.py).
Panels:
  (1) worst cheap-tier fixed-tier miscoverage, exact delta=0.15
      construction, calibration-resampled, exchangeable test stream
      (mean over 400 draws, seed-level 95% t interval), shipped vs
      recalibrated;
  (2) shipped-loop payload, cumulative and incremental accounting
      (mean, seed std);
  (3) label-free witnesses: rank witness (kNN scores) and entropy KS
      (mean, seed std).
Filled markers: teacher-only temperature (Eq. 4). Hollow markers:
conventional distillation (student temperature, hard-label weight 0.5).
Fonts are Type 42.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.0, "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.7,
})
HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(
    HERE, "..", "results",
    "agg_evsemcom_window_pooled_n20.json")))
TEMPS = [("kd_T1", 1.0), ("kd_T125", 1.25), ("kd_T15", 1.5),
         ("kd_T175", 1.75), ("kd_T2", 2.0)]
CONV = [("skd_T1a5", 1.0), ("skd_T2a5", 2.0)]
X = [t for _, t in TEMPS]
RED, GREEN, NAVY, ORANGE, REF = "#c0392b", "#27ae60", "#2c3e50", "#d35400", "0.4"


def worst(v, mode):
    cells = [A["resample"][f"{v}/{mode}/iid4_15/grid/r{i}"] for i in range(3)]
    c = max(cells, key=lambda z: z["mean"])
    return c["mean"], c["mean"] - c["ci"][0], c["ci"][1] - c["mean"]


def col(vals):
    a = np.array(vals)
    return a[:, 0], a[:, 1:].T


fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.95))

ax = axes[0]
ax.axhline(0.15, ls="--", lw=0.9, color=REF)
ax.text(2.0, 0.158, r"allowance $\delta$", color=REF, fontsize=6.6,
        ha="right", va="bottom")
m, e = col([worst(v, "shipped") for v, _ in TEMPS])
ax.errorbar(X, m, yerr=e, fmt="-o", ms=4, lw=1.1, color=RED, capsize=2,
            elinewidth=0.7, label="shipped")
m, e = col([worst(v, "recal") for v, _ in TEMPS])
ax.errorbar(X, m, yerr=e, fmt="-s", ms=4, lw=1.1, color=GREEN, capsize=2,
            elinewidth=0.7, label="recalibrated")
m, e = col([worst(v, "shipped") for v, _ in CONV])
ax.errorbar([t for _, t in CONV], m, yerr=e, fmt="o", ms=4.5, mfc="white",
            color=RED, capsize=2, elinewidth=0.7, label="shipped, conv. KD")
ax.set_ylabel("fixed-tier miscoverage (worst tier)")
ax.set_ylim(0, 0.6)
ax.legend(fontsize=5.6, frameon=False, loc="upper left", handlelength=1.4,
          borderpad=0.2, labelspacing=0.25)

ax = axes[1]
for fld, ls, lab in (("payload", "-", "cumulative"),):
    m = [A["loop_orig"][f"{v}/shipped/cl8_15"][fld][0] for v, _ in TEMPS]
    s = [A["loop_orig"][f"{v}/shipped/cl8_15"][fld][1] for v, _ in TEMPS]
    ax.errorbar(X, m, yerr=s, fmt="-o", ms=4, lw=1.1, color=RED, capsize=2,
                elinewidth=0.7, label=lab)
m = [A["loop_lookup"][f"{v}/shipped/cl8_15/0.1"]["payload_inc"][0]
     for v, _ in TEMPS]
s = [A["loop_lookup"][f"{v}/shipped/cl8_15/0.1"]["payload_inc"][1]
     for v, _ in TEMPS]
ax.errorbar(X, m, yerr=s, fmt="--^", ms=4, lw=1.1, color=RED, capsize=2,
            elinewidth=0.7, label="incremental")
ax.axhline(A["loop_orig"]["fp32/shipped/cl8_15"]["payload"][0], ls="-",
           lw=0.8, color=REF)
ax.axhline(A["loop_lookup"]["fp32/shipped/cl8_15/0.1"]["payload_inc"][0],
           ls="--", lw=0.8, color=REF)
ax.text(1.03, A["loop_orig"]["fp32/shipped/cl8_15"]["payload"][0] + 0.008,
        "fp32", color=REF, fontsize=6.6, ha="left", va="bottom")
ax.set_ylabel("shipped payload vs. full rate")
ax.set_ylim(0.2, 0.95)
ax.legend(fontsize=5.6, frameon=False, loc="upper left", handlelength=1.8,
          borderpad=0.2, labelspacing=0.25)

ax = axes[2]
m = [A["witness"][v]["knn_min3"][0] for v, _ in TEMPS]
s = [A["witness"][v]["knn_min3"][1] for v, _ in TEMPS]
ax.errorbar(X, m, yerr=s, fmt="-o", ms=4, lw=1.1, color=NAVY, capsize=2,
            elinewidth=0.7, label=r"rank witness $\omega$")
m = [A["witness"][v]["ks_max3"][0] for v, _ in TEMPS]
s = [A["witness"][v]["ks_max3"][1] for v, _ in TEMPS]
ax.errorbar(X, m, yerr=s, fmt="-D", ms=3.6, lw=1.1, color=ORANGE, capsize=2,
            elinewidth=0.7, label="entropy KS")
for v, t in CONV:
    ax.errorbar([t], [A["witness"][v]["knn_min3"][0]],
                yerr=[A["witness"][v]["knn_min3"][1]], fmt="o", ms=4.5,
                mfc="white", color=NAVY, capsize=2, elinewidth=0.7)
    ax.errorbar([t], [A["witness"][v]["ks_max3"][0]],
                yerr=[A["witness"][v]["ks_max3"][1]], fmt="D", ms=4,
                mfc="white", color=ORANGE, capsize=2, elinewidth=0.7)
ax.axhline(0.5, ls=":", lw=0.9, color="0.45")
ax.text(1.0, 0.515, r"screen $\omega{=}0.5$", color="0.45", fontsize=6.4,
        ha="left", va="bottom")
ax.set_ylabel("witness value")
ax.set_ylim(0, 1.0)
ax.legend(fontsize=5.6, frameon=False, loc="lower left", handlelength=1.6,
          borderpad=0.2, labelspacing=0.25)

for ax in axes:
    ax.set_xlabel("distillation temperature")
    ax.set_xticks(X)
    ax.grid(True, lw=0.4, alpha=0.5)
fig.tight_layout(pad=0.5)
out = os.path.join(HERE, "fig_tsweep.pdf")
fig.savefig(out, bbox_inches="tight")
fig.savefig(out[:-4] + ".png", bbox_inches="tight", dpi=220)
print("wrote", out)
