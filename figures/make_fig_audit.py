"""README figure: shipped vs. recalibrated fixed-tier miscoverage per variant.

Reads results/agg_evsemcom_window_pooled_n20.json (20 seeds, 400 calibration
draws, exact delta=0.15 construction, grid test stream). For each variant the
plotted value is the worst of the three cheap tiers (rho = 0.25 / 0.5 / 1.0),
the same quantity as the y-axis of Fig. 1 and the bold cells of Table I.
Writes figures/fig_audit.png and figures/fig_audit.pdf.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(HERE, "..", "results",
                                "agg_evsemcom_window_pooled_n20.json")))
R = A["resample"]

# (key, label, regime) in Table I order.
ROWS = [
    ("fp32", "fp32 reference", "-"),
    ("int8", "INT8 heads", "S"),
    ("int4", "INT4 heads", "S"),
    ("enc_scale_i4", "scale INT4", "S"),
    ("enc_scale_bin", "scale mean", "S"),
    ("enc_imp_i4", "ranking INT4", "L"),
    ("bin", "binary PTQ", "L"),
    ("kd_i2", "KD 2-bit", "L"),
    ("kd_T4", "KD binary, T=4", "C"),
    ("kd_T2", "KD binary, T=2", "C"),
    ("kd_T1", "KD binary, T=1", "ST"),
    ("skd_T1a5", "conv. KD, T=1", "ST"),
    ("skd_T2a5", "conv. KD, T=2", "ST"),
]
COL = {"-": "#1b1b1b", "S": "#2c8a5a", "L": "#b03a3a", "C": "#d1611e",
       "ST": "#7d3c98"}
NAME = {"S": "safe", "L": "invalid, flagged", "C": "conservative",
        "ST": "invalid, not flagged"}


def worst(v, m):
    cells = [R[f"{v}/{m}/iid4_15/grid/r{i}"] for i in range(3)]
    c = max(cells, key=lambda c: c["mean"])
    return c["mean"], c["ci"]


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5, "pdf.fonttype": 42, "axes.linewidth": 0.7})
fig, ax = plt.subplots(figsize=(6.6, 4.0))
n = len(ROWS)
for k, (v, lab, reg) in enumerate(ROWS):
    yk = n - 1 - k
    s, sci = worst(v, "shipped")
    ax.plot([s], [yk], "o", ms=7, color=COL[reg], zorder=3)
    ax.plot(sci, [yk, yk], "-", lw=1.4, color=COL[reg], zorder=2)
    if v != "fp32":
        r, _ = worst(v, "recal")
        ax.plot([r], [yk], "s", ms=5.5, mfc="white", mec="#6b6b6b",
                mew=1.2, zorder=3)
        ax.plot([r, s], [yk, yk], ":", lw=0.9, color="#9a9a9a", zorder=1)
ax.axvline(0.15, ls="--", lw=1.0, color="#6b6b6b")
ax.text(0.155, n - 0.45, "allowance $\\delta$ = 0.15", fontsize=7.5,
        color="#6b6b6b", va="bottom")
ax.set_yticks(range(n))
ax.set_yticklabels([f"{lab}  [{reg}]" if reg != "-" else lab
                    for _, lab, reg in ROWS][::-1])
for t, (_, _, reg) in zip(ax.get_yticklabels(), ROWS[::-1]):
    t.set_color(COL[reg])
ax.set_xlim(-0.01, 0.75)
ax.set_ylim(-0.7, n - 0.1)
ax.set_xlabel("worst cheap-tier miscoverage (20 seeds, 95% CI)")
ax.grid(axis="x", lw=0.4, color="#dddddd")
ax.spines[["top", "right"]].set_visible(False)
h = [plt.Line2D([], [], marker="o", ls="", color="#444444", ms=6,
                label="shipped fp32 certificate"),
     plt.Line2D([], [], marker="s", ls="", mfc="white", mec="#6b6b6b",
                ms=5.5, label="recalibrated")]
h += [plt.Line2D([], [], marker="o", ls="", color=COL[r], ms=6,
                 label=f"{r}: {NAME[r]}") for r in ("S", "L", "C", "ST")]
ax.legend(handles=h, loc="upper right", fontsize=7.2, frameon=True,
          framealpha=0.95, edgecolor="#dddddd")
fig.tight_layout()
out = os.path.join(HERE, "fig_audit")
fig.savefig(out + ".png", dpi=220, bbox_inches="tight")
fig.savefig(out + ".pdf", bbox_inches="tight")
print("wrote", out + ".png")
