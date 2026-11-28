"""Fig. 1 of the paper: the experiment pipeline and the outcome scatter.

The BER panel is drawn from the A2G channel model in src/channel_a2g.py.
The scatter reads results/agg_evsemcom_window_pooled_n20.json (20 seeds).
Writes figures/fig_pipeline.pdf and figures/fig_pipeline.png."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import channel_a2g as ch

BLUE, ORANGE, GREEN, GREY = "#2470a8", "#d1611e", "#2c8a5a", "#6b6b6b"
RED, INK, PURPLE = "#b03a3a", "#1b1b1b", "#7d3c98"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.2, "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "axes.linewidth": 0.6})

FW, FH = 7.2, 2.5
AR = FW / FH
fig = plt.figure(figsize=(FW, FH))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 1); bg.set_ylim(0, 1)
bg.axis("off")
FLOW = 0.60
TY = 0.985


def stage_title(xc, text, color=INK):
    bg.text(xc, TY, text, fontsize=7.6, fontweight="bold", color=color,
            ha="center", va="top")
    bg.plot([xc - 0.028, xc + 0.028], [TY - 0.062] * 2, lw=1.2,
            color="0.35", solid_capstyle="butt")


def arrow(x0, x1, y=FLOW, color="0.45", lw=1.2):
    bg.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", lw=lw, color=color,
                                shrinkA=0, shrinkB=0))


def iso_block(x0, w, h, yc, edge, front, top, side, lw=1.1):
    dx = 0.013
    dy = dx * AR * 0.72
    fx0, fx1 = x0, x0 + w
    fy0, fy1 = yc - h / 2, yc + h / 2
    bg.add_patch(Rectangle((fx0 + 0.006, fy0 - 0.018), w + dx, h + dy,
                 facecolor="0.82", edgecolor="none", alpha=0.45, zorder=1))
    bg.add_patch(Polygon([(fx0, fy1), (fx1, fy1), (fx1 + dx, fy1 + dy),
                          (fx0 + dx, fy1 + dy)], closed=True, facecolor=top,
                 edgecolor=edge, lw=lw, zorder=2))
    bg.add_patch(Polygon([(fx1, fy0), (fx1 + dx, fy0 + dy),
                          (fx1 + dx, fy1 + dy), (fx1, fy1)], closed=True,
                 facecolor=side, edgecolor=edge, lw=lw, zorder=2))
    bg.add_patch(Polygon([(fx0, fy0), (fx1, fy0), (fx1, fy1), (fx0, fy1)],
                 closed=True, facecolor=front, edgecolor=edge, lw=lw,
                 zorder=4))
    return fy0, fy1


BH = 0.34

# ---- S1: certified link (cube + ladder glyph) + BER panel below ------
s1x, s1w = 0.015, 0.115
c1 = s1x + s1w / 2
f0, f1 = iso_block(s1x, s1w, BH, FLOW, BLUE, "#eaf2f9", "#bcd8ee",
                   "#93c0e4")
bg.text(c1, f1 - 0.055, "sign-code ladder", fontsize=6.1, ha="center",
        va="center", color=INK, zorder=5)
bg.text(c1, f1 - 0.125, r"$\rho\in\{.25,.5,1\}$ + rep-3", fontsize=5.7,
        ha="center", va="center", color=INK, zorder=5)
lw_full = 0.062
ly = f0 + 0.115
for i, frac in enumerate([0.25, 0.5, 1.0]):
    bg.add_patch(Rectangle((c1 - lw_full / 2, ly - i * 0.038),
                 lw_full * frac, 0.024, facecolor=BLUE, edgecolor="none",
                 alpha=0.45 + 0.18 * i, zorder=5))
for k in range(3):
    bg.add_patch(Rectangle((c1 - lw_full / 2, ly - 3 * 0.038 + k * 0.0085),
                 lw_full, 0.006, facecolor=BLUE, edgecolor="none",
                 zorder=5))
stage_title(c1, "Certified link", color=BLUE)

bg.text(c1, 0.385, "A2G mission BER  0 to 0.28", fontsize=5.5,
        ha="center", va="center", color=BLUE)
h1 = 0.20
ax1 = fig.add_axes([s1x, 0.155, s1w, h1])
T = 134
seg = T // 5
dg = np.concatenate([np.full(seg, 100.0), np.linspace(100, 1000, seg),
                     np.full(seg, 1000.0), np.linspace(1000, 150, seg),
                     np.full(T - 4 * seg, 150.0)])
bp = [ch.ber_bpsk_rician(ch.snr_db(60.0, g, "suburban"),
                         ch.k_factor_db(ch.elevation_deg(60.0, g)))
      for g in dg]
ax1.plot(bp, lw=1.0, color=BLUE)
ax1.fill_between(range(T), 0, bp, color=BLUE, alpha=0.15)
ax1.set_xticks([]); ax1.set_yticks([])
ax1.set_ylim(0, 0.33)
for sp in ax1.spines.values():
    sp.set_linewidth(0.9); sp.set_color(BLUE)
bg.text(c1, 0.105, "frozen at calibration time", fontsize=5.6,
        ha="center", va="center", color="0.4")

# ---- S2: conformal certificate (cube, math + shipped note) -----------
s2x, s2w = 0.175, 0.135
c2 = s2x + s2w / 2
f0, f1 = iso_block(s2x, s2w, BH, FLOW, GREEN, "#eaf6ef", "#bfe3cd",
                   "#93cfab")
for i, (t, fs) in enumerate([
        (r"$\widehat{E}_r(\phi)$: Mondrian, split-cal", 6.0),
        (r"$\delta{=}0.15$ ($\delta/R$ sel.-valid)", 6.0),
        (r"escalate until $\widehat{E}_r \leq \varepsilon$", 6.0)]):
    bg.text(c2, f1 - 0.045 - i * 0.063, t, fontsize=fs, ha="center",
            va="center", color=INK, zorder=5)
# footer band unique to this block: the shipped-once contract
bg.add_patch(Rectangle((s2x, f0), s2w, 0.088, facecolor="#bfe3cd",
             edgecolor=GREEN, lw=1.1, zorder=4.5))
bg.text(c2, f0 + 0.045, "calibrated once on fp32,\nthen shipped",
        fontsize=5.1, ha="center", va="center", color="#1d5c39",
        style="italic", zorder=5, linespacing=1.25)
stage_title(c2, "Certificate = controller", color=GREEN)

# ---- S3: compression cube + quantization-matrix glyph ----------------
s3x, s3w = 0.355, 0.135
c3 = s3x + s3w / 2
f0, f1 = iso_block(s3x, s3w, BH, FLOW, ORANGE, "#fdf1e6", "#f3cfa9",
                   "#e9b27f")
for i, t in enumerate(["PTQ: INT8 / INT4 / binary",
                       r"KD: binary, 2-bit, $T\in[1,4]$",
                       "codec: scales, ranking"]):
    bg.text(c3, f1 - 0.055 - i * 0.066, t, fontsize=5.8, ha="center",
            va="center", color="#8a4a12", zorder=5)
# fp32 -> INT4 -> binary weight-matrix triptych
vals = np.array([[0.15, 0.55, 0.85, 0.35], [0.7, 0.25, 0.5, 0.95],
                 [0.45, 0.8, 0.1, 0.6], [0.9, 0.4, 0.65, 0.2]])
cmap = plt.get_cmap("Oranges")
cell = 0.0062
gy = f0 + 0.032
for gi, q in enumerate([16, 4, 2]):
    gx = c3 - 0.058 + gi * 0.047
    lv = np.round(vals * (q - 1)) / (q - 1)
    for r_ in range(4):
        for cc in range(4):
            bg.add_patch(Rectangle(
                (gx + cc * cell, gy + r_ * cell * AR * 0.42),
                cell, cell * AR * 0.42,
                facecolor=cmap(0.25 + 0.6 * lv[r_, cc]),
                edgecolor="white", lw=0.2, zorder=5))
    if gi < 2:
        bg.text(gx + 4 * cell + 0.0095, gy + 0.02, r"$\rightarrow$",
                fontsize=6.0, ha="center", va="center", color="#8a4a12",
                zorder=5)
stage_title(c3, "Compression, post-cal.", color=ORANGE)
bg.text(c3, 0.385, "applied AFTER the certificate is frozen;\n20-seed sweep",
        fontsize=5.6, ha="center", va="top", color="0.4", linespacing=1.25)

# ---- S4: witness cube + rank-mapping glyph ---------------------------
s4x, s4w = 0.525, 0.125
c4 = s4x + s4w / 2
f0, f1 = iso_block(s4x, s4w, BH, FLOW, GREY, "#f4f5f6", "#d9dcde",
                   "#c2c6c9")
bg.text(c4, f1 - 0.062,
        r"$\omega = \min_r \rho_{\mathrm{S}}(\widehat{E}^{\mathrm{fp32}}_r, \widehat{E}^{\mathrm{dep}}_r)$",
        fontsize=6.1, ha="center", va="center", zorder=5)
bg.text(c4, f1 - 0.135, "rank witness,\ncalibration stream", fontsize=5.5,
        ha="center", va="top", color="0.35", zorder=5, linespacing=1.25)
lx, rx = c4 - 0.022, c4 + 0.022
perm = [0, 1, 3, 2, 4]
gy0 = f0 + 0.028
for i in range(5):
    yi = gy0 + i * 0.022
    yj = gy0 + perm[i] * 0.022
    crossed = perm[i] != i
    col = PURPLE if crossed else GREY
    bg.plot([lx, rx], [yi, yj], lw=0.7, color=col, alpha=0.85, zorder=5)
    bg.scatter([lx], [yi], s=3.5, color=GREY, zorder=6)
    bg.scatter([rx], [yj], s=3.5, color=col, zorder=6)
stage_title(c4, "Witness", color=GREY)

# ---- S5: outcome scatter (real Table I values) -----------------------
s5x, s5w = 0.735, 0.245
h5 = 0.56
ax5 = fig.add_axes([s5x, 0.29, s5w, h5])
# Points are read from the 20-seed aggregate (evsemcom_icnc_r7_agg.py):
# x = rank witness (mean over seeds), y = worst cheap-tier fixed-tier
# miscoverage of the shipped certificate under the exact delta=0.15
# construction (calibration-resampled, exchangeable test stream).
import json as _json
_A = _json.load(open(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "results",
    "agg_evsemcom_window_pooled_n20.json")))


def _pt(v):
    y_ = max(_A["resample"][f"{v}/shipped/iid4_15/grid/r{i}"]["mean"]
             for i in range(3))
    return _A["witness"][v]["knn_min3"][0], y_


REG = {"int8": "S", "int4": "S", "enc_scale_i4": "S", "enc_scale_bin": "S",
       "enc_imp_i4": "L", "bin": "L", "kd_i2": "L",
       "kd_T4": "C", "kd_T2": "C",
       "kd_T1": "ST", "kd_T125": "ST", "skd_T1a5": "ST", "skd_T2a5": "ST"}
cols = {"S": GREEN, "L": RED, "C": ORANGE, "ST": PURPLE, "ref": INK}
P = {v: _pt(v) for v in REG}
y_fp = max(_A["resample"][f"fp32/shipped/iid4_15/grid/r{i}"]["mean"]
           for i in range(3))
ax5.axhline(0.15, color="0.45", ls="--", lw=0.8)
ax5.axvline(0.5, color="0.45", ls=":", lw=0.8)
ax5.scatter([1.0], [y_fp], c=INK, s=60, marker="*", zorder=5,
            edgecolors="white", linewidths=0.4)
for v, q in REG.items():
    ax5.scatter([P[v][0]], [P[v][1]], c=cols[q], s=30, zorder=5,
                edgecolors="white", linewidths=0.4)
ax5.text(-0.26, 0.165, r"allowance $\delta$", fontsize=5.2, color="0.35")
ax5.text(0.52, 0.665, "screen", fontsize=5.2, color="0.35")
ax5.annotate("fp32", (1.0, y_fp), xytext=(1.0, 0.025), fontsize=5.4,
             ha="center")
ax5.annotate("safe (S)", (0.94, 0.11), xytext=(0.60, 0.035),
             fontsize=5.6, color=GREEN)
ax5.annotate("loud (L):\nbinary PTQ, KD 2-bit", (0.0, 0.59),
             xytext=(-0.25, 0.47), fontsize=5.4, color=RED)
ax5.annotate("ranking INT4 (L)", P["enc_imp_i4"], xytext=(-0.02, 0.345),
             fontsize=5.4, color=RED)
ax5.annotate("conservative (C)", P["kd_T4"], xytext=(-0.25, 0.075),
             fontsize=5.4, color=ORANGE)
ax5.annotate("STEALTH (ST):\ndistilled students", P["skd_T2a5"],
             xytext=(0.56, 0.52), fontsize=5.6, color=PURPLE,
             fontweight="bold")
ax5.set_xlabel(r"witness $\omega$", fontsize=6.4, labelpad=1.5)
ax5.tick_params(labelsize=5.5, pad=1.5)
ax5.set_xlim(-0.28, 1.1); ax5.set_ylim(0.0, 0.70)
for sp in ax5.spines.values():
    sp.set_linewidth(0.9)
ax5.spines[["top", "right"]].set_visible(False)
bg.text(s5x + 0.012, 0.885, "shipped fixed-tier miscoverage (worst tier)",
        fontsize=5.8, ha="left", va="center", color="0.35")
stage_title(s5x + s5w / 2, "Validity vs. witness map", color=PURPLE)

# ---- flow arrows (clear gaps, no label collisions) -------------------
arrow(0.145, 0.170)
arrow(0.325, 0.350)
arrow(0.505, 0.520)
arrow(0.666, 0.700)

# ---- recalibration return: clean bottom elbow ------------------------
dash = dict(lw=1.1, color=GREEN, linestyle=(0, (5, 3)))
bg.plot([0.748, 0.748], [0.215, 0.075], **dash, zorder=1)
bg.plot([0.748, 0.2425], [0.075, 0.075], **dash, zorder=1)
bg.annotate("", xy=(0.2425, FLOW - BH / 2 - 0.006),
            xytext=(0.2425, 0.075),
            arrowprops=dict(arrowstyle="-|>", lw=1.1, color=GREEN,
                            linestyle=(0, (5, 3)), shrinkA=0, shrinkB=0),
            zorder=1)
bg.text(0.497, 0.045,
        "recalibration on the compressed system restores per-tier "
        "coverage in every tested configuration (not usefulness)", fontsize=5.9, color=GREEN,
        ha="center", va="center")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "fig_pipeline")
fig.savefig(out + ".pdf", bbox_inches="tight")
fig.savefig(out + ".png", bbox_inches="tight", dpi=220)
print("wrote fig_pipeline.pdf")
