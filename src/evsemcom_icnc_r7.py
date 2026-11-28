"""ICNC camera-ready analyses (r7), one seed per invocation.

Same pipeline as r1 (Table I) / r5 (fixed-tier audit): same splits, heads,
transmit path, calibration grids and RNG streams, so the r1 mond15 loop and
the r5 iid fixed-tier cells are reproduced for the shared variants. Added
for the reviews:

  A  fixed-tier raw data (entropy feature, excess) for EVERY variant, on
     the mission path and on an iid-grid test stream that follows the
     calibration sampling rule exactly; bound tables for shipped (fp32)
     and recalibrated sources. Miscoverage, paired differences and
     per-bin tables are computed offline by the aggregator.
  B  calibration-resampled audit: NREP re-partitions of the held-out
     half into calibration/test, new channel draws, heads fixed.
  D  incremental-redundancy loop (shared noise across tiers, payload =
     delivered tier) next to the cumulative accounting of Table I.
  E  risk allocation in isolation (same bins, delta vs delta/R).
  F  conventional distillation (student temperature, hard-label term).
  G  confidence-threshold rate adaptation baseline.
  I  witnesses: kNN-rank, Mondrian-rank, entropy-rank, entropy KS,
     accept-rate shift, decision agreement.

Usage: r7.py --feats X_pooled.npz --recs X_recs.npz --seed S
              --split window|recdisj --prep pooled|train --out OUT.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import channel_a2g as ch

ap = argparse.ArgumentParser()
ap.add_argument("--feats", required=True)
ap.add_argument("--recs", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--split", default="window")
ap.add_argument("--prep", default="pooled")
ap.add_argument("--nrep", type=int, default=20)
ap.add_argument("--out", required=True)
A = ap.parse_args()

t0 = time.time()
zz = np.load(A.feats, allow_pickle=True)
X0, fams = zz["X"], zz["fams"]
recs = np.load(A.recs, allow_pickle=True)["recs"]
labels = sorted(set(fams)); y = np.array([labels.index(l) for l in fams])
n, d = X0.shape
K = len(labels)
clean = np.char.startswith(fams.astype(str), "clean")

BLK = 64
BER_GRID = [0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.35]
RHOS = [("rho0.25", 0.25, 1), ("rho0.5", 0.5, 1), ("rho1.0", 1.0, 1),
        ("rho1.0", 1.0, 3)]
FULL = 3
R1_VARIANTS = ["fp32", "int8", "int4", "bin",
               "enc_scale_i4", "enc_scale_bin", "enc_imp_i4",
               "kd_T1", "kd_T15", "kd_T2", "kd_T4", "kd_i2"]
KD_TEMP = {"kd_T1": 1.0, "kd_T15": 1.5, "kd_T2": 2.0, "kd_T4": 4.0,
           "kd_i2": 1.0, "kd_T125": 1.25, "kd_T175": 1.75}
SKD = {"skd_T1a5": (1.0, 0.5), "skd_T2a5": (2.0, 0.5),
       "skd_T2a9": (2.0, 0.9), "skd_T4a9": (4.0, 0.9)}
VARIANTS = R1_VARIANTS + ["kd_T125", "kd_T175"] + list(SKD)
EPSS = [0.05, 0.10]
EPS = 0.10
R_TIERS = 4
TAUS = [round(float(x), 4) for x in np.linspace(0.40, 0.995, 60)]
seed = A.seed


def q_vec(v, bits):
    s = np.abs(v).max() / (2 ** (bits - 1) - 1)
    return np.clip(np.round(v / s), -(2**(bits-1)-1), 2**(bits-1)-1) * s


def quantize_W(W, variant):
    if variant == "bin":
        return np.sign(W) * np.abs(W).mean()
    bits = {"int8": 8, "int4": 4}[variant]
    s = np.abs(W).max() / (2 ** (bits - 1) - 1)
    return np.clip(np.round(W / s), -(2**(bits-1)-1), 2**(bits-1)-1) * s


def softmax(logits):
    logits = logits - logits.max(1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(1, keepdims=True)


def f64(Z, lr):
    """Pre-cast once. Mixed float32 @ float64 products upcast the float32
    operand exactly, and lr * Z.T is formed in float32 as before, so the
    arithmetic is bit-identical to the r1 loops and only faster."""
    return Z.astype(np.float64), (lr * Z.T).astype(np.float64)


def train_probe(Z, yt, epochs=300, lr=0.5):
    W = np.zeros((Z.shape[1], K)); b = np.zeros(K)
    Zd, lZT = f64(Z, lr)
    for _ in range(epochs):
        p = softmax(Zd @ W + b)
        p[np.arange(len(yt)), yt] -= 1
        W -= lZT @ p / len(yt); b -= lr * p.mean(0) * K
    return W, b


def qforward(Wf, kind):
    if kind == "bin":
        return np.sign(Wf) * np.abs(Wf).mean()
    s = np.abs(Wf).max() / 1.5
    return (np.clip(np.round(Wf / s - 0.5), -2, 1) + 0.5) * s


def train_kd(Z, Wt, bt, kind, temp, epochs=400, lr=0.2):
    """Paper Eq. (4): teacher-only temperature, no hard-label term."""
    Zd, lZT = f64(Z, lr)
    tp = softmax((Zd @ Wt + bt) / temp)
    Wf = Wt.copy(); b = bt.copy()
    for _ in range(epochs):
        p = softmax(Zd @ qforward(Wf, kind) + b)
        g = (p - tp) / len(Z)
        Wf -= lZT @ g
        b -= lr * g.sum(0) * K
    return qforward(Wf, kind), b


def train_kd_std(Z, yt, Wt, bt, kind, temp, alpha, epochs=400, lr=0.2):
    """Conventional distillation: alpha T^2 KL(sigma(zt/T)||sigma(zs/T))
    + (1-alpha) CE(y, sigma(zs)); temperature on both sides."""
    Zd, lZT = f64(Z, lr)
    tp = softmax((Zd @ Wt + bt) / temp)
    Y = np.zeros((len(yt), K)); Y[np.arange(len(yt)), yt] = 1.0
    Wf = Wt.copy(); b = bt.copy()
    for _ in range(epochs):
        zs = Zd @ qforward(Wf, kind) + b
        g = (alpha * temp * (softmax(zs / temp) - tp)
             + (1 - alpha) * (softmax(zs) - Y)) / len(Z)
        Wf -= lZT @ g
        b -= lr * g.sum(0) * K
    return qforward(Wf, kind), b


def rank_avg(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="stable")
    r = np.empty(len(a)); r[order] = np.arange(len(a), dtype=float)
    s = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    ra = rank_avg(a); rb = rank_avg(b)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra * rb).sum()
                 / (np.sqrt((ra**2).sum() * (rb**2).sum()) + 1e-12))


def ks_stat(a, b):
    a = np.sort(a); b = np.sort(b)
    allv = np.concatenate([a, b])
    ca = np.searchsorted(a, allv, side="right") / len(a)
    cb = np.searchsorted(b, allv, side="right") / len(b)
    return float(np.abs(ca - cb).max())


# ------------------------------------------------------------- splits
rng = np.random.default_rng(seed)
if A.split == "window":
    perm = rng.permutation(n)
    tr = perm[:int(.5*n)]
    calb = perm[int(.5*n):int(.75*n)]
    te = perm[int(.75*n):]
    held = np.concatenate([calb, te])
    held_recs = None
else:
    # recdisj: streams are the unit, stratified by class (r4 convention).
    # basedisj: base recordings are the unit (a corrupted stream and its
    # clean source always share a split), stratified by source dataset.
    if A.split == "recdisj":
        grp, strat = recs, fams
    else:
        grp = np.array([r_.replace("m3edD_", "m3ed_").replace("m3edH_", "m3ed_")
                        .replace("m3edN_", "m3ed_").replace("tumvieD_", "tumvie_")
                        .replace("tumvieH_", "tumvie_").replace("tumvieN_", "tumvie_")
                        for r_ in recs])
        strat = np.array([g.split("_")[0] for g in grp])
    cal_g, te_g, tr_g = [], [], []
    FAMREC = {}
    for s_ in sorted(set(strat.tolist())):
        rs = sorted(set(grp[strat == s_].tolist()))
        rng.shuffle(rs)
        if A.split == "recdisj":
            ncal = nte = max(1, int(round(len(rs) * 0.25)))
        else:
            ncal = nte = 2 if len(rs) >= 7 else 1
        cal_g += rs[:ncal]
        te_g += rs[ncal:ncal + nte]
        tr_g += rs[ncal + nte:]
        FAMREC[s_] = (rs[:ncal + nte], ncal)

    def streams(groups):
        return sorted(set(recs[np.isin(grp, groups)].tolist()))
    tr_recs, cal_recs, te_recs = streams(tr_g), streams(cal_g), streams(te_g)
    tr = np.where(np.isin(recs, tr_recs))[0]

if A.split == "window" and A.prep == "pooled":
    mu = X0[clean].mean(0); sd = X0[clean].std(0) + 1e-6
else:
    ctr = tr[clean[tr]]
    mu = X0[ctr].mean(0); sd = X0[ctr].std(0) + 1e-6
Xn = (X0 - mu) / sd

imp_fp = np.abs(Xn[tr]).mean(0)
imp_q = q_vec(imp_fp, 4)


def keepset(imp, rho):
    kcount = int(round(rho * d))
    order = np.argsort(-imp, kind="stable")[:kcount]
    keep = np.zeros(d, bool); keep[order] = True
    return keep


KEEP, SCALE = {}, {}
for vname in VARIANTS:
    imp = imp_q if vname == "enc_imp_i4" else imp_fp
    KEEP[vname] = {}; SCALE[vname] = {}
    for code, rho, _ in RHOS:
        keep = keepset(imp, rho)
        # same expression as r1 (float32 summation order matters:
        # binary students are sensitive to 1e-4 scale changes)
        sc = (np.abs(Xn[tr][:, keep]).mean(0) if A.prep == "train"
              else np.abs(Xn[:, keep]).mean(0))
        if vname == "enc_scale_i4":
            sc = q_vec(sc, 4)
        elif vname == "enc_scale_bin":
            sc = np.full_like(sc, sc.mean())
        KEEP[vname][code] = keep
        SCALE[vname][code] = sc
LADDER_BITS = [int(d*0.25), int(d*0.5), d, 3*d]
KFP, KQ = KEEP["fp32"], KEEP["enc_imp_i4"]


def tx_bits(idx, keep, repe, ber, r):
    B = (Xn[np.ix_(idx, np.where(keep)[0])] > 0).astype(np.uint8)
    if repe == 1:
        return B ^ (r.random(B.shape) < ber).astype(np.uint8)
    votes = np.zeros_like(B, dtype=np.int16)
    for _ in range(repe):
        votes += (B ^ (r.random(B.shape) < ber).astype(np.uint8))
    return (votes * 2 > repe).astype(np.uint8)


def recon(Br, keep, sc):
    Z = np.zeros((len(Br), d), np.float32)
    Z[:, keep] = (Br * 2.0 - 1.0) * sc
    return Z


HEADS = {v: {} for v in VARIANTS}
for code in ("rho0.25", "rho0.5", "rho1.0"):
    rtr = np.random.default_rng(100 + seed)
    Btr = tx_bits(tr, KFP[code], 1, 0.0, rtr)
    Ztr = recon(Btr, KFP[code], SCALE["fp32"][code])
    W, b = train_probe(Ztr, y[tr])
    for v in VARIANTS:
        if v in ("int8", "int4", "bin"):
            HEADS[v][code] = (quantize_W(W, v), b.copy())
        elif v in SKD:
            HEADS[v][code] = train_kd_std(Ztr, y[tr], W, b, "bin", *SKD[v])
        elif v.startswith("kd_"):
            kind = "i2" if v == "kd_i2" else "bin"
            HEADS[v][code] = train_kd(Ztr, W, b, kind, KD_TEMP[v])
        else:
            HEADS[v][code] = (W.copy(), b.copy())
print(f"heads done ({time.time()-t0:.0f}s)", flush=True)


def stats_v(Bfp, Bq, ri, v, yt):
    """-> [entropy, margin, lowconf, mean top-1], block error."""
    code = RHOS[ri][0]
    Br = Bq if v == "enc_imp_i4" else Bfp
    Z = recon(Br, KEEP[v][code], SCALE[v][code])
    W, b = HEADS[v][code]
    p = softmax(Z @ W + b)
    srt = np.sort(p, 1)
    feats = np.array([-(p * np.log(p + 1e-12)).sum(1).mean(),
                      (srt[:, -1] - srt[:, -2]).mean(),
                      float((srt[:, -1] < 0.5).mean()),
                      float(srt[:, -1].mean())])
    return feats, float((np.argmax(p, 1) != yt).mean())


def blocks_of(idx):
    return [idx[i:i+BLK] for i in range(0, len(idx) - BLK, BLK)]


def rec_blocks(rec_list):
    blocks, brecs = [], []
    for rc in sorted(rec_list):
        idx = np.where(recs == rc)[0]
        for i in range(0, len(idx) - BLK + 1, BLK):
            blocks.append(idx[i:i+BLK]); brecs.append(rc)
    return blocks, brecs


def half_by_recs(cal_recs_, brecs, r):
    rs = sorted(cal_recs_)
    r.shuffle(rs)
    edge = set(rs[:len(rs) // 2])
    return np.array([0 if rc in edge else 1 for rc in brecs])


if A.split == "window":
    cal_blocks = blocks_of(calb)[:220]
    hf = len(cal_blocks) // 2
    cal_half = np.array([0 if i < hf else 1 for i in range(len(cal_blocks))])
    te_blocks = blocks_of(te)
    te_brecs = None
else:
    cal_blocks, cal_brecs = rec_blocks(cal_recs)
    te_blocks, te_brecs = rec_blocks(te_recs)
    cal_half = half_by_recs(cal_recs, cal_brecs,
                            np.random.default_rng(500 + seed))


def empty_cal():
    return {v: {"F": [[] for _ in range(4)], "EX": [[] for _ in range(4)],
                "half": []} for v in VARIANTS}


def finish_cal(C):
    for v in VARIANTS:
        C[v]["F"] = [np.array(a) for a in C[v]["F"]]
        C[v]["EX"] = [np.array(a) for a in C[v]["EX"]]
        C[v]["half"] = np.array(C[v]["half"])
    return C


def add_record(C, tiers, blk, hp):
    for v in VARIANTS:
        _, ef = stats_v(*tiers[FULL], FULL, v, y[blk])
        for ri in range(4):
            f_r, er = stats_v(*tiers[ri], ri, v, y[blk])
            C[v]["F"][ri].append(f_r)
            C[v]["EX"][ri].append(er - ef)
        C[v]["half"].append(hp)


def cal_iid(blocks, halves, r, rq):
    """One grid state per block (r5 stream order)."""
    C = empty_cal()
    for bi, blk in enumerate(blocks):
        ber = float(r.choice(BER_GRID))
        tiers = [(tx_bits(blk, KFP[code], repe, ber, r),
                  tx_bits(blk, KQ[code], repe, ber, rq))
                 for code, rho, repe in RHOS]
        add_record(C, tiers, blk, halves[bi])
    return finish_cal(C)


# clustered grid: r1 stream order (fp and ranking-variant bits interleaved)
CAL = empty_cal()
rcal = np.random.default_rng(1000 + seed)
for bi, blk in enumerate(cal_blocks):
    for ber in BER_GRID:
        tiers = []
        for code, rho, repe in RHOS:
            Bfp = tx_bits(blk, KFP[code], repe, ber, rcal)
            Bq = tx_bits(blk, KQ[code], repe, ber, rcal)
            tiers.append((Bfp, Bq))
        add_record(CAL, tiers, blk, cal_half[bi])
CAL = finish_cal(CAL)
CALI = cal_iid(cal_blocks, cal_half, np.random.default_rng(7000 + seed),
               np.random.default_rng(7100 + seed))
print(f"calibration done ({time.time()-t0:.0f}s)", flush=True)


def make_mond(C, nbins, delta, vac):
    """Split-calibration Mondrian table for one source variant."""
    edges, qs, ns = [], [], []
    HF = C["half"]
    for ri in range(4):
        f0 = C["F"][ri][:, 0]; ex_all = C["EX"][ri]
        if nbins == 1:
            e = np.array([-np.inf, np.inf]); bmask = np.ones(len(f0), bool)
        else:
            e = np.quantile(f0[HF == 0], np.linspace(0, 1, nbins + 1))
            e[0], e[-1] = -np.inf, np.inf
            bmask = HF == 1
        row = []
        for b_ in range(nbins):
            m = bmask & (f0 > e[b_]) & (f0 <= e[b_ + 1])
            ex = np.sort(ex_all[m]); nb = len(ex)
            j = min(nb - 1, int(np.ceil((1 - delta) * (nb + 1))) - 1)
            bad = (nb == 0) or (vac and nb < int(np.ceil(1.0 / delta)) - 1)
            row.append(np.inf if bad else float(ex[j]))
            ns.append(nb)
        edges.append(e); qs.append(row)
    return {"edges": edges, "qs": qs, "nbins": nbins, "ns": ns}


def ub(Bd, ri, f0):
    b_ = int(np.searchsorted(Bd["edges"][ri], f0, side="left")) - 1
    return Bd["qs"][ri][min(max(b_, 0), Bd["nbins"] - 1)]


DSV = 0.15 / R_TIERS
CONS = {  # name: (source, nbins, delta, vacancy rule)
    "cl8_15": ("cl", 8, 0.15, False), "cl8_sv": ("cl", 8, DSV, False),
    "cl4_15": ("cl", 4, 0.15, True), "cl4_sv": ("cl", 4, DSV, True),
    "cl4_05": ("cl", 4, 0.05, True),
    "iid4_15": ("iid", 4, 0.15, True), "iid2_05": ("iid", 2, 0.05, True),
    "iidg_15": ("iid", 1, 0.15, True), "iid2_sv": ("iid", 2, DSV, True),
}


def bounds_for(cal_v, CL, II, names=None):
    return {nm: make_mond((CL if src == "cl" else II)[cal_v], nb, dl, vac)
            for nm, (src, nb, dl, vac) in CONS.items()
            if (names is None or nm in names)}


BND = {v: bounds_for(v, CAL, CALI) for v in VARIANTS}


def jb(Bd):
    return {"edges": [[float(x) for x in e] for e in Bd["edges"]],
            "qs": Bd["qs"], "ns": Bd["ns"]}


out = {"seed": seed, "split": A.split, "prep": A.prep,
       "variants": VARIANTS, "d": int(d), "n": int(n),
       "bounds": {v: {nm: jb(Bd) for nm, Bd in BND[v].items()}
                  for v in VARIANTS}}

# ------------------------------------------------------------- mission
T = len(te_blocks)
seg = T // 5
dg_path = np.concatenate([
    np.full(seg, 100.0), np.linspace(100.0, 1000.0, seg),
    np.full(seg, 1000.0), np.linspace(1000.0, 150.0, seg),
    np.full(T - 4*seg, 150.0)])
ber_path = np.array([ch.ber_bpsk_rician(ch.snr_db(60.0, g, "suburban"),
                     ch.k_factor_db(ch.elevation_deg(60.0, g)))
                     for g in dg_path])
FADE = ber_path > 0.20
out["meta"] = {"n_cal_blocks": len(cal_blocks), "n_te_blocks": T,
               "n_train_windows": int(len(tr)),
               "ber_path": [float(x) for x in ber_path],
               "snr_db": [float(ch.snr_db(60.0, g, "suburban"))
                          for g in (100.0, 150.0, 1000.0)]}
if A.split != "window":
    out["meta"].update({"n_tr_recs": len(tr_recs), "n_cal_recs": len(cal_recs),
                        "n_te_recs": len(te_recs),
                        "n_groups": [len(tr_g), len(cal_g), len(te_g)],
                        "te_brecs": [str(r_) for r_ in te_brecs]})

EREF = {v: np.zeros(T) for v in VARIANTS}
for t_, blk in enumerate(te_blocks):
    ber = float(ber_path[t_])
    Bf = tx_bits(blk, KFP["rho1.0"], 3, ber,
                 np.random.default_rng(int(ber*1e4) + 11))
    Bq = tx_bits(blk, KQ["rho1.0"], 3, ber,
                 np.random.default_rng(int(ber*1e4) + 12))
    for v in VARIANTS:
        EREF[v][t_] = stats_v(Bf, Bq, FULL, v, y[blk])[1]


def r5(x):
    return [round(float(a), 5) for a in np.asarray(x).ravel()]


# ---- A: fixed-tier raw data, mission path (r5 stream) and iid grid ----
FT = {"mission": {v: {"F": np.zeros((T, 3, 4)), "EX": np.zeros((T, 3))}
                  for v in VARIANTS},
      "grid": {v: {"F": np.zeros((T, 3, 4)), "EX": np.zeros((T, 3))}
               for v in VARIANTS}}
rft = np.random.default_rng([seed, 77]); rfq = np.random.default_rng([seed, 78])
rg = np.random.default_rng([seed, 55]); rgq = np.random.default_rng([seed, 56])
for t_, blk in enumerate(te_blocks):
    ber = float(ber_path[t_])
    for ri in range(3):
        code, rho, repe = RHOS[ri]
        Bf = tx_bits(blk, KFP[code], repe, ber, rft)
        Bq = tx_bits(blk, KQ[code], repe, ber, rfq)
        for v in VARIANTS:
            f, e = stats_v(Bf, Bq, ri, v, y[blk])
            FT["mission"][v]["F"][t_, ri] = f
            FT["mission"][v]["EX"][t_, ri] = e - EREF[v][t_]
    berg = float(rg.choice(BER_GRID))
    tiers = [(tx_bits(blk, KFP[code], repe, berg, rg),
              tx_bits(blk, KQ[code], repe, berg, rgq))
             for code, rho, repe in RHOS]
    for v in VARIANTS:
        ef = stats_v(*tiers[FULL], FULL, v, y[blk])[1]
        for ri in range(3):
            f, e = stats_v(*tiers[ri], ri, v, y[blk])
            FT["grid"][v]["F"][t_, ri] = f
            FT["grid"][v]["EX"][t_, ri] = e - ef
out["fixedtier"] = {tm: {v: {"H": r5(FT[tm][v]["F"][:, :, 0]),
                             "EX": r5(FT[tm][v]["EX"])}
                         for v in VARIANTS} for tm in FT}
print(f"fixed-tier done ({time.time()-t0:.0f}s)", flush=True)

# ---- Table I loop, original stream and cumulative accounting ----
R1_PI = {"cl8_15": 3, "cl8_sv": 5}
out["loop_orig"] = {}
for vi, v in enumerate(VARIANTS):
    modes = ["shipped"] if v == "fp32" else ["shipped", "recal"]
    for mi, mode in enumerate(modes):
        cal_v = "fp32" if mode == "shipped" else v
        for pol, pi in R1_PI.items():
            Bd = BND[cal_v][pol]
            rmis = np.random.default_rng([seed, vi, mi, pi, 3])
            tot = 0; errs = []; viol = []; deliv = []; prev = 0
            for t_, blk in enumerate(te_blocks):
                ber = float(ber_path[t_])
                start = max(prev - 1, 0); spent = 0
                for i in range(4)[start:]:
                    code, rho, repe = RHOS[i]
                    Bf = tx_bits(blk, KFP[code], repe, ber, rmis)
                    Bq = tx_bits(blk, KQ[code], repe, ber, rmis)
                    f_i, e_i = stats_v(Bf, Bq, i, v, y[blk])
                    spent += LADDER_BITS[i]
                    if ub(Bd, i, f_i[0]) <= EPS or i == FULL:
                        prev = i; break
                tot += spent; errs.append(e_i); deliv.append(i)
                viol.append(int(e_i > EREF[v][t_] + EPS))
            errs = np.array(errs)
            out["loop_orig"][f"{v}/{mode}/{pol}"] = {
                "payload": tot / T / LADDER_BITS[FULL],
                "err": float(errs.mean()),
                "err_fade": float(errs[FADE].mean()),
                "viol": viol, "deliv": deliv}
print(f"original loop done ({time.time()-t0:.0f}s)", flush=True)

# ---- D/E/G: shared-noise tier data, lookup loops ----
INC = {v: {"F": np.zeros((T, 4, 4)), "ERR": np.zeros((T, 4))}
       for v in VARIANTS}
rinc = np.random.default_rng([seed, 91])
for t_, blk in enumerate(te_blocks):
    ber = float(ber_path[t_])
    bits = (Xn[blk] > 0).astype(np.uint8)
    N = (rinc.random((3,) + bits.shape) < ber).astype(np.uint8)
    copy1 = bits ^ N[0]
    maj = ((copy1.astype(np.int16) + (bits ^ N[1]) + (bits ^ N[2])) * 2
           > 3).astype(np.uint8)
    for ri in range(4):
        code = RHOS[ri][0]
        src = maj if ri == FULL else copy1
        Bf = src[:, np.where(KFP[code])[0]]
        Bq = src[:, np.where(KQ[code])[0]]
        for v in VARIANTS:
            f, e = stats_v(Bf, Bq, ri, v, y[blk])
            INC[v]["F"][t_, ri] = f; INC[v]["ERR"][t_, ri] = e


def run_lookup(acc, v, eps, keep_arrays):
    """acc[t,i]: tier i accepted. Warm start one below last delivery."""
    cum = 0; inc = 0; prev = 0; deliv = np.zeros(T, int)
    for t_ in range(T):
        start = max(prev - 1, 0)
        for i in range(start, 4):
            cum += LADDER_BITS[i]
            if acc[t_, i] or i == FULL:
                break
        prev = i; deliv[t_] = i; inc += LADDER_BITS[i]
    err = INC[v]["ERR"][np.arange(T), deliv]
    viol = (err > EREF[v] + eps).astype(int)
    r_ = {"payload_cum": cum / T / LADDER_BITS[FULL],
          "payload_inc": inc / T / LADDER_BITS[FULL],
          "err": float(err.mean()), "err_fade": float(err[FADE].mean()),
          "viol_rate": float(viol.mean()),
          "top_rate": float((deliv == FULL).mean()),
          "tier_hist": [float((deliv == i).mean()) for i in range(4)]}
    if keep_arrays:
        r_["viol"] = viol.tolist(); r_["deliv"] = deliv.tolist()
    return r_


out["loop_lookup"] = {}; out["conf"] = {}; out["fixed_full"] = {}
for v in VARIANTS:
    e3 = INC[v]["ERR"][:, 3]
    out["fixed_full"][v] = {"err": float(e3.mean()),
                            "err_fade": float(e3[FADE].mean()),
                            "err_ref": float(EREF[v].mean())}
    for t_i, e_t in enumerate(INC[v]["ERR"].mean(0)):
        out["fixed_full"][v][f"tier{t_i}_err"] = float(e_t)
    modes = ["shipped"] if v == "fp32" else ["shipped", "recal"]
    for mode in modes:
        cal_v = "fp32" if mode == "shipped" else v
        for pol, Bd in BND[cal_v].items():
            U = np.array([[ub(Bd, i, INC[v]["F"][t_, i, 0])
                           for i in range(4)] for t_ in range(T)])
            for eps in EPSS:
                out["loop_lookup"][f"{v}/{mode}/{pol}/{eps}"] = run_lookup(
                    U <= eps, v, eps, eps == EPS)
        # confidence-threshold policy; tau tuned on the calibration grid
        tune = {}
        for eps in EPSS:
            cf = np.concatenate([CAL[cal_v]["F"][ri][:, 3] for ri in range(3)])
            ex = np.concatenate([CAL[cal_v]["EX"][ri] for ri in range(3)])
            pick = None
            for tau in TAUS:
                m = cf >= tau
                if m.sum() >= 20 and (ex[m] > eps).mean() <= 0.15:
                    pick = tau; break
            tune[str(eps)] = pick
        sweep = {}
        for eps in EPSS:
            sweep[str(eps)] = [run_lookup(INC[v]["F"][:, :, 3] >= tau, v,
                                          eps, False) for tau in TAUS]
        out["conf"][f"{v}/{mode}"] = {"tau_tuned": tune, "sweep": sweep}
out["taus"] = TAUS
print(f"lookup loops done ({time.time()-t0:.0f}s)", flush=True)

# ---- I: label-free witnesses on the calibration stream ----
FSD = {ri: CAL["fp32"]["F"][ri][:, :3].std(0) + 1e-9 for ri in range(4)}


def knn_fp(ri, f, delta=0.15, k=60):
    Dd = np.linalg.norm((CAL["fp32"]["F"][ri][:, :3] - f[:3]) / FSD[ri],
                        axis=1)
    nn = np.argsort(Dd)[:k]
    ex = np.sort(CAL["fp32"]["EX"][ri][nn])
    return float(ex[min(k - 1, int(np.ceil((1 - delta) * (k + 1))) - 1)])


NW = 400
S_FP = {ri: np.array([knn_fp(ri, f) for f in CAL["fp32"]["F"][ri][:NW]])
        for ri in range(4)}
Bship = BND["fp32"]["cl8_15"]
out["witness"] = {}
for v in VARIANTS[1:]:
    w = {k_: [] for k_ in ("knn", "mond", "ent", "ks", "acc_shift",
                           "dec_agree", "acc_fp", "acc_dep")}
    for ri in range(4):
        Ff = CAL["fp32"]["F"][ri]; Fv = CAL[v]["F"][ri]
        s_v = np.array([knn_fp(ri, f) for f in Fv[:NW]])
        w["knn"].append(spearman(S_FP[ri], s_v))
        m_f = np.array([ub(Bship, ri, h) for h in Ff[:, 0]])
        m_v = np.array([ub(Bship, ri, h) for h in Fv[:, 0]])
        fin = np.isfinite(m_f) & np.isfinite(m_v)
        w["mond"].append(spearman(m_f[fin], m_v[fin]))
        w["ent"].append(spearman(Ff[:, 0], Fv[:, 0]))
        w["ks"].append(ks_stat(Ff[:, 0], Fv[:, 0]))
        a_f = m_f <= EPS; a_v = m_v <= EPS
        w["acc_fp"].append(float(a_f.mean()))
        w["acc_dep"].append(float(a_v.mean()))
        w["acc_shift"].append(float(a_v.mean() - a_f.mean()))
        w["dec_agree"].append(float((a_f == a_v).mean()))
    out["witness"][v] = w
print(f"witnesses done ({time.time()-t0:.0f}s)", flush=True)

# ---- B: calibration-resampled fixed-tier audit ----
RCONS = ["iid4_15", "iid2_05", "iidg_15"]
DEL = {"iid4_15": 0.15, "iid2_05": 0.05, "iidg_15": 0.15}
rs_out = []
for rep in range(A.nrep):
    rr = np.random.default_rng([seed, 300, rep])
    rq = np.random.default_rng([seed, 301, rep])
    if A.split == "window":
        hp = rr.permutation(held)
        cb = blocks_of(hp[:len(calb)])[:220]
        tb = blocks_of(hp[len(calb):])
        hv = np.array([0 if i < len(cb) // 2 else 1 for i in range(len(cb))])
        n_te_recs = None
    else:
        c_g, t_g = [], []
        for s_ in sorted(FAMREC):
            pool, ncal = FAMREC[s_]
            pool = list(pool); rr.shuffle(pool)
            c_g += pool[:ncal]; t_g += pool[ncal:]
        c_r, t_r = streams(c_g), streams(t_g)
        cb, cbr = rec_blocks(c_r)
        tb, _ = rec_blocks(t_r)
        hv = half_by_recs(c_r, cbr, rr)
        n_te_recs = len(t_r)
    CI = cal_iid(cb, hv, rr, rq)
    Tn = len(tb)
    sg = Tn // 5
    dgp = np.concatenate([
        np.full(sg, 100.0), np.linspace(100.0, 1000.0, sg),
        np.full(sg, 1000.0), np.linspace(1000.0, 150.0, sg),
        np.full(Tn - 4*sg, 150.0)])
    bp = np.array([ch.ber_bpsk_rician(ch.snr_db(60.0, g, "suburban"),
                   ch.k_factor_db(ch.elevation_deg(60.0, g))) for g in dgp])
    TD = {tm: {v: {"H": np.zeros((Tn, 3)), "EX": np.zeros((Tn, 3))}
               for v in VARIANTS} for tm in ("grid", "mission")}
    for t_, blk in enumerate(tb):
        for tm in ("grid", "mission"):
            ber = float(rr.choice(BER_GRID)) if tm == "grid" else float(bp[t_])
            tiers = [(tx_bits(blk, KFP[code], repe, ber, rr),
                      tx_bits(blk, KQ[code], repe, ber, rq))
                     for code, rho, repe in RHOS]
            for v in VARIANTS:
                ef = stats_v(*tiers[FULL], FULL, v, y[blk])[1]
                for ri in range(3):
                    f, e = stats_v(*tiers[ri], ri, v, y[blk])
                    TD[tm][v]["H"][t_, ri] = f[0]
                    TD[tm][v]["EX"][t_, ri] = e - ef
    rec = {"n_te": Tn, "n_cal": len(cb), "n_te_recs": n_te_recs, "mis": {}}
    Bfp = bounds_for("fp32", None, CI, RCONS)
    for v in VARIANTS:
        Bown = Bfp if v == "fp32" else bounds_for(v, None, CI, RCONS)
        for mode, BB in (("shipped", Bfp), ("recal", Bown)):
            if v == "fp32" and mode == "recal":
                continue
            for nm in RCONS:
                for tm in ("grid", "mission"):
                    rec["mis"][f"{v}/{mode}/{nm}/{tm}"] = [
                        float(np.mean([TD[tm][v]["EX"][t_, ri]
                                       > ub(BB[nm], ri, TD[tm][v]["H"][t_, ri])
                                       for t_ in range(Tn)]))
                        for ri in range(3)]
    rs_out.append(rec)
    if rep % 5 == 0:
        print(f"  resample {rep} ({time.time()-t0:.0f}s)", flush=True)
out["resample"] = rs_out
out["runtime_s"] = round(time.time() - t0, 1)
json.dump(out, open(A.out, "w"))
print(f"WROTE {A.out} ({time.time()-t0:.0f}s)", flush=True)
