"""Aggregate r7 per-seed outputs into the camera-ready numbers.

Usage: r7_agg.py DIR TAG SPLIT PREP [nseeds]   -> prints tables, writes
       DIR/agg_<TAG>_<SPLIT>_<PREP>_n<k>.json
"""
import glob
import json
import math
import os
import sys

import numpy as np

DIR, TAG, SPLIT, PREP = sys.argv[1:5]
NS = int(sys.argv[5]) if len(sys.argv) > 5 else None
files = sorted(glob.glob(f"{DIR}/{TAG}_{SPLIT}_{PREP}_s*.json"),
               key=lambda f: int(f.split("_s")[-1][:-5]))
if NS:
    files = files[:NS]
RUNS = [json.load(open(f)) for f in files]
V = RUNS[0]["variants"]
print(f"== {TAG} {SPLIT} {PREP}: {len(RUNS)} seeds "
      f"{[r['seed'] for r in RUNS]}")
rb = np.random.default_rng(2027)
BOOT = 2000
OUT = {"n_seeds": len(RUNS), "seeds": [r["seed"] for r in RUNS]}


def ms(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def viol_ind(run, v, src, con, tm):
    """(T,3) 0/1 indicators: excess above the bound of source `src`."""
    T = run["meta"]["n_te_blocks"]
    B = run["bounds"][src][con]
    H = np.array(run["fixedtier"][tm][v]["H"]).reshape(T, 3)
    EX = np.array(run["fixedtier"][tm][v]["EX"]).reshape(T, 3)
    # block errors are multiples of 1/64; undo the 5-decimal storage
    # rounding so ties with the bound are not counted as violations
    EX = np.round(EX * 64.0) / 64.0
    ind = np.zeros((T, 3)); bins = np.zeros((T, 3), int)
    ubv = np.zeros((T, 3))
    for ri in range(3):
        e = np.array(B["edges"][ri], float); q = np.array(B["qs"][ri], float)
        b = np.clip(np.searchsorted(e, H[:, ri], side="left") - 1, 0,
                    len(q) - 1)
        ind[:, ri] = EX[:, ri] > q[b]; bins[:, ri] = b; ubv[:, ri] = q[b]
    return ind, bins, EX, ubv


def groups(run):
    """Bootstrap unit: test blocks (window) or test streams."""
    T = run["meta"]["n_te_blocks"]
    br = run["meta"].get("te_brecs")
    if br is None:
        return [np.array([i]) for i in range(T)]
    br = np.array(br)
    return [np.where(br == r)[0] for r in sorted(set(br))]


def boot(per_seed_arrays, per_seed_groups):
    """CI of the seed-mean rate, resampling units within each seed."""
    means = np.zeros(BOOT)
    for a, g in zip(per_seed_arrays, per_seed_groups):
        pick = rb.integers(0, len(g), size=(BOOT, len(g)))
        sums = np.array([a[idx].sum() for idx in g], float)
        cnts = np.array([len(idx) for idx in g], float)
        means += sums[pick].sum(1) / cnts[pick].sum(1)
    means /= len(per_seed_arrays)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


DEL = {"iid4_15": 0.15, "iid2_05": 0.05, "iidg_15": 0.15, "cl4_05": 0.05,
       "cl4_15": 0.15, "cl8_15": 0.15}
G = [groups(r) for r in RUNS]

# ---------------- A: fixed-tier audit, main split ----------------
print("\n## A fixed-tier miscoverage (main split; mean [CI]; n seeds>delta;"
      " paired diff vs fp32 [CI])")
OUT["fixedtier"] = {}
for con in ("iid4_15", "iid2_05", "cl4_05"):
    for tm in ("mission", "grid"):
        print(f"-- {con} delta={DEL[con]} test={tm}")
        base = [viol_ind(r, "fp32", "fp32", con, tm)[0] for r in RUNS]
        for v in V:
            for mode in (("shipped",) if v == "fp32" else ("shipped", "recal")):
                src = "fp32" if mode == "shipped" else v
                ind = [viol_ind(r, v, src, con, tm)[0] for r in RUNS]
                cells = []
                for ri in range(3):
                    a = [x[:, ri] for x in ind]
                    rate = [float(x.mean()) for x in a]
                    d_ = [x[:, ri] - b_[:, ri] for x, b_ in zip(ind, base)]
                    cell = {"mean": float(np.mean(rate)),
                            "std": ms(rate)[1], "per_seed": rate,
                            "ci": boot(a, G),
                            "n_gt": int(sum(x > DEL[con] for x in rate)),
                            "diff": float(np.mean([x.mean() for x in d_])),
                            "diff_ci": boot(d_, G),
                            "n_diff_pos": int(sum(x.mean() > 0 for x in d_))}
                    OUT["fixedtier"][f"{v}/{mode}/{con}/{tm}/r{ri}"] = cell
                    cells.append("%.3f[%.3f,%.3f] n>%d d%+.3f[%+.3f,%+.3f]" % (
                        cell["mean"], *cell["ci"], cell["n_gt"],
                        cell["diff"], *cell["diff_ci"]))
                print(f"{v:14s} {mode:7s} | " + " | ".join(cells))

# ---------------- B: calibration-resampled ----------------
print("\n## B calibration-resampled (mean over seeds x reps; seed-level"
      " 95% t CI; frac draws>delta; paired diff vs fp32)")
OUT["resample"] = {}
tq = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 10: 2.262, 20: 2.093}


def tci(seed_means):
    k = len(seed_means); m, s = ms(seed_means)
    t = tq.get(k, 2.0)
    return [m - t * s / math.sqrt(k), m + t * s / math.sqrt(k)]


keys = list(RUNS[0]["resample"][0]["mis"].keys()) if RUNS[0]["resample"] else []
for con in ("iid4_15", "iid2_05"):
    for tm in ("grid", "mission"):
        print(f"-- {con} delta={DEL[con]} test={tm}")
        for v in V:
            for mode in (("shipped",) if v == "fp32" else ("shipped", "recal")):
                k_ = f"{v}/{mode}/{con}/{tm}"
                if k_ not in keys:
                    continue
                arr = np.array([[rep["mis"][k_] for rep in r["resample"]]
                                for r in RUNS])          # seeds, reps, 3
                fp = np.array([[rep["mis"][f"fp32/shipped/{con}/{tm}"]
                                for rep in r["resample"]] for r in RUNS])
                cells = []
                for ri in range(3):
                    sm = arr[:, :, ri].mean(1)
                    dm = (arr[:, :, ri] - fp[:, :, ri]).mean(1)
                    cell = {"mean": float(sm.mean()), "ci": tci(sm),
                            "frac_gt": float((arr[:, :, ri] > DEL[con]).mean()),
                            "diff": float(dm.mean()), "diff_ci": tci(dm),
                            "n_seed_diff_pos": int((dm > 0).sum())}
                    OUT["resample"][f"{k_}/r{ri}"] = cell
                    cells.append("%.3f[%.3f,%.3f] f>%.2f d%+.3f[%+.3f,%+.3f]" % (
                        cell["mean"], *cell["ci"], cell["frac_gt"],
                        cell["diff"], *cell["diff_ci"]))
                print(f"{v:14s} {mode:7s} | " + " | ".join(cells))
if RUNS[0]["resample"]:
    OUT["resample_meta"] = {
        "n_te": ms([rep["n_te"] for r in RUNS for rep in r["resample"]])[0],
        "n_cal": ms([rep["n_cal"] for r in RUNS for rep in r["resample"]])[0],
        "n_draws": sum(len(r["resample"]) for r in RUNS)}

# ---------------- loops ----------------
print("\n## Table I loop (original stream, cumulative payload)")
OUT["loop_orig"] = {}
for k_ in RUNS[0]["loop_orig"]:
    pay = [r["loop_orig"][k_]["payload"] for r in RUNS]
    vio = [float(np.mean(r["loop_orig"][k_]["viol"])) for r in RUNS]
    top = [float(np.mean(np.array(r["loop_orig"][k_]["deliv"]) == 3))
           for r in RUNS]
    err = [r["loop_orig"][k_]["err"] for r in RUNS]
    OUT["loop_orig"][k_] = {"payload": ms(pay), "viol": ms(vio),
                            "viol_per_seed": vio, "top": ms(top),
                            "err": ms(err),
                            "viol_ci": boot([np.array(r["loop_orig"][k_]["viol"], float) for r in RUNS], G)}
    print("%-28s pay %.3f+-%.3f viol %.3f+-%.3f top %.3f err %.3f" % (
        k_, *ms(pay), *ms(vio), ms(top)[0], ms(err)[0]))

print("\n## lookup loops eps=0.1 (shared noise): cumulative vs incremental")
OUT["loop_lookup"] = {}
for k_ in RUNS[0]["loop_lookup"]:
    rec = {}
    for f in ("payload_cum", "payload_inc", "err", "viol_rate", "top_rate",
              "err_fade"):
        rec[f] = ms([r["loop_lookup"][k_][f] for r in RUNS])
    rec["viol_per_seed"] = [r["loop_lookup"][k_]["viol_rate"] for r in RUNS]
    OUT["loop_lookup"][k_] = rec
    if k_.endswith("/0.1") and k_.split("/")[2] in ("cl8_15", "cl8_sv",
                                                    "iid4_15", "iid2_sv"):
        print("%-30s cum %.3f inc %.3f viol %.3f+-%.3f top %.3f err %.3f" % (
            k_, rec["payload_cum"][0], rec["payload_inc"][0],
            *rec["viol_rate"], rec["top_rate"][0], rec["err"][0]))

print("\n## fixed full rate / per-tier task error")
OUT["fixed_full"] = {}
for v in V:
    OUT["fixed_full"][v] = {f: ms([r["fixed_full"][v][f] for r in RUNS])
                            for f in RUNS[0]["fixed_full"][v]}
    print(f"{v:14s} " + " ".join("%s %.3f" % (f, x[0])
                                 for f, x in OUT["fixed_full"][v].items()))

# ---------------- witnesses ----------------
print("\n## witnesses (cheap tiers; mean+-std over seeds)")
OUT["witness"] = {}
for v in V[1:]:
    W = [r["witness"][v] for r in RUNS]
    rec = {
        "knn_min3": ms([min(w["knn"][:3]) for w in W]),
        "knn_min4": ms([min(w["knn"]) for w in W]),
        "mond_min3": ms([min(w["mond"][:3]) for w in W]),
        "ent_min3": ms([min(w["ent"][:3]) for w in W]),
        "ks_max3": ms([max(w["ks"][:3]) for w in W]),
        "acc_shift_max3": ms([max(w["acc_shift"][:3]) for w in W]),
        "acc_shift_absmax3": ms([max(abs(x) for x in w["acc_shift"][:3])
                                 for w in W]),
        "dec_agree_min3": ms([min(w["dec_agree"][:3]) for w in W]),
        "knn_min3_per_seed": [min(w["knn"][:3]) for w in W],
        "acc_shift_max3_per_seed": [max(w["acc_shift"][:3]) for w in W],
        "ks_max3_per_seed": [max(w["ks"][:3]) for w in W],
    }
    OUT["witness"][v] = rec
    print("%-14s knn %.2f+-%.2f mond %.2f+-%.2f ent %.2f+-%.2f ks %.2f+-%.2f"
          " accshift %+.2f+-%.2f agree %.2f+-%.2f" % (
              v, *rec["knn_min3"], *rec["mond_min3"], *rec["ent_min3"],
              *rec["ks_max3"], *rec["acc_shift_max3"], *rec["dec_agree_min3"]))

# ---------------- confidence baseline ----------------
print("\n## confidence-threshold policy vs certified (eps=0.1, incremental)")
OUT["conf"] = {}
taus = RUNS[0]["taus"]
for v in V:
    for mode in (("shipped",) if v == "fp32" else ("shipped", "recal")):
        k_ = f"{v}/{mode}"
        sw = np.array([[[c[f] for f in ("payload_inc", "payload_cum", "err",
                                        "viol_rate")]
                        for c in r["conf"][k_]["sweep"]["0.1"]] for r in RUNS])
        mean_sw = sw.mean(0)                       # taus, 4
        tuned = []
        for r in RUNS:
            tau = r["conf"][k_]["tau_tuned"]["0.1"]
            if tau is None:
                tuned.append([1.0, 1.0, np.nan, 0.0]); continue
            c = r["conf"][k_]["sweep"]["0.1"][taus.index(tau)]
            tuned.append([c["payload_inc"], c["payload_cum"], c["err"],
                          c["viol_rate"]])
        tuned = np.array(tuned)
        cert = OUT["loop_lookup"][f"{v}/{mode}/cl8_15/0.1"]
        # payload of the confidence policy at the certified loop's error
        errs = mean_sw[:, 2]; order = np.argsort(errs)
        pay_match = float(np.interp(cert["err"][0], errs[order],
                                    mean_sw[order, 0]))
        vio_match = float(np.interp(cert["err"][0], errs[order],
                                    mean_sw[order, 3]))
        rec = {"tuned_payload_inc": ms(tuned[:, 0]),
               "tuned_payload_cum": ms(tuned[:, 1]),
               "tuned_err": [float(np.nanmean(tuned[:, 2])), 0.0],
               "tuned_viol": ms(tuned[:, 3]),
               "tuned_viol_per_seed": tuned[:, 3].tolist(),
               "tau_tuned": [r["conf"][k_]["tau_tuned"]["0.1"] for r in RUNS],
               "matched_err": cert["err"][0],
               "matched_payload_inc": pay_match, "matched_viol": vio_match,
               "cert_payload_inc": cert["payload_inc"][0],
               "cert_viol": cert["viol_rate"][0],
               "sweep_mean": mean_sw.tolist()}
        OUT["conf"][k_] = rec
        if v in ("fp32", "kd_T1", "bin", "kd_i2", "int4", "skd_T1a5"):
            print("%-20s tuned: inc %.3f viol %.3f+-%.3f err %.3f | at cert"
                  " err %.3f: conf inc %.3f viol %.3f vs cert inc %.3f viol"
                  " %.3f" % (k_, rec["tuned_payload_inc"][0],
                             *rec["tuned_viol"], rec["tuned_err"][0],
                             cert["err"][0], pay_match, vio_match,
                             cert["payload_inc"][0], cert["viol_rate"][0]))

# ---------------- mechanism: per-bin table ----------------
print("\n## mechanism: per-bin occupancy / excess, iid4_15 fp32 bins")
OUT["mech"] = {}
for tm in ("grid", "mission"):
    for ri in (1, 2):
        for v in ("fp32", "kd_T1", "skd_T1a5", "kd_T2", "int4"):
            if v not in V:
                continue
            occ = np.zeros(4); exm = np.zeros(4); mis = np.zeros(4)
            cnt = np.zeros(4); q85 = np.zeros(4); ubm = np.zeros(4)
            allb, alle, alli = [], [], []
            for r in RUNS:
                ind, bins, EX, ubv = viol_ind(r, v, "fp32", "iid4_15", tm)
                allb.append(bins[:, ri]); alle.append(EX[:, ri])
                alli.append(ind[:, ri])
                for b in range(4):
                    m = bins[:, ri] == b
                    if m.any() and np.isfinite(ubv[m, ri]).all():
                        ubm[b] += ubv[m, ri][0] / len(RUNS)
            allb = np.concatenate(allb); alle = np.concatenate(alle)
            alli = np.concatenate(alli)
            for b in range(4):
                m = allb == b
                occ[b] = m.mean()
                if m.any():
                    exm[b] = alle[m].mean(); mis[b] = alli[m].mean()
                    q85[b] = np.quantile(alle[m], 0.85)
            OUT["mech"][f"{v}/{tm}/r{ri}"] = {
                "occ": occ.tolist(), "ex_mean": exm.tolist(),
                "ex_q85": q85.tolist(), "mis": mis.tolist(),
                "bound_mean": ubm.tolist()}
            print(f"{tm:7s} r{ri} {v:9s} occ " + " ".join("%.2f" % x for x in occ)
                  + " | q85 " + " ".join("%+.3f" % x for x in q85)
                  + " | mis " + " ".join("%.2f" % x for x in mis)
                  + " | bound " + " ".join("%.3f" % x for x in ubm))

# ---------------- labeled-holdout check ----------------
print("\n## labeled holdout: P(flag) of one-sided binomial test, alpha=.05,"
      " H0 miscoverage<=0.15 at rho=0.5 (iid4_15, grid test)")


def binom_crit(m, p0, alpha=0.05):
    from math import comb
    for c in range(m + 1):
        tail = sum(comb(m, j) * p0**j * (1 - p0)**(m - j)
                   for j in range(c, m + 1))
        if tail <= alpha:
            return c
    return m + 1


OUT["holdout"] = {}
for v in V:
    rec = {}
    for m_ in (20, 40, 80):
        crit = binom_crit(m_, 0.15)
        flags = []
        for r in RUNS:
            ind = viol_ind(r, v, "fp32", "iid4_15", "grid")[0][:, 1]
            for _ in range(400):
                pick = rb.choice(len(ind), size=min(m_, len(ind)),
                                 replace=False)
                flags.append(ind[pick].sum() >= crit)
        rec[str(m_)] = float(np.mean(flags))
    OUT["holdout"][v] = rec
    print(f"{v:14s} " + " ".join(f"m={k}: {x:.2f}" for k, x in rec.items()))

OUT["meta"] = {k: ms([r["meta"][k] for r in RUNS])
               for k in ("n_cal_blocks", "n_te_blocks", "n_train_windows")}
for k in ("n_tr_recs", "n_cal_recs", "n_te_recs"):
    if k in RUNS[0]["meta"]:
        OUT["meta"][k] = ms([r["meta"][k] for r in RUNS])
OUT["meta"]["snr_db_100_150_1000m"] = RUNS[0]["meta"]["snr_db"]
OUT["meta"]["ber_range"] = [min(RUNS[0]["meta"]["ber_path"]),
                            max(RUNS[0]["meta"]["ber_path"])]
OUT["meta"]["bin_ns"] = {c: [int(np.min(RUNS[0]["bounds"]["fp32"][c]["ns"])),
                             float(np.median(RUNS[0]["bounds"]["fp32"][c]["ns"]))]
                         for c in RUNS[0]["bounds"]["fp32"]}
print("\nmeta", json.dumps(OUT["meta"]))
p = os.path.join(DIR, f"agg_{TAG}_{SPLIT}_{PREP}_n{len(RUNS)}.json")
json.dump(OUT, open(p, "w"), indent=1)
print("WROTE", p)
