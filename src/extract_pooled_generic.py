"""Rebuild the ICNC pooled feature set (X, fams, recs) from a feature directory, using the rules below:
  * one file per recording, F[n,101,d] (CLS + 100 patch tokens), win_valid[n]
  * X = mean over the 100 PATCH tokens of each valid window; the first NCAP windows per recording only
    (the e2 frame caches were capped at 1200 windows, so this keeps the window population identical)
  * family by name prefix: tumvieD/m3edD -> dead, tumvieH/m3edH -> hot, tumvieN/m3edN -> noise,
    tumvie* -> clean_tumvie, else -> clean_m3ed;  recs = recording name per window
  * the 39 recordings are the fixed ICNC list (16 m3ed day x {clean,D,H,N} + 3 m3ed night clean + 20 tumvie)
Usage: python extract_pooled_generic.py --feats <dir> --out <prefix>   -> <prefix>_pooled.npz, <prefix>_recs.npz
"""
import argparse
import os

import numpy as np

M3ED_DAY = ["falcon_outdoor_day_fast_flight_1", "falcon_outdoor_day_fast_flight_2",
            "falcon_outdoor_day_penno_parking_1", "falcon_outdoor_day_penno_parking_2"]
M3ED_NIGHT = ["falcon_outdoor_night_high_beams", "falcon_outdoor_night_penno_parking_1", "falcon_outdoor_night_penno_parking_2"]
TUMVIE = ["mocap-1d-trans", "mocap-3d-trans", "mocap-6dof", "mocap-desk", "mocap-desk2"]
NAMES = ([f"{p}_{s}" for p in ("m3ed", "m3edD", "m3edH", "m3edN") for s in M3ED_DAY]
         + [f"m3ed_{s}" for s in M3ED_NIGHT]
         + [f"{p}_{s}" for p in ("tumvie", "tumvieD", "tumvieH", "tumvieN") for s in TUMVIE])
NCAP = 1200


def fam_of(name):
    if name.startswith(("tumvieD", "m3edD")):
        return "dead"
    if name.startswith(("tumvieH", "m3edH")):
        return "hot"
    if name.startswith(("tumvieN", "m3edN")):
        return "noise"
    return "clean_tumvie" if name.startswith("tumvie") else "clean_m3ed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ncap", type=int, default=NCAP)
    a = ap.parse_args()
    X, fams, recs = [], [], []
    for name in sorted(NAMES):                                   # sorted-glob order, as in loop10
        z = np.load(os.path.join(a.feats, f"{name}.npz"))
        F = z["F"][:a.ncap]; v = z["win_valid"][:a.ncap].astype(bool)
        Xr = F[v][:, 1:, :].astype(np.float32).mean(1)            # patch tokens only
        X.append(Xr); fams += [fam_of(name)] * int(v.sum()); recs += [name] * int(v.sum())
        print(f"{name:42s} fam {fam_of(name):13s} windows {int(v.sum()):5d} d {Xr.shape[1]}", flush=True)
    X = np.concatenate(X); fams = np.array(fams); recs = np.array(recs)
    np.savez_compressed(f"{a.out}_pooled.npz", X=X, fams=fams)
    np.savez_compressed(f"{a.out}_recs.npz", recs=recs)
    print("TOTAL", X.shape, {f: int((fams == f).sum()) for f in sorted(set(fams))}, "recordings", len(set(recs)))


if __name__ == "__main__":
    main()
