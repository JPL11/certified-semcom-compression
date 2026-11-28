"""On-device validation for the loopq INT8 heads (Jetson Orin Nano, CPU EP).

Usage on the Jetson (needs numpy + onnxruntime): copy the loopq_jetson/ directory over, then
    python3 loopq_jetson_run.py
Writes loopq_jetson_results.json: per (code, BER) agreement of real QDQ
INT8 kernels vs the shipped fp32 and numpy int8-sim references, plus
per-window latency for both model variants."""
import json
import os
import time

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(HERE, "bundle.npz"))
y = z["labels_y"]

def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra*rb).sum() / (np.sqrt((ra**2).sum()*(rb**2).sum()) + 1e-12))

res = {"device": "jetson-orin-nano", "ep": "CPUExecutionProvider",
       "ort": ort.__version__, "results": {}}
for code in ("rho0.25", "rho0.5", "rho1.0"):
    sess_fp = ort.InferenceSession(
        os.path.join(HERE, f"head_{code}_fp32.onnx"),
        providers=["CPUExecutionProvider"])
    sess_q8 = ort.InferenceSession(
        os.path.join(HERE, f"head_{code}_int8_qdq.onnx"),
        providers=["CPUExecutionProvider"])
    for ber in ("0.00", "0.15", "0.30"):
        Z = z[f"Z_{code}_ber{ber}"]
        ref_fp = z[f"ref_fp32_{code}_ber{ber}"]
        ref_i8 = z[f"ref_i8sim_{code}_ber{ber}"]
        out_fp = sess_fp.run(None, {"z": Z})[0]
        out_q8 = sess_q8.run(None, {"z": Z})[0]
        # latency: single-window, median of 300
        ts = []
        for i in range(300):
            zi = Z[i % len(Z)][None]
            t0 = time.perf_counter()
            sess_q8.run(None, {"z": zi})
            ts.append(time.perf_counter() - t0)
        r = {
            "fp32_max_abs_diff": float(np.abs(out_fp - ref_fp).max()),
            "qdq_vs_fp32_argmax_agree":
                float((out_q8.argmax(1) == ref_fp.argmax(1)).mean()),
            "qdq_vs_i8sim_argmax_agree":
                float((out_q8.argmax(1) == ref_i8.argmax(1)).mean()),
            "qdq_top_logit_spearman_vs_fp32":
                spearman(out_q8.max(1), ref_fp.max(1)),
            "err_fp32": float((out_fp.argmax(1) != y).mean()),
            "err_qdq": float((out_q8.argmax(1) != y).mean()),
            "err_i8sim_ref": float((ref_i8.argmax(1) != y).mean()),
            "latency_us_per_window_median": float(np.median(ts) * 1e6),
        }
        res["results"][f"{code}/ber{ber}"] = r
        print(code, ber, json.dumps({k: round(v, 5) for k, v in r.items()}),
              flush=True)
json.dump(res, open(os.path.join(HERE, "loopq_jetson_results.json"), "w"),
          indent=1)
print("JETSON RUN DONE", flush=True)
