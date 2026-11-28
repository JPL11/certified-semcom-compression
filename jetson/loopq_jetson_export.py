"""Export the loopq per-rate heads for real-kernel INT8 validation on the
Jetson Orin Nano.

Rebuilds the loopq seed-0 fp32 heads deterministically, then writes to
$LOOPQ_OUT (default ./loopq_jetson/):
  head_<code>_fp32.onnx      MatMul+Add over the reconstructed feature vec
  head_<code>_int8_qdq.onnx  ORT static QDQ (per-tensor, MinMax) calibrated
                             on the clean-train reference
  bundle.npz                 test features at BER {0, 0.15, 0.30} (rho1.0),
                             labels, numpy fp32 + int8-sim reference logits
Needs numpy, onnx and onnxruntime."""
import glob
import json
import os

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, \
    QuantType, quantize_static

OUT = os.environ.get("LOOPQ_OUT", "loopq_jetson")
os.makedirs(OUT, exist_ok=True)
# Per-recording token files (F[n,101,d], win_valid[n]); see data/README.md.
FE = os.environ.get("EVJEPA_FEATS", "data/evjepa_feats")
SEED = 0

X0, fams = [], []
for f in sorted(glob.glob(f"{FE}/*.npz")):
    name = os.path.basename(f)[:-4]
    z = np.load(f)
    F = z["F"][:, 1:, :].astype(np.float32)
    v = z["win_valid"].astype(bool)
    X0.append(F[v].mean(1))
    if name.startswith(("tumvieD", "m3edD")): fam = "dead"
    elif name.startswith(("tumvieH", "m3edH")): fam = "hot"
    elif name.startswith(("tumvieN", "m3edN")): fam = "noise"
    elif name.startswith("tumvie"): fam = "clean_tumvie"
    else: fam = "clean_m3ed"
    fams += [fam] * int(v.sum())
X0 = np.concatenate(X0); fams = np.array(fams)
labels = sorted(set(fams)); y = np.array([labels.index(l) for l in fams])
n, d = X0.shape
clean = np.char.startswith(fams.astype(str), "clean")
mu = X0[clean].mean(0); sd = X0[clean].std(0) + 1e-6
Xn = (X0 - mu) / sd
K = len(labels)

rng = np.random.default_rng(SEED)
perm = rng.permutation(n)
tr, te = perm[:int(.5*n)], perm[int(.75*n):]

imp = np.abs(Xn[tr]).mean(0)
CODES = {}
for rho in (0.25, 0.5, 1.0):
    keep = imp >= np.quantile(imp, 1 - rho)
    CODES[f"rho{rho}"] = (keep, np.abs(Xn[:, keep]).mean(0))

def transmit(idx, code, ber, r):
    keep, scale = CODES[code]
    B = (Xn[np.ix_(idx, np.where(keep)[0])] > 0).astype(np.uint8)
    Br = B ^ (r.random(B.shape) < ber).astype(np.uint8)
    Z = np.zeros((len(idx), d), np.float32)
    Z[:, keep] = (Br * 2.0 - 1.0) * scale
    return Z

def softmax(logits):
    logits = logits - logits.max(1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(1, keepdims=True)

def train_probe(Z, yt, epochs=300, lr=0.5):
    W = np.zeros((Z.shape[1], K)); b = np.zeros(K)
    for _ in range(epochs):
        p = softmax(Z @ W + b)
        p[np.arange(len(yt)), yt] -= 1
        W -= lr * Z.T @ p / len(yt); b -= lr * p.mean(0) * K
    return W, b

def q_int8(W):
    s = np.abs(W).max() / 127.0
    return np.clip(np.round(W / s), -127, 127) * s

def export_linear(W, b, path):
    Wt = helper.make_tensor("W", TensorProto.FLOAT, list(W.shape),
                            W.astype(np.float32).ravel())
    bt = helper.make_tensor("b", TensorProto.FLOAT, [len(b)],
                            b.astype(np.float32))
    node1 = helper.make_node("MatMul", ["z", "W"], ["mm"])
    node2 = helper.make_node("Add", ["mm", "b"], ["logits"])
    graph = helper.make_graph(
        [node1, node2], "loopq_head",
        [helper.make_tensor_value_info("z", TensorProto.FLOAT, [None, d])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, K])],
        [Wt, bt])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, path)

class Reader(CalibrationDataReader):
    def __init__(self, Z):
        self.data = iter([{"z": Z[i:i+64]} for i in range(0, len(Z), 64)])
    def get_next(self):
        return next(self.data, None)

bundle = {"labels_y": y[te], "d": d, "K": K,
          "label_names": np.array(labels)}
meta = {}
rtr = np.random.default_rng(100 + SEED)
for code in ("rho0.25", "rho0.5", "rho1.0"):
    Ztr = transmit(tr, code, 0.0, rtr)
    W, b = train_probe(Ztr, y[tr])
    fp = os.path.join(OUT, f"head_{code}_fp32.onnx")
    export_linear(W, b, fp)
    q8 = os.path.join(OUT, f"head_{code}_int8_qdq.onnx")
    quantize_static(fp, q8, Reader(Ztr[:2048]),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=False)
    W8 = q_int8(W)
    for ber in (0.0, 0.15, 0.30):
        Zte = transmit(te, code, ber, np.random.default_rng(int(ber*100) + 7))
        bundle[f"Z_{code}_ber{ber:.2f}"] = Zte.astype(np.float32)
        bundle[f"ref_fp32_{code}_ber{ber:.2f}"] = (Zte @ W + b).astype(np.float32)
        bundle[f"ref_i8sim_{code}_ber{ber:.2f}"] = (Zte @ W8 + b).astype(np.float32)
    meta[code] = {"n_test": len(te)}
    print(f"{code}: exported fp32 + qdq-int8, bundle slices done", flush=True)

np.savez_compressed(os.path.join(OUT, "bundle.npz"), **bundle)
json.dump({"seed": SEED, "codes": list(CODES), "meta": meta},
          open(os.path.join(OUT, "export_meta.json"), "w"), indent=1)
print("EXPORT DONE ->", OUT, flush=True)
