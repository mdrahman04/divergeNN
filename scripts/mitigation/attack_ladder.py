#!/usr/bin/env python3
"""
attack_ladder.py - attackers A1..A3 against a candidate TFLite file, using the Test 1 reference library.
 
  A1  Test 1 attacker: align weighted layers by order and shape, flatten, cosine similarity.
  A2  Per-layer assignment: for each candidate weight matrix, match output channels to the reference
      rows with the Hungarian algorithm (maximises cosine), then score. Defeats output-channel shuffles
      when the input-channel order is unchanged; partly defeats full permutation.
  A3  Permutation-invariant fingerprint: per layer, sorted per-channel L2 norms and sorted singular values.
      Does not depend on channel order at all.
 
Output: one JSON per candidate with, for every reference model:
  W (weight similarity: weight-averaged cosine), frac_hi (fraction of tensors with cosine > 0.9),
  and the summary  ID (parent ranks first), W_parent, W_best_wrong, margin.
 
Usage
  python scripts/attack_ladder.py --cand X.tflite --parent mnv2 --lib 06_analysis/weights_lib --attack A1,A2,A3 --out out.json
  reference library = folder of <name>.tflite files (INT8 M3 of the 8 public reference models, built in Test 1).
For a candidate that is not a TFLite file (a .so), use scripts/attack_native.py.
"""
import argparse, glob, json, os
import numpy as np
from scipy.optimize import linear_sum_assignment
from tensorflow.lite.python import schema_py_generated as fb
from tensorflow.lite.tools import flatbuffer_utils
 
WEIGHT_OPS = {"CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"}
OPS = {v: k for k, v in vars(fb.BuiltinOperator).items() if not k.startswith("_")}
 
 
def weights(path):
    """List of (shape, 2-D matrix [out_channels, rest]) for weighted layers, in graph order."""
    m = flatbuffer_utils.read_model(path)
    sg = m.subgraphs[0]; out = []
    for op in sg.operators:
        oc = m.operatorCodes[op.opcodeIndex]
        n = OPS.get(max(oc.builtinCode, oc.deprecatedBuiltinCode), "")
        if n not in WEIGHT_OPS: continue
        t = sg.tensors[op.inputs[1]]; d = m.buffers[t.buffer].data
        if d is None or len(d) == 0: continue
        dt = {9: np.int8, 3: np.uint8, 0: np.float32}.get(t.type)
        if dt is None: continue
        W = np.frombuffer(d.tobytes(), dtype=dt).reshape(t.shape).astype(np.float32)
        if n == "DEPTHWISE_CONV_2D": W = np.moveaxis(W, -1, 0)
        out.append((tuple(t.shape), W.reshape(W.shape[0], -1)))
    return out
 
 
def cos(a, b):
    a, b = a.ravel(), b.ravel()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 else 0.0
 
 
def pairs(cand, ref):
    """Order-based alignment by shape: k-th candidate layer with k-th reference layer if shapes are equal."""
    out = []
    for k in range(min(len(cand), len(ref))):
        if cand[k][0] == ref[k][0]: out.append((cand[k][1], ref[k][1]))
    return out
 
 
def a1(cand, ref):
    ps = pairs(cand, ref)
    return [(cos(x, y), x.size) for x, y in ps]
 
 
def a2(cand, ref):
    res = []
    for x, y in pairs(cand, ref):
        if x.shape[1] != y.shape[1]: continue
        xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
        yn = y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-9)
        S = xn @ yn.T
        r, c = linear_sum_assignment(-S)
        res.append((float(S[r, c].mean()), x.size))
    return res
 
 
def fp(x, kmax=16):
    n = np.sort(np.linalg.norm(x, axis=1))
    s = np.linalg.svd(x - x.mean(), compute_uv=False)[:kmax]
    return n / (np.linalg.norm(n) + 1e-9), s / (np.linalg.norm(s) + 1e-9)
 
 
def a3(cand, ref):
    res = []
    for x, y in pairs(cand, ref):
        n1, s1 = fp(x); n2, s2 = fp(y)
        k = min(len(s1), len(s2))
        res.append((0.5 * cos(n1, n2) + 0.5 * cos(s1[:k], s2[:k]), x.size))
    return res
 
 
ATT = {"A1": a1, "A2": a2, "A3": a3}
 
 
def summarise(res):
    if not res: return {"W": 0.0, "frac_hi": 0.0, "n_aligned": 0}
    c = np.array([r[0] for r in res]); w = np.array([r[1] for r in res], float)
    return {"W": float((c * w).sum() / w.sum()), "frac_hi": float((c > 0.9).mean()), "n_aligned": len(res)}
 
 
def run(cand_path, parent, libdir, attacks):
    cand = weights(cand_path)
    lib = {os.path.basename(f).split("_")[0]: f for f in sorted(glob.glob(os.path.join(libdir, "*.tflite")))}
    out = {"cand": cand_path, "parent": parent, "attacks": {}}
    refs = {k: weights(v) for k, v in lib.items()}
    for a in attacks:
        per = {k: summarise(ATT[a](cand, r)) for k, r in refs.items()}
        order = sorted(per, key=lambda k: -per[k]["W"])
        wp = per[parent]["W"] if parent in per else float("nan")
        wrong = max(v["W"] for k, v in per.items() if k != parent)
        out["attacks"][a] = {"per_ref": per, "ID": int(order[0] == parent), "W_parent": wp,
                             "W_best_wrong": wrong, "margin": wp - wrong, "top1": order[0]}
    return out
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True); ap.add_argument("--parent", required=True)
    ap.add_argument("--lib", required=True); ap.add_argument("--attack", default="A1,A2,A3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = run(a.cand, a.parent, a.lib, a.attack.split(","))
    json.dump(r, open(a.out, "w"), indent=2)
    for k, v in r["attacks"].items():
        print(k, "ID", v["ID"], "W_parent %.4f" % v["W_parent"], "best_wrong %.4f" % v["W_best_wrong"], "margin %.4f" % v["margin"])
