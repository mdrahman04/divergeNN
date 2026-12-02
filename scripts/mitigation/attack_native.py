#!/usr/bin/env python3
"""
attack_native.py - static attacks on a native artefact (.so) built by compile_tvm.py.
 
N1  byte-window search: take W-byte windows from every parent weight tensor (and its transposed / NCHW-style
    layouts) and search the file. Reports the fraction of tensors with at least one hit.
    Controls: positive = same search on the original .tflite (must hit ~100 %), negative = random bytes.
N2  value-histogram match: int8 histogram of each parent tensor against sliding blocks of the .so
    (layout and order invariant). Reports best cosine per tensor and the fraction above 0.95.
N3  strings: operator names, framework names, parent model names found in the file.
 
Usage
  python scripts/attack_native.py --so X.so --tflite parent_M3.tflite --out out.json [--w 24]
"""
import argparse, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from attack_ladder import weights
 
KEYS = [b"tflite", b"TFLite", b"tensorflow", b"XNNPACK", b"mobilenet", b"MobileNet", b"yolo", b"YOLO",
        b"conv2d", b"depthwise", b"relu6", b"tvm", b"TVM", b"qnn", b"efficientnet", b"resnet"]
 
 
def layouts(x):
    """x: 2-D [out, rest]. Yield byte strings for plausible stored layouts."""
    yield x.astype(np.int8).tobytes()
    yield x.T.astype(np.int8).tobytes()
 
 
def n1(blob, ws, w):
    hit = 0; tot = 0
    for _, x in ws:
        if x.size < w * 4: continue
        tot += 1
        found = False
        for b in layouts(x):
            for off in (0, len(b) // 3, 2 * len(b) // 3):
                if b[off:off + w] in blob: found = True; break
            if found: break
        hit += found
    return {"tensors_tested": tot, "tensors_hit": hit, "frac": hit / max(1, tot)}
 
 
def n2(blob, ws, block=1 << 16):
    arr = np.frombuffer(blob, dtype=np.int8)
    nb = max(1, len(arr) // block)
    H = np.stack([np.bincount((arr[i * block:(i + 1) * block].astype(np.int16) + 128), minlength=256) for i in range(nb)]).astype(float)
    H /= (np.linalg.norm(H, axis=1, keepdims=True) + 1e-9)
    best = []
    for _, x in ws:
        if x.size < 2048: continue
        h = np.bincount(x.astype(np.int16).ravel().astype(int) + 128, minlength=256).astype(float)
        h /= (np.linalg.norm(h) + 1e-9)
        best.append(float((H @ h).max()))
    best = np.array(best)
    return {"tensors": int(len(best)), "median_best_cos": float(np.median(best)) if len(best) else 0.0,
            "frac_above_0.95": float((best > 0.95).mean()) if len(best) else 0.0}
 
 
def n3(blob):
    return {k.decode(): len(re.findall(re.escape(k), blob)) for k in KEYS if k in blob}
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", required=True); ap.add_argument("--tflite", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--w", type=int, default=24)
    a = ap.parse_args()
    ws = weights(a.tflite)
    so = open(a.so, "rb").read(); tf_ = open(a.tflite, "rb").read()
    rnd = np.random.default_rng(0).integers(0, 256, size=len(so), dtype=np.uint8).tobytes()
    r = {"so": a.so, "bytes": len(so),
         "N1": n1(so, ws, a.w), "N1_pos_control_tflite": n1(tf_, ws, a.w), "N1_neg_control_random": n1(rnd, ws, a.w),
         "N2": n2(so, ws), "N2_pos_control_tflite": n2(tf_, ws), "N2_neg_control_random": n2(rnd, ws),
         "N3_strings": n3(so)}
    json.dump(r, open(a.out, "w"), indent=2)
    print(json.dumps({k: v for k, v in r.items() if k != "so"}, indent=1))
