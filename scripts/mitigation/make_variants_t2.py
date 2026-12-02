#!/usr/bin/env python3
"""
make_variants_t2.py  - build the ablation variants for one model.
 
  V0 = M3 (INT8 TFLite, already exists from Test 1, copied and hashed, never modified)
  V1 = TVM(M3)                       (Option 5 only)
  V2 = permute(M3, seed)             (Option 3 only)   TFLite
  V3 = TVM(permute(M3, seed))        (Option 3 then 5)
 
Usage (workstation, project root /root/test1):
  python scripts/make_variants_t2.py --model mnv2 --m3 03_variants/M3/mnv2_M3_int8full_calA.tflite \
         --seeds 30 --compile-n 30 --root t2
Seeds are 1001..1000+N (fixed, so the run is repeatable). Frac sweep: add --frac-sweep to also build
V2 with frac 0.25/0.5/0.75 for seed 1001 (dose-response).
"""
import argparse, csv, hashlib, json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from perm_engine import permute_model
 
 
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--m3", required=True)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--compile-n", type=int, default=30)
    ap.add_argument("--root", default="t2")
    ap.add_argument("--frac-sweep", action="store_true")
    ap.add_argument("--no-tvm", action="store_true")
    a = ap.parse_args()
    base = os.path.join(a.root, "models", a.model)
    for d in ("V0", "V1", "V2", "V3", "reports"): os.makedirs(os.path.join(base, d), exist_ok=True)
    rows = []
    v0 = os.path.join(base, "V0", os.path.basename(a.m3))
    shutil.copy2(a.m3, v0)
    rows.append(["V0", 0, v0, sha(v0), 0, ""])
    if not a.no_tvm:
        from compile_tvm import compile_model
        t0 = time.time()
        v1 = os.path.join(base, "V1", a.model + "_V1.so")
        compile_model(a.m3, v1)
        rows.append(["V1", 0, v1, sha(v1), round(time.time() - t0, 1), ""])
    seeds = [1000 + i for i in range(1, a.seeds + 1)]
    for k, s in enumerate(seeds):
        v2 = os.path.join(base, "V2", "%s_V2_s%d.tflite" % (a.model, s))
        rep = permute_model(a.m3, v2, s, 1.0, os.path.join(base, "reports", "V2_s%d.json" % s))
        rows.append(["V2", s, v2, sha(v2), 0, rep["coverage"]])
        if not a.no_tvm and k < a.compile_n:
            from compile_tvm import compile_model
            t0 = time.time()
            v3 = os.path.join(base, "V3", "%s_V3_s%d.so" % (a.model, s))
            compile_model(v2, v3)
            rows.append(["V3", s, v3, sha(v3), round(time.time() - t0, 1), rep["coverage"]])
        print("seed", s, "coverage", round(rep["coverage"], 4), flush=True)
    if a.frac_sweep:
        for fr in (0.25, 0.5, 0.75):
            p = os.path.join(base, "V2", "%s_V2_s1001_f%d.tflite" % (a.model, int(fr * 100)))
            rep = permute_model(a.m3, p, 1001, fr, os.path.join(base, "reports", "V2_s1001_f%d.json" % int(fr * 100)))
            rows.append(["V2f%d" % int(fr * 100), 1001, p, sha(p), 0, rep["coverage"]])
    with open(os.path.join(base, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["variant", "seed", "path", "sha256", "build_s", "coverage"]); w.writerows(rows)
    print("manifest:", os.path.join(base, "manifest.csv"))
 
 
if __name__ == "__main__":
    main()
