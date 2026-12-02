#!/usr/bin/env python3
"""
bench_pi.py - latency and agreement on the Raspberry Pi 5 for V0..V3 of one model.
 
  V0, V2  : TFLite via ai-edge-litert (XNNPACK, 4 threads)
  V1, V3  : TVM shared library (needs the TVM runtime only, see protocol Section 3.3)
 
Records: median/mean/p95 latency (ms), CPU temperature and throttle flag before and after,
and E2 agreement against V0 on the probe set (top-1 agreement for classifiers; for YOLOv8n the
max absolute difference of de-quantised outputs and the mean IoU of boxes is computed in score_t2.py
from the saved outputs).
 
Usage (on the Pi, ~/test1)
  python scripts/bench_pi.py --model mnv2 --variant V3 --path t2/models/mnv2/V3/mnv2_V3_s1001.so \
      --probe 02_calib/probe --n 200 --warmup 30 --out t2/device/mnv2_V3_s1001.json
Preprocessing of probe images must match Test 1 device_gate.py: this script loads probe .npy files if present
(02_calib/probe/*.npy, already quantised input), otherwise it stops with a message. Check with device_gate.py.
"""
import argparse, glob, json, os, subprocess, time
import numpy as np
 
 
def temp():
    try: return float(subprocess.check_output(["vcgencmd", "measure_temp"]).decode().split("=")[1].split("'")[0])
    except Exception: return None
 
 
def throttled():
    try: return subprocess.check_output(["vcgencmd", "get_throttled"]).decode().strip()
    except Exception: return None
 
 
def load_probe(d, k=50):
    fs = sorted(glob.glob(os.path.join(d, "*.npy")))[:k]
    if not fs: raise SystemExit("no .npy probe inputs in %s (see protocol Step 6.1)" % d)
    return np.stack([np.load(f) for f in fs])
 
 
def run_tflite(path, X, n, warmup):
    try: from ai_edge_litert.interpreter import Interpreter
    except Exception: from tflite_runtime.interpreter import Interpreter
    it = Interpreter(model_path=path, num_threads=4); it.allocate_tensors()
    di = it.get_input_details()[0]; outs = it.get_output_details()
    def one(x):
        it.set_tensor(di["index"], x.reshape(di["shape"]).astype(di["dtype"])); it.invoke()
        return [it.get_tensor(o["index"]).copy() for o in outs]
    for _ in range(warmup): one(X[0])
    ts = []
    for i in range(n):
        t0 = time.perf_counter(); one(X[i % len(X)]); ts.append((time.perf_counter() - t0) * 1000)
    return ts, [one(x) for x in X]
 
 
def run_tvm(path, X, n, warmup):
    import tvm
    from tvm.contrib import graph_executor
    meta = json.load(open(path + ".json"))
    g = graph_executor.GraphModule(tvm.runtime.load_module(path)["default"](tvm.cpu(0)))
    def one(x):
        g.set_input(meta["input_name"], x.reshape(meta["shape"]).astype(meta["dtype"])); g.run()
        return [g.get_output(i).numpy().copy() for i in range(g.get_num_outputs())]
    for _ in range(warmup): one(X[0])
    ts = []
    for i in range(n):
        t0 = time.perf_counter(); one(X[i % len(X)]); ts.append((time.perf_counter() - t0) * 1000)
    return ts, [one(x) for x in X]
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--variant", required=True)
    ap.add_argument("--path", required=True); ap.add_argument("--probe", required=True)
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    X = load_probe(a.probe)
    t_before, thr_before = temp(), throttled()
    fn = run_tvm if a.path.endswith(".so") else run_tflite
    ts, outs = fn(a.path, X, a.n, a.warmup)
    ts = np.array(ts)
    np.savez_compressed(a.out.replace(".json", "_outputs.npz"), *[o[0] for o in outs])
    r = {"model": a.model, "variant": a.variant, "path": a.path, "n": a.n, "mean_ms": float(ts.mean()),
         "median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "std_ms": float(ts.std()),
         "temp_before": t_before, "temp_after": temp(), "throttled_before": thr_before, "throttled_after": throttled(),
         "rss_mb": int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0]) / 1024}
    json.dump(r, open(a.out, "w"), indent=2)
    print(json.dumps(r, indent=1))
