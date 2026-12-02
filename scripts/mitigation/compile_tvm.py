#!/usr/bin/env python3
"""
compile_tvm.py  (Test 1 Mitigation, Layer 2 = Option 5)
 
Compile an INT8 TFLite model (original M3 or a permuted one) into a native aarch64 shared library
with Apache TVM (Relay TFLite frontend + QNN), then (on the Pi) run it.
 
Subcommands
  compile  --model X.tflite --out X.so [--cpu cortex-a76] [--no-strip]
  run      --lib X.so --npy input.npy            (Pi, TVM runtime only)
  bench    --lib X.so --n 200 --warmup 20 --out bench.json   (Pi)
 
Tested only against the pinned version in the protocol (Section 3). Relay was deprecated in later TVM
releases, so keep the pin. If the frontend rejects an operator, record the operator name in the log: that is a result.
"""
import argparse, json, os, subprocess, sys, time, shutil
import numpy as np
 
 
def compile_model(model, out, cpu="cortex-a76", strip=True, opt=3):
    import tflite, tvm
    from tvm import relay
    from tvm.relay.backend import Executor, Runtime
    from tvm.contrib import cc
    buf = open(model, "rb").read()
    tm = tflite.Model.GetRootAsModel(buf, 0)
    sg = tm.Subgraphs(0)
    t = sg.Tensors(sg.Inputs(0))
    name = t.Name().decode()
    shape = tuple(int(x) for x in t.ShapeAsNumpy())
    dtype = {9: "int8", 3: "uint8", 0: "float32"}[t.Type()]
    mod, params = relay.frontend.from_tflite(tm, shape_dict={name: shape}, dtype_dict={name: dtype})
    target = tvm.target.Target("llvm -mtriple=aarch64-linux-gnu -mcpu=%s -mattr=+neon,+dotprod" % cpu)
    with tvm.transform.PassContext(opt_level=opt):
        lib = relay.build(mod, target=target, params=params,
                          executor=Executor("graph", {"link-params": True}), runtime=Runtime("cpp"))
    cross = os.environ.get("TVM_CC", "aarch64-linux-gnu-g++")
    lib.export_library(out, fcompile=cc.cross_compiler(cross))
    if strip:
        s = shutil.which("aarch64-linux-gnu-strip")
        if s: subprocess.check_call([s, "--strip-all", out])
    meta = {"model": model, "lib": out, "input_name": name, "shape": shape, "dtype": dtype,
            "target": str(target), "bytes": os.path.getsize(out), "tvm": tvm.__version__}
    json.dump(meta, open(out + ".json", "w"), indent=2)
    return meta
 
 
def _load(lib):
    import tvm
    from tvm.contrib import graph_executor
    meta = json.load(open(lib + ".json")) if os.path.exists(lib + ".json") else {}
    m = tvm.runtime.load_module(lib)
    dev = tvm.cpu(0)
    return graph_executor.GraphModule(m["default"](dev)), meta, dev
 
 
def run(lib, npy, out_npy=None):
    g, meta, dev = _load(lib)
    x = np.load(npy)
    g.set_input(meta.get("input_name", "input"), x)
    g.run()
    n = g.get_num_outputs()
    outs = [g.get_output(i).numpy() for i in range(n)]
    if out_npy: np.savez(out_npy, *outs)
    return outs
 
 
def bench(lib, n=200, warmup=20, out=None, seed=0):
    g, meta, dev = _load(lib)
    shape, dtype = tuple(meta["shape"]), meta["dtype"]
    rng = np.random.default_rng(seed)
    x = rng.integers(-128, 128, size=shape).astype(dtype) if dtype != "float32" else rng.random(shape).astype("float32")
    g.set_input(meta["input_name"], x)
    for _ in range(warmup): g.run()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); g.run(); ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    r = {"lib": lib, "n": n, "mean_ms": float(ts.mean()), "median_ms": float(np.median(ts)),
         "p95_ms": float(np.percentile(ts, 95)), "std_ms": float(ts.std()), "raw_ms": ts.tolist()}
    if out: json.dump(r, open(out, "w"), indent=2)
    return r
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile"); c.add_argument("--model", required=True); c.add_argument("--out", required=True)
    c.add_argument("--cpu", default="cortex-a76"); c.add_argument("--no-strip", action="store_true")
    r = sub.add_parser("run"); r.add_argument("--lib", required=True); r.add_argument("--npy", required=True); r.add_argument("--out")
    b = sub.add_parser("bench"); b.add_argument("--lib", required=True); b.add_argument("--n", type=int, default=200)
    b.add_argument("--warmup", type=int, default=20); b.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "compile": print(json.dumps(compile_model(a.model, a.out, a.cpu, not a.no_strip), indent=2))
    elif a.cmd == "run": print([o.shape for o in run(a.lib, a.npy, a.out)])
    else: print(json.dumps({k: v for k, v in bench(a.lib, a.n, a.warmup, a.out).items() if k != "raw_ms"}, indent=2))
