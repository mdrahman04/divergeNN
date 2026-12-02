#!/usr/bin/env python3
"""
perm_engine.py  (Test 1 Mitigation, Layer 1 = Option 3)
 
Seeded channel permutation of a fully INT8 TFLite model.
The permuted model computes exactly the same function as the input model, but the
stored weight tensors, biases and per-channel quantisation arrays are re-ordered.
 
Usage
  python scripts/perm_engine.py --in IN.tflite --out OUT.tflite --seed 7 [--frac 1.0] [--report R.json]
  python scripts/perm_engine.py --in IN.tflite --out OUT.tflite --seed 7 --verify 20
 
Design notes
  * Activation tensors that must share one channel order are tied with union-find.
  * Anything the engine does not understand is FROZEN (identity permutation). The report
    gives the permutation coverage, so partial coverage is visible and not hidden.
  * Convention: new[j] = old[p[j]].
  * CONCATENATION on the last axis gets a derived (block) permutation.
"""
import argparse, json, hashlib, sys
import numpy as np
from tensorflow.lite.python import schema_py_generated as schema_fb
from tensorflow.lite.tools import flatbuffer_utils
 
OPS = {v: k for k, v in vars(schema_fb.BuiltinOperator).items() if not k.startswith("_")}
DT = {0: np.float32, 1: np.float16, 2: np.int32, 3: np.uint8, 9: np.int8}
 
UNARY = {"RELU", "RELU6", "RELU_N1_TO_1", "LOGISTIC", "HARD_SWISH", "TANH", "LEAKY_RELU",
         "AVERAGE_POOL_2D", "MAX_POOL_2D", "RESIZE_NEAREST_NEIGHBOR", "RESIZE_BILINEAR",
         "QUANTIZE", "DEQUANTIZE"}
BINARY = {"ADD", "SUB", "MUL", "MAXIMUM", "MINIMUM"}
 
 
def seed_from_device_id(device_id: str, master: str = "") -> int:
    """Derive a 64-bit seed from a device identifier (use a secret master in deployment)."""
    return int.from_bytes(hashlib.sha256((master + device_id).encode()).digest()[:8], "big")
 
 
class UF:
    def __init__(self): self.p = {}
    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.p[max(ra, rb)] = min(ra, rb)
 
 
class Engine:
    def __init__(self, model):
        self.m = model
        self.sg = model.subgraphs[0]
        self.T = self.sg.tensors
        self.B = model.buffers
        self.ops = list(self.sg.operators)
        self.uf = UF()
        self.frozen = set()
        self.roles = []          # (kind, op) for weight-bearing ops
        self.concats = []
        self.notes = {}          # reasons for freezing, counted by op name
 
    # ---------- helpers ----------
    def opname(self, op):
        code = max(self.m.operatorCodes[op.opcodeIndex].builtinCode,
                   self.m.operatorCodes[op.opcodeIndex].deprecatedBuiltinCode)
        return OPS.get(code, str(code))
 
    def data(self, t):
        d = self.B[self.T[t].buffer].data
        return None if d is None or len(d) == 0 else d
 
    def is_const(self, t): return self.data(t) is not None
 
    def chan(self, t):
        s = self.T[t].shape
        return int(s[-1]) if s is not None and len(s) >= 2 else None
 
    def arr(self, t):
        d = self.data(t)
        dt = DT[self.T[t].type]
        return np.frombuffer(d.tobytes(), dtype=dt).reshape(self.T[t].shape).copy()
 
    def setarr(self, t, a):
        self.B[self.T[t].buffer].data = np.frombuffer(np.ascontiguousarray(a).tobytes(), dtype=np.uint8).copy()
 
    def freeze(self, ts, why):
        for t in ts:
            if t >= 0 and not self.is_const(t):
                self.frozen.add(t)
        self.notes[why] = self.notes.get(why, 0) + 1
 
    def tie(self, ts):
        ts = [t for t in ts if t >= 0]
        for t in ts[1:]:
            self.uf.union(ts[0], t)
        for t in ts: self.uf.find(t)
 
    # ---------- grouping ----------
    def analyse(self):
        for i in list(self.sg.inputs) + list(self.sg.outputs):
            self.frozen.add(int(i))
        for op in self.ops:
            n = self.opname(op)
            ins, outs = [int(x) for x in op.inputs], [int(x) for x in op.outputs]
            if n == "CONV_2D":
                self.roles.append(("conv", op)); self.uf.find(ins[0]); self.uf.find(outs[0])
            elif n == "DEPTHWISE_CONV_2D":
                dm = op.builtinOptions.depthMultiplier
                if dm != 1 or self.chan(ins[0]) != self.chan(outs[0]):
                    self.freeze([ins[0], outs[0]], "dw_multiplier"); continue
                self.roles.append(("dw", op)); self.tie([ins[0], outs[0]])
            elif n == "FULLY_CONNECTED":
                if len(self.T[ins[0]].shape) != 2:
                    self.freeze([ins[0]], "fc_rank")
                self.roles.append(("fc", op)); self.uf.find(ins[0]); self.uf.find(outs[0])
            elif n in UNARY:
                self.tie([ins[0], outs[0]])
            elif n in BINARY:
                a, b = ins[0], ins[1]
                ca, cb = self.is_const(a), self.is_const(b)
                if not ca and not cb:
                    self.tie([a, b, outs[0]])
                else:
                    act = b if ca else a
                    cst = a if ca else b
                    if int(np.prod(self.T[cst].shape)) == 1:
                        self.tie([act, outs[0]])
                    else:
                        self.freeze([act, outs[0]], "per_channel_const_" + n)
            elif n == "MEAN":
                axes = np.frombuffer(self.data(ins[1]).tobytes(), dtype=np.int32) if self.is_const(ins[1]) else None
                rank = len(self.T[ins[0]].shape)
                if axes is None or any(int(a) in (-1, rank - 1) for a in axes):
                    self.freeze([ins[0], outs[0]], "mean_axes")
                else:
                    self.tie([ins[0], outs[0]])
            elif n in ("PAD", "PADV2"):
                pad = self.arr(ins[1]) if self.is_const(ins[1]) else None
                if pad is None or pad[-1].any(): self.freeze([ins[0], outs[0]], "pad_channel")
                else: self.tie([ins[0], outs[0]])
            elif n in ("RESHAPE", "SQUEEZE"):
                si, so = self.T[ins[0]].shape, self.T[outs[0]].shape
                if si is not None and so is not None and len(si) >= 2 and len(so) >= 2 and si[-1] == so[-1]:
                    self.tie([ins[0], outs[0]])      # last (channel) axis is untouched
                else:
                    self.freeze([ins[0], outs[0]], "reshape_mixes_channels")
            elif n == "CONCATENATION":
                ax = op.builtinOptions.axis
                rank = len(self.T[outs[0]].shape)
                if ax in (-1, rank - 1): self.concats.append(op)
                else: self.tie(ins + outs)
            else:
                self.freeze([t for t in ins + outs], "unsupported_" + n)
        # per-channel quantised activations are not handled
        for t in range(len(self.T)):
            q = self.T[t].quantization
            if (not self.is_const(t) and q is not None and q.scale is not None and len(q.scale) > 1):
                self.frozen.add(t)
 
    def groups(self):
        g = {}
        for t in list(self.uf.p):
            g.setdefault(self.uf.find(t), []).append(t)
        return g
 
    # ---------- permutations ----------
    def plan(self, seed, frac=1.0):
        rng = np.random.default_rng(seed)
        derived = {}
        for op in self.concats:
            o = int(op.outputs[0])
            derived[o] = op
        grp = self.groups()
        for r, mem in grp.items():
            if any(t in self.frozen for t in mem) or any(self.is_const(t) for t in mem):
                for t in mem: self.frozen.add(t)
        # concat outputs tied with other tensors: freeze whole thing and its inputs
        for o, op in list(derived.items()):
            root = self.uf.find(o)
            if len(grp[root]) > 1 or o in self.frozen or any(self.is_const(int(i)) for i in op.inputs):
                for t in grp[root]: self.frozen.add(t)
                for i in op.inputs: self.frozen.add(int(i)) if not self.is_const(int(i)) else None
                self.notes["concat_frozen"] = self.notes.get("concat_frozen", 0) + 1
                del derived[o]
        # re-propagate frozen over groups after concat decisions
        grp = self.groups()
        for r, mem in grp.items():
            if any(t in self.frozen for t in mem):
                for t in mem: self.frozen.add(t)
        perm = {}
        for r in sorted(grp):
            mem = grp[r]
            if any(t in derived for t in mem): continue
            C = self.chan(mem[0])
            p = rng.permutation(C) if (rng.random() < frac and r not in self.frozen) else np.arange(C)
            for t in mem:
                perm[t] = np.arange(C) if t in self.frozen else p
        for op in self.ops:            # derived concat permutations in topological order
            o = int(op.outputs[0])
            if o in derived:
                parts, off = [], 0
                for i in op.inputs:
                    i = int(i); c = self.chan(i)
                    pi = perm.get(i, np.arange(c))
                    parts.append(pi + off); off += c
                perm[o] = np.concatenate(parts)
        self.perm = perm
        return perm
 
    def P(self, t):
        c = self.chan(t)
        return self.perm.get(t, np.arange(c))
 
    # ---------- apply ----------
    def apply(self):
        done = set()
        total = changed = 0
        for kind, op in self.roles:
            ins, outs = [int(x) for x in op.inputs], [int(x) for x in op.outputs]
            w, b = ins[1], (ins[2] if len(ins) > 2 and ins[2] >= 0 else None)
            if w in done: raise RuntimeError("shared weight tensor not supported: %d" % w)
            done.add(w)
            W = self.arr(w); n = W.size; total += n
            pi, po = self.P(ins[0]), self.P(outs[0])
            ident = (pi == np.arange(len(pi))).all() and (po == np.arange(len(po))).all()
            if kind == "dw":
                p = po
                Wn = W[..., p]; qdim = 3; pq = p
            elif kind == "conv":
                Wn = W[po][:, :, :, pi]; qdim = 0; pq = po
            else:  # fc
                Wn = W[po][:, pi]; qdim = 0; pq = po
            if ident: continue
            changed += n
            self.setarr(w, Wn)
            q = self.T[w].quantization
            if q is not None and q.scale is not None and len(q.scale) == len(pq) and len(pq) > 1:
                q.scale = np.asarray(q.scale)[pq]
                q.zeroPoint = np.asarray(q.zeroPoint)[pq]
            if b is not None and self.is_const(b):
                self.setarr(b, self.arr(b)[pq])
                qb = self.T[b].quantization
                if qb is not None and qb.scale is not None and len(qb.scale) == len(pq) and len(pq) > 1:
                    qb.scale = np.asarray(qb.scale)[pq]
                    qb.zeroPoint = np.asarray(qb.zeroPoint)[pq]
        self.total_w, self.changed_w = total, changed
 
    def report(self, seed, frac):
        grp = self.groups()
        nperm = sum(1 for r, mem in grp.items() if not any((self.P(t) == np.arange(len(self.P(t)))).all() for t in mem[:1]))
        return {"seed": int(seed), "frac": frac, "groups": len(grp), "groups_permuted": nperm,
                "weights_total": int(self.total_w), "weights_permuted": int(self.changed_w),
                "coverage": float(self.changed_w) / max(1, self.total_w), "frozen_reasons": self.notes}
 
 
def permute_model(inp, out, seed, frac=1.0, report=None):
    m = flatbuffer_utils.read_model(inp)
    e = Engine(m)
    e.analyse(); e.plan(seed, frac); e.apply()
    flatbuffer_utils.write_model(m, out)
    rep = e.report(seed, frac)
    rep["in"], rep["out"] = inp, out
    if report: json.dump(rep, open(report, "w"), indent=2)
    return rep
 
 
# ---------- E1 verification ----------
def _interp(path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except Exception:
        try:
            from tensorflow.lite import Interpreter
        except Exception:
            from tensorflow.lite.python.interpreter import Interpreter
    it = Interpreter(model_path=path); it.allocate_tensors(); return it
 
 
def verify(a, b, n=20, seed=0):
    ia, ib = _interp(a), _interp(b)
    di, dj = ia.get_input_details()[0], ib.get_input_details()[0]
    rng = np.random.default_rng(seed)
    worst = 0
    for _ in range(n):
        x = rng.integers(-128, 128, size=di["shape"]).astype(di["dtype"]) if di["dtype"] != np.float32 \
            else rng.random(di["shape"]).astype(np.float32)
        outs = []
        for it, d in ((ia, di), (ib, dj)):
            it.set_tensor(d["index"], x); it.invoke()
            outs.append([it.get_tensor(o["index"]).astype(np.int64) for o in it.get_output_details()])
        for u, v in zip(*outs):
            worst = max(worst, int(np.abs(u - v).max()))
    return worst
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--report")
    ap.add_argument("--verify", type=int, default=0)
    a = ap.parse_args()
    r = permute_model(a.inp, a.out, a.seed, a.frac, a.report)
    print(json.dumps(r, indent=2))
    if a.verify:
        w = verify(a.inp, a.out, a.verify)
        print("E1 max abs output difference over %d random inputs: %d" % (a.verify, w))
        sys.exit(0 if w == 0 else 2)
