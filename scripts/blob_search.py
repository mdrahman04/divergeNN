#!/usr/bin/env python3
import argparse
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--raw", required=True)
ap.add_argument("--blob", required=True)
ap.add_argument("--control", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=2000)
args = ap.parse_args()

blob = pathlib.Path(args.blob).read_bytes()
raw = pathlib.Path(args.raw).read_bytes()
rng = np.random.default_rng(7)


def pool(npz):
    with np.load(npz) as z:
        return [
            np.ascontiguousarray(z[k]).ravel().view(np.uint8)
            for k in z.files if k.endswith("_wq")
        ]


def windows(arrs, length, n, min_unique):
    if not arrs:
        raise ValueError("No *_wq arrays found in the supplied NPZ")
    sizes = np.array([a.size for a in arrs], dtype=float)
    if sizes.sum() == 0:
        raise ValueError("The supplied *_wq arrays contain no bytes")

    out, tries = [], 0
    while len(out) < n and tries < n * 50:
        tries += 1
        a = arrs[rng.choice(len(arrs), p=sizes / sizes.sum())]
        if a.size < length:
            continue
        s = int(rng.integers(0, a.size - length + 1))
        w = a[s:s + length]
        if len(np.unique(w)) >= min_unique:
            out.append(w.tobytes())
    if len(out) < n:
        raise RuntimeError(
            f"Could only sample {len(out)} of {n} requested windows "
            f"of length {length}"
        )
    return out


def xor80(w):
    return (np.frombuffer(w, np.uint8) ^ 0x80).tobytes()


def search(wins, hay):
    stored = xor = any_ = 0
    pos = []
    for w in wins:
        p1, p2 = hay.find(w), hay.find(xor80(w))
        stored += p1 >= 0
        xor += p2 >= 0
        any_ += (p1 >= 0) or (p2 >= 0)
        if p1 >= 0 or p2 >= 0:
            pos.append(max(p1, p2))
    n = max(1, len(wins))
    return stored / n, xor / n, any_ / n, pos


mine, other = pool(args.weights), pool(args.control)
w16 = windows(mine, 16, args.n, 8)
w8 = windows(mine, 8, args.n, 6)
c16 = windows(other, 16, args.n, 8)
c8 = windows(other, 8, args.n, 6)

s16, x16, a16, pos16 = search(w16, blob)
_, _, a8, _ = search(w8, blob)
_, _, pos_ctrl, _ = search(w16, raw)
_, _, neg16, _ = search(c16, blob)
_, _, neg8, _ = search(c8, blob)

blocks = [blob[i:i + 4096] for i in range(0, len(blob), 4096)]
ent = []
for b in blocks:
    c = np.bincount(np.frombuffer(b, np.uint8), minlength=256).astype(float)
    p = c[c > 0] / c.sum()
    ent.append(float(-(p * np.log2(p)).sum()))

row = {
    "blob_bytes": len(blob),
    "windows16": len(w16),
    "hit16_stored": s16,
    "hit16_xor80": x16,
    "hit16_any": a16,
    "hit8_any": a8,
    "positive_control16": pos_ctrl,
    "negative_control16": neg16,
    "negative_control8": neg8,
    "mean_block_entropy": float(np.mean(ent)) if ent else 0.0,
}

out_path = pathlib.Path(args.out)
out_path.parent.mkdir(parents=True, exist_ok=True)
with out_path.open("w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(row.keys()))
    wr.writeheader()
    wr.writerow(row)

plt.figure(figsize=(9, 3))
plt.plot(range(len(ent)), ent, lw=1)
plt.vlines([p // 4096 for p in pos16], 0, 0.3, color="red", lw=0.5)
plt.xlabel("4 KiB block of the Edge TPU custom operation")
plt.ylabel("entropy (bits per byte)")
plt.ylim(0, 8.2)
plt.tight_layout()
plt.savefig(str(out_path.with_suffix(".png")), dpi=200)

for k, v in row.items():
    print(k, v)
