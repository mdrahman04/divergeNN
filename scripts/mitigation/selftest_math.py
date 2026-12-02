#!/usr/bin/env python3
"""selftest_math.py - numpy-only check of the identity the engine relies on (no TensorFlow needed).
Conv1x1 -> ReLU -> depthwise -> Conv1x1 with permuted channels must give identical outputs."""
import numpy as np
r = np.random.default_rng(0)
C1, C2, Co, H = 8, 16, 5, 6
x = r.normal(size=(H, H, C1)); W1 = r.normal(size=(C2, C1)); b1 = r.normal(size=C2)
D = r.normal(size=(3, 3, C2)); W2 = r.normal(size=(Co, C2))
def dw(a, D):
    p = np.pad(a, ((1, 1), (1, 1), (0, 0))); o = np.zeros_like(a)
    for i in range(H):
        for j in range(H): o[i, j] = (p[i:i + 3, j:j + 3] * D).sum((0, 1))
    return o
def net(x, W1, b1, D, W2):
    a = np.maximum(x @ W1.T + b1, 0); a = dw(a, D); return a @ W2.T
p = r.permutation(C2)
y0 = net(x, W1, b1, D, W2)
y1 = net(x, W1[p], b1[p], D[..., p], W2[:, p])
print("max abs diff:", np.abs(y0 - y1).max())
assert np.abs(y0 - y1).max() < 1e-12
print("OK")
