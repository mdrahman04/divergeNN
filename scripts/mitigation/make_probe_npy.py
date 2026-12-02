#!/usr/bin/env python3
"""
make_probe_npy.py - turn the Test 1 probe images into already-quantised int8 input arrays for ONE model,
so that every variant (V0..V3) receives bit-identical inputs. Run on the workstation, then copy to the Pi.
 
  python scripts/make_probe_npy.py --model mnv2 --m3 03_variants/M3/mnv2_M3_int8full_calA.tflite \
      --probe 02_calib/probe --pre mobilenet --size 224 --k 50 --out t2/probe/mnv2
  --pre mobilenet : x/127.5 - 1          (MobileNetV1, V2)
  --pre yolo      : x/255, plain resize to size x size (use the same preprocessing as Test 1 for YOLOv8n; CHECK)
Input quantisation: q = round(x/scale) + zero_point, clipped to int8, using the input scale and zero point of the M3 file.
"""
import argparse, glob, os
import numpy as np
from PIL import Image
try:
    from ai_edge_litert.interpreter import Interpreter
except Exception:
    try:
        from tensorflow.lite import Interpreter
    except Exception:
        from tensorflow.lite.python.interpreter import Interpreter
 
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--m3", required=True); ap.add_argument("--probe", required=True)
ap.add_argument("--pre", choices=["mobilenet", "yolo"], default="mobilenet"); ap.add_argument("--size", type=int, default=224)
ap.add_argument("--k", type=int, default=50); ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
it = Interpreter(model_path=a.m3); it.allocate_tensors()
d = it.get_input_details()[0]; sc, zp = d["quantization"]
files = sorted(glob.glob(os.path.join(a.probe, "*.jpg")) + glob.glob(os.path.join(a.probe, "*.jpeg")) + glob.glob(os.path.join(a.probe, "*.png")))[:a.k]
assert files, "no probe images found"
for i, f in enumerate(files):
    x = np.asarray(Image.open(f).convert("RGB").resize((a.size, a.size)), dtype=np.float32)
    x = x / 127.5 - 1 if a.pre == "mobilenet" else x / 255.0
    q = np.clip(np.round(x / sc) + zp, -128, 127).astype(np.int8)[None]
    assert list(q.shape) == list(d["shape"]), (q.shape, d["shape"])
    np.save(os.path.join(a.out, "%s_%03d.npy" % (a.model, i)), q)
print("wrote", len(files), "arrays to", a.out, " input scale", sc, "zero point", zp)
