#!/usr/bin/env python3
"""
build_m3_new.py - build M0 (FP32 TFLite) and M3 (INT8 full integer) for the NEW third model,
using the same calibration images as Test 1 (calA) so the pipeline matches the earlier models.
 
Default third model: MobileNetV1 (Keras 'MobileNet', alpha 1.0). It is in the Test 1 reference library,
so identification (ID) is meaningful. Other options: MobileNetV3Small (hard-swish, riskier for TVM).
 
Usage (workstation, /root/venv_t1, TensorFlow 2.15.1):
  python scripts/build_m3_new.py --name mnv1 --calib 02_calib/calA --n 200 --out 03_variants
 
The preprocessing here is the standard Keras one for MobileNet ([-1,1], 224x224). CHECK that it is the same
as the preprocessing used for MobileNetV2 in Test 1 (make_sets.py / build_variants.py). If calA is stored as
.npy arrays, pass them with --npy and they are used as they are.
"""
import argparse, glob, os
import numpy as np
import tensorflow as tf
from PIL import Image
 
 
def load_images(d, n, size=224):
    files = sorted(glob.glob(os.path.join(d, "*.jpg")) + glob.glob(os.path.join(d, "*.jpeg")) + glob.glob(os.path.join(d, "*.png")))[:n]
    out = []
    for f in files:
        im = Image.open(f).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        out.append(np.asarray(im, dtype=np.float32))
    x = np.stack(out)
    return tf.keras.applications.mobilenet.preprocess_input(x)
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mnv1")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--npy", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="03_variants")
    a = ap.parse_args()
    model = tf.keras.applications.MobileNet(weights="imagenet", input_shape=(224, 224, 3), alpha=1.0)
    os.makedirs(os.path.join(a.out, "M0"), exist_ok=True); os.makedirs(os.path.join(a.out, "M3"), exist_ok=True)
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    open(os.path.join(a.out, "M0", "%s_M0_fp32.tflite" % a.name), "wb").write(c.convert())
    if a.npy:
        cal = np.concatenate([np.load(f) for f in sorted(glob.glob(os.path.join(a.calib, "*.npy")))])[:a.n]
    else:
        cal = load_images(a.calib, a.n)
    def rep():
        for i in range(len(cal)): yield [cal[i:i + 1].astype(np.float32)]
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8
    c.inference_output_type = tf.int8
    p = os.path.join(a.out, "M3", "%s_M3_int8full_calA.tflite" % a.name)
    open(p, "wb").write(c.convert())
    print("wrote", p, os.path.getsize(p), "bytes")
 
 
if __name__ == "__main__":
    main()
