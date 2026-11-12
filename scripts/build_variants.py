import argparse, datetime, json, pathlib, platform
import numpy as np
import tensorflow as tf
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--model', choices=['mnv2', 'yolov8n'], required=True)
ap.add_argument('--saved_model', default='01_baseline/yolov8n_saved_model')
ap.add_argument('--calA', default='02_calib/calA')
ap.add_argument('--calB', default='02_calib/calB')
ap.add_argument('--out', default='03_variants')
args = ap.parse_args()

SIZE = 224 if args.model == 'mnv2' else 320
EXT = {'.jpg', '.jpeg', '.png'}

def load(path):
  img = Image.open(path).convert('RGB').resize((SIZE, SIZE), Image.BILINEAR)
  x = np.asarray(img, dtype=np.float32)
  x = x / 127.5 - 1.0 if args.model == 'mnv2' else x / 255.0
  return x[None, ...].astype(np.float32)

def rep_data(folder):
  files = sorted(f for f in pathlib.Path(folder).iterdir() if f.suffix.lower() in EXT)
  def gen():
     for f in files:
       yield [load(f)]
  return gen

def new_converter():
  # a fresh converter for every variant, so no setting leaks from one build to the next
  if args.model == 'mnv2':
     m = tf.keras.applications.MobileNetV2(weights='imagenet', input_shape=(224, 224, 3))
     return tf.lite.TFLiteConverter.from_keras_model(m)
  return tf.lite.TFLiteConverter.from_saved_model(args.saved_model)

out = pathlib.Path(args.out) / args.model
out.mkdir(parents=True, exist_ok=True)

def save(vid, short, blob):
  p = out / f'{args.model}_{vid}_{short}.tflite'
  p.write_bytes(blob)
  print(p, len(blob), 'bytes')

c = new_converter()                         # M0 FP32
save('M0', 'fp32', c.convert())

c = new_converter()                      # M1 FP16 weights
c.optimizations = [tf.lite.Optimize.DEFAULT]
c.target_spec.supported_types = [tf.float16]
save('M1', 'fp16', c.convert())

c = new_converter()                     # M2 INT8 dynamic range
c.optimizations = [tf.lite.Optimize.DEFAULT]
save('M2', 'int8dyn', c.convert())

for vid, short, folder in [('M3', 'int8full_calA', args.calA), ('M4', 'int8full_calB', args.calB)]:
  c = new_converter()                        # M3 and M4 full integer
  c.optimizations = [tf.lite.Optimize.DEFAULT]
  c.representative_dataset = rep_data(folder)
  c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
  c.inference_input_type = tf.uint8
  c.inference_output_type = tf.uint8
  save(vid, short, c.convert())

json.dump({'tensorflow': tf.__version__, 'python': platform.python_version(),
      'model': args.model, 'built_utc': datetime.datetime.utcnow().isoformat()},
      open(out / f'{args.model}_build_info.json', 'w'), indent=2)
