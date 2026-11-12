import pathlib
import sys
import tensorflow as tf

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "06_analysis" / "library_staging"
OUT.mkdir(parents=True, exist_ok=True)

K = tf.keras.applications

models = {
    "mobilenet": lambda: K.MobileNet(weights="imagenet"),
    "mobilenetv2": lambda: K.MobileNetV2(weights="imagenet"),
    "mobilenetv3small": lambda: K.MobileNetV3Small(weights="imagenet"),
    "mobilenetv3large": lambda: K.MobileNetV3Large(weights="imagenet"),
    "efficientnetb0": lambda: K.EfficientNetB0(weights="imagenet"),
    "resnet50": lambda: K.ResNet50(weights="imagenet"),
}

for name, make in models.items():
    model = make()
    blob = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    path = OUT / f"lib_{name}_M0.tflite"
    path.write_bytes(blob)
    print("built", path, len(blob), "bytes")

for arg in sys.argv[1:]:
    name, saved_model_path = arg.split("=", 1)
    source = ROOT / saved_model_path
    blob = tf.lite.TFLiteConverter.from_saved_model(str(source)).convert()
    path = OUT / f"lib_{name}_M0.tflite"
    path.write_bytes(blob)
    print("built", path, len(blob), "bytes")
