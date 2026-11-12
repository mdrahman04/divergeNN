import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf


ROOT = Path("/root/test1")
MANIFEST = ROOT / "00_notebook/probe_FILELIST.txt"
PROBE_DIR = ROOT / "02_calib/probe"
OUTPUT_CSV = ROOT / "06_analysis/csv/stage6d_output_similarity_per_image.csv"
OUTPUT_JSON = ROOT / "06_analysis/json/stage6d_output_similarity_summary.json"

VARIANTS = ("M1", "M2", "M3", "M4")
MODELS = {
    "mnv2": {
        "size": (224, 224),
        "preprocess": "mobilenet",
        "baseline": ROOT / "03_variants/mnv2/mnv2_M0_fp32.tflite",
        "reconstructed": lambda v: (
            ROOT / "06_analysis/reconstructed/"
            f"mnv2_{v}_reconstructed_from_M0.tflite"
        ),
        "expected_input": (1, 224, 224, 3),
        "expected_output": (1, 1000),
    },
    "yolov8n": {
        "size": (320, 320),
        "preprocess": "yolo",
        "baseline": ROOT / "03_variants/yolov8n/yolov8n_M0_fp32.tflite",
        "reconstructed": lambda v: (
            ROOT / "06_analysis/reconstructed/"
            f"yolov8n_{v}_reconstructed_from_M0.tflite"
        ),
        "expected_input": (1, 320, 320, 3),
        "expected_output": (1, 84, 2100),
    },
}


def load_manifest():
    entries = []
    for line_number, line in enumerate(
        MANIFEST.read_text().splitlines(), start=1
    ):
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(
                f"Invalid manifest line {line_number}: {line!r}"
            )
        digest, filename = parts
        entries.append((digest, filename))

    if len(entries) != 200:
        raise ValueError(f"Expected 200 probes; found {len(entries)}")

    for expected_hash, filename in entries:
        path = PROBE_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f"SHA256 mismatch for {filename}")

    return entries


def prepare_image(path, config):
    with Image.open(path) as image:
        image = image.convert("RGB")
        image = image.resize(config["size"], Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32)

    if config["preprocess"] == "mobilenet":
        array = array / 127.5 - 1.0
    else:
        array = array / 255.0

    return np.expand_dims(array.astype(np.float32), axis=0)


def make_interpreter(path, config):
    interpreter = tf.lite.Interpreter(
        model_path=str(path),
        num_threads=1,
    )
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    if len(input_details) != 1 or len(output_details) != 1:
        raise ValueError(f"Unexpected input/output count in {path}")

    if tuple(input_details[0]["shape"]) != config["expected_input"]:
        raise ValueError(
            f"Unexpected input shape in {path}: "
            f"{input_details[0]['shape']}"
        )

    if tuple(output_details[0]["shape"]) != config["expected_output"]:
        raise ValueError(
            f"Unexpected output shape in {path}: "
            f"{output_details[0]['shape']}"
        )

    if input_details[0]["dtype"] != np.float32:
        raise TypeError(f"Non-float32 input in {path}")

    if output_details[0]["dtype"] != np.float32:
        raise TypeError(f"Non-float32 output in {path}")

    return interpreter, input_details[0]["index"], output_details[0]["index"]


def infer(interpreter_info, input_array):
    interpreter, input_index, output_index = interpreter_info
    interpreter.set_tensor(input_index, input_array)
    interpreter.invoke()
    output = interpreter.get_tensor(output_index).astype(np.float64)
    if not np.isfinite(output).all():
        raise ValueError("Model produced non-finite output values")
    return output.reshape(-1)


def cosine_similarity(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return float("nan")
    return float(np.dot(a, b) / denominator)


def main():
    entries = load_manifest()
    print(f"Verified {len(entries)} probe images against manifest SHA256.")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    summaries = []

    for model_name, config in MODELS.items():
        baseline_path = config["baseline"]
        if not baseline_path.is_file():
            raise FileNotFoundError(baseline_path)

        print(f"\n===== {model_name.upper()} =====")

        for variant in VARIANTS:
            reconstructed_path = config["reconstructed"](variant)
            if not reconstructed_path.is_file():
                raise FileNotFoundError(reconstructed_path)

            print(f"Comparing M0 with {variant} ...")

            baseline_info = make_interpreter(baseline_path, config)
            reconstructed_info = make_interpreter(
                reconstructed_path, config
            )

            similarities = []
            top1_matches = []

            for index, (_, filename) in enumerate(entries, start=1):
                input_array = prepare_image(PROBE_DIR / filename, config)

                baseline_output = infer(baseline_info, input_array)
                reconstructed_output = infer(
                    reconstructed_info, input_array
                )

                if baseline_output.shape != reconstructed_output.shape:
                    raise ValueError(
                        f"Output size mismatch for {model_name} {variant} "
                        f"{filename}"
                    )

                similarity = cosine_similarity(
                    baseline_output, reconstructed_output
                )
                similarities.append(similarity)

                top1_match = None
                if model_name == "mnv2":
                    top1_match = (
                        int(np.argmax(baseline_output))
                        == int(np.argmax(reconstructed_output))
                    )
                    top1_matches.append(top1_match)

                rows.append({
                    "model": model_name,
                    "variant": variant,
                    "filename": filename,
                    "raw_output_cosine_similarity": similarity,
                    "top1_match": (
                        top1_match if top1_match is not None else ""
                    ),
                })

                if index % 50 == 0:
                    print(f"  Processed {index}/200 probes")

            summary = {
                "model": model_name,
                "variant": variant,
                "probe_count": len(similarities),
                "mean_raw_output_cosine_similarity": float(
                    np.mean(similarities)
                ),
                "std_raw_output_cosine_similarity": float(
                    np.std(similarities)
                ),
                "min_raw_output_cosine_similarity": float(
                    np.min(similarities)
                ),
                "max_raw_output_cosine_similarity": float(
                    np.max(similarities)
                ),
            }

            if model_name == "mnv2":
                summary["top1_agreement_count"] = int(
                    sum(top1_matches)
                )
                summary["top1_agreement_rate"] = float(
                    np.mean(top1_matches)
                )

            summaries.append(summary)
            print(
                f"  Mean cosine: "
                f"{summary['mean_raw_output_cosine_similarity']:.9f}"
            )
            if model_name == "mnv2":
                print(
                    f"  Top-1 agreement: "
                    f"{summary['top1_agreement_count']}/200 "
                    f"({summary['top1_agreement_rate']:.3%})"
                )

    with OUTPUT_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model",
                "variant",
                "filename",
                "raw_output_cosine_similarity",
                "top1_match",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    OUTPUT_JSON.write_text(
        json.dumps(
            {
                "method": (
                    "Per-image cosine similarity of flattened raw float32 "
                    "TFLite outputs; MNV2 top-1 agreement also reported."
                ),
                "probe_directory": str(PROBE_DIR),
                "manifest": str(MANIFEST),
                "probe_count": len(entries),
                "summaries": summaries,
            },
            indent=2,
        )
        + "\n"
    )

    print("\nOUTPUTS")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)
    print("\nSTAGE 6D OUTPUT COMPARISON COMPLETE")


if __name__ == "__main__":
    main()
