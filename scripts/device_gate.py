# A6 — Device sanity gate, based on Test 1 protocol Appendix A6.
# Extended to calculate the Stage 7 output-cosine tripwires automatically.

import argparse
import json
import pathlib
import platform
import re
import statistics
import time

import numpy as np
from PIL import Image

try:
    from tflite_runtime.interpreter import Interpreter, load_delegate
except ImportError:
    from ai_edge_litert.interpreter import Interpreter, load_delegate


ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["mnv2", "yolov8n"], required=True)
ap.add_argument("--probe", default="02_calib/probe")
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--out", default="07_device")
args = ap.parse_args()

if args.n < 4:
    ap.error("--n must be at least 4 (three warm-up invocations are excluded)")

size = 224 if args.model == "mnv2" else 320
probe_dir = pathlib.Path(args.probe)

files = sorted(
    p for p in probe_dir.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)[:args.n]

if len(files) != args.n:
    raise SystemExit(
        f"Expected {args.n} probe images, found only {len(files)} in {probe_dir}"
    )


def load_image(path):
    with Image.open(path) as image:
        image = image.convert("RGB").resize(
            (size, size), Image.Resampling.BILINEAR
        )
        x = np.asarray(image, dtype=np.float32)

    if args.model == "mnv2":
        x = x / 127.5 - 1.0
    else:
        x = x / 255.0

    return x[None, ...].astype(np.float32)


images = [load_image(p) for p in files]

out_dir = pathlib.Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)

evidence_dir = pathlib.Path("05_evidence")
model_files = sorted(evidence_dir.glob(args.model + "_M*.tflite"))

if len(model_files) != 7:
    raise SystemExit(
        f"Expected 7 {args.model} model files in {evidence_dir}; "
        f"found {len(model_files)}"
    )

results = {}
records = {}

for model_path in model_files:
    stem = model_path.stem
    match = re.search(r"_M([0-6])(?:_|$)", stem)

    if not match:
        print(f"SKIP {model_path.name}: cannot determine variant")
        continue

    variant = "M" + match.group(1)
    info = {
        "file": model_path.name,
        "host": platform.node(),
        "model": args.model,
        "variant": variant,
        "images": len(images),
    }

    try:
        delegates = (
            [load_delegate("libedgetpu.so.1")]
            if "edgetpu" in stem.lower()
            else []
        )

        interpreter = Interpreter(
            model_path=str(model_path),
            experimental_delegates=delegates,
        )
        interpreter.allocate_tensors()

        input_detail = interpreter.get_input_details()[0]
        output_detail = interpreter.get_output_details()[0]

        outputs = []
        timings = []

        for image in images:
            if input_detail["dtype"] == np.float32:
                tensor = image
            else:
                scale, zero_point = input_detail["quantization"]

                if scale == 0:
                    raise ValueError("Input tensor has zero quantisation scale")

                limits = np.iinfo(input_detail["dtype"])
                tensor = np.clip(
                    np.round(image / scale + zero_point),
                    limits.min,
                    limits.max,
                ).astype(input_detail["dtype"])

            interpreter.set_tensor(input_detail["index"], tensor)

            start = time.perf_counter()
            interpreter.invoke()
            timings.append((time.perf_counter() - start) * 1000.0)

            output = interpreter.get_tensor(output_detail["index"])

            if output.dtype != np.float32:
                scale, zero_point = output_detail["quantization"]

                if scale == 0:
                    raise ValueError("Output tensor has zero quantisation scale")

                output = (
                    output.astype(np.float32) - zero_point
                ) * scale

            outputs.append(output.astype(np.float32).ravel())

        outputs = np.stack(outputs)

        np.savez_compressed(
            out_dir / (stem + "_outputs.npz"),
            out=outputs,
            probe_files=np.asarray([p.name for p in files]),
        )

        info.update({
            "status": "ok",
            "finite": bool(np.isfinite(outputs).all()),
            "input_dtype": str(input_detail["dtype"]),
            "output_dtype": str(output_detail["dtype"]),
            "median_ms_after_warmup": float(statistics.median(timings[3:])),
            "max_ms": float(max(timings)),
        })

        results[variant] = outputs

    except Exception as error:
        info.update({
            "status": "FAILED",
            "error": str(error),
        })

    records[variant] = info

    (out_dir / (stem + "_gate.json")).write_text(
        json.dumps(info, indent=2)
    )

    print(
        stem,
        info["status"],
        info.get("median_ms_after_warmup", ""),
    )


def mean_output_cosine(reference, candidate):
    if reference.shape != candidate.shape:
        raise ValueError(
            f"Output shape mismatch: {reference.shape} vs {candidate.shape}"
        )

    ref = reference.reshape(reference.shape[0], -1).astype(np.float64)
    cand = candidate.reshape(candidate.shape[0], -1).astype(np.float64)

    numerator = np.sum(ref * cand, axis=1)
    denominator = (
        np.linalg.norm(ref, axis=1) * np.linalg.norm(cand, axis=1)
    )

    scores = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator != 0,
    )

    return float(np.mean(scores)), int(np.isfinite(scores).sum())


comparisons = []

comparison_pairs = [
    ("M0", "M1", 0.90),
    ("M0", "M2", 0.90),
    ("M0", "M3", 0.90),
    ("M0", "M4", 0.90),
    ("M3", "M5", 0.99),
    ("M4", "M6", 0.99),
]

for reference_id, candidate_id, threshold in comparison_pairs:
    item = {
        "reference": reference_id,
        "candidate": candidate_id,
        "threshold": threshold,
    }

    if reference_id not in results or candidate_id not in results:
        item.update({
            "status": "NOT_CHECKED",
            "reason": "One or both variants did not produce outputs",
        })
    else:
        try:
            cosine, finite_count = mean_output_cosine(
                results[reference_id],
                results[candidate_id],
            )
            item.update({
                "status": "PASS" if cosine >= threshold else "FAIL",
                "mean_output_cosine": cosine,
                "finite_image_scores": finite_count,
            })
        except Exception as error:
            item.update({
                "status": "ERROR",
                "error": str(error),
            })

    comparisons.append(item)
    print(
        f"COMPARE {reference_id} vs {candidate_id}: "
        f"{item['status']} "
        f"{item.get('mean_output_cosine', '')}"
    )


summary = {
    "model": args.model,
    "host": platform.node(),
    "probe_count": len(images),
    "variant_results": records,
    "comparisons": comparisons,
}

(out_dir / (args.model + "_stage7_summary.json")).write_text(
    json.dumps(summary, indent=2)
)

print(f"\nSummary written to {out_dir / (args.model + '_stage7_summary.json')}")
