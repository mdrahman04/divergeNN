#!/usr/bin/env python3
"""Stage 6D: compare recovered variant weights and biases against M0."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "06_analysis" / "weights"
CSV_OUT = ROOT / "06_analysis" / "csv" / "stage6d_layer_metrics.csv"
JSON_OUT = ROOT / "06_analysis" / "json" / "stage6d_layer_metrics_summary.json"

MODELS = ("mnv2", "yolov8n")
VARIANTS = {
    "M1": "fp16",
    "M2": "int8dyn",
    "M3": "int8full_calA",
    "M4": "int8full_calB",
}

FIELDS = [
    "model", "variant", "tensor_key", "layer_index", "tensor_kind",
    "shape", "baseline_dtype", "variant_dtype", "status",
    "cosine_similarity", "relative_error_l2", "snr_db",
    "variant_exact_zero_fraction", "variant_distinct_values",
]


def serial_metric(value):
    if value is None:
        return "undefined"
    value = float(value)
    if np.isnan(value):
        return "undefined"
    if np.isposinf(value):
        return "inf"
    if np.isneginf(value):
        return "-inf"
    return value


def compare_arrays(reference, recovered):
    ref = np.asarray(reference, dtype=np.float64).ravel()
    rec = np.asarray(recovered, dtype=np.float64).ravel()

    if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(rec)):
        raise ValueError("array contains NaN or infinite values")

    delta = rec - ref
    ref_norm = float(np.linalg.norm(ref))
    rec_norm = float(np.linalg.norm(rec))
    delta_norm = float(np.linalg.norm(delta))

    if ref_norm == 0.0 or rec_norm == 0.0:
        cosine = None
    else:
        cosine = float(np.dot(ref, rec) / (ref_norm * rec_norm))

    relative_error = (
        delta_norm / ref_norm if ref_norm != 0.0
        else (0.0 if delta_norm == 0.0 else float("inf"))
    )

    signal_power = float(np.dot(ref, ref))
    noise_power = float(np.dot(delta, delta))
    if noise_power == 0.0:
        snr = float("inf")
    elif signal_power == 0.0:
        snr = float("-inf")
    else:
        snr = 10.0 * np.log10(signal_power / noise_power)

    return {
        "cosine_similarity": serial_metric(cosine),
        "relative_error_l2": serial_metric(relative_error),
        "snr_db": serial_metric(snr),
        "variant_exact_zero_fraction": float(np.count_nonzero(rec == 0) / rec.size),
        "variant_distinct_values": int(np.unique(rec).size),
    }


def main():
    rows = []
    summary = {
        "stage": "6D",
        "comparison": "M1-M4 recovered weights and biases against M0",
        "relative_error_definition": "L2 norm(recovered - M0) / L2 norm(M0)",
        "snr_definition": "10*log10(sum(M0^2) / sum((recovered - M0)^2))",
        "zero_fraction_and_distinct_values": "measured on recovered variant array",
        "raw_quantised_arrays": "*_wq arrays excluded; comparisons use recovered *_w arrays",
        "models": {},
    }

    for model in MODELS:
        baseline_path = WEIGHTS / f"{model}_M0_fp32.npz"
        if not baseline_path.is_file():
            raise FileNotFoundError(f"Missing baseline archive: {baseline_path}")

        with np.load(baseline_path, allow_pickle=False) as baseline:
            baseline_keys = sorted(
                key for key in baseline.files
                if key.endswith("_w") or key.endswith("_b")
            )
            if not baseline_keys:
                raise RuntimeError(f"No *_w or *_b arrays found in {baseline_path.name}")

            summary["models"][model] = {
                "baseline_archive": baseline_path.name,
                "baseline_tensor_count": len(baseline_keys),
                "variants": {},
            }

            for variant, suffix in VARIANTS.items():
                variant_path = WEIGHTS / f"{model}_{variant}_{suffix}.npz"
                if not variant_path.is_file():
                    raise FileNotFoundError(f"Missing variant archive: {variant_path}")

                counts = {"compared": 0, "missing": 0, "shape_mismatch": 0, "invalid": 0}
                with np.load(variant_path, allow_pickle=False) as recovered:
                    for key in baseline_keys:
                        ref = baseline[key]
                        layer_index = key.split("_", 1)[0]
                        kind = "weight" if key.endswith("_w") else "bias"

                        row = {
                            "model": model,
                            "variant": variant,
                            "tensor_key": key,
                            "layer_index": layer_index,
                            "tensor_kind": kind,
                            "shape": str(tuple(ref.shape)),
                            "baseline_dtype": str(ref.dtype),
                            "variant_dtype": "",
                            "status": "compared",
                            "cosine_similarity": "",
                            "relative_error_l2": "",
                            "snr_db": "",
                            "variant_exact_zero_fraction": "",
                            "variant_distinct_values": "",
                        }

                        if key not in recovered.files:
                            row["status"] = "missing"
                            counts["missing"] += 1
                        else:
                            rec = recovered[key]
                            row["variant_dtype"] = str(rec.dtype)
                            if rec.shape != ref.shape:
                                row["status"] = "shape_mismatch"
                                row["variant_dtype"] = str(rec.dtype)
                                counts["shape_mismatch"] += 1
                            else:
                                try:
                                    metrics = compare_arrays(ref, rec)
                                    row.update(metrics)
                                    counts["compared"] += 1
                                except (TypeError, ValueError, FloatingPointError) as exc:
                                    row["status"] = f"invalid: {exc}"
                                    counts["invalid"] += 1

                        rows.append(row)

                    extra_keys = sorted(
                        key for key in recovered.files
                        if (key.endswith("_w") or key.endswith("_b"))
                        and key not in baseline_keys
                    )

                summary["models"][model]["variants"][variant] = {
                    "archive": variant_path.name,
                    **counts,
                    "variant_extra_weight_or_bias_keys": extra_keys,
                }

    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)

    with CSV_OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with JSON_OUT.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")

    print(f"CSV:  {CSV_OUT.relative_to(ROOT)}")
    print(f"JSON: {JSON_OUT.relative_to(ROOT)}")
    print(f"Rows: {len(rows)}")
    for model, model_data in summary["models"].items():
        for variant, counts in model_data["variants"].items():
            print(
                f"{model} {variant}: "
                f"compared={counts['compared']}, "
                f"missing={counts['missing']}, "
                f"shape_mismatch={counts['shape_mismatch']}, "
                f"invalid={counts['invalid']}, "
                f"extra={len(counts['variant_extra_weight_or_bias_keys'])}"
            )


if __name__ == "__main__":
    main()
