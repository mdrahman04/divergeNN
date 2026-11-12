#!/usr/bin/env python3
"""Stage 6G: public-model identity and lineage comparison."""

import csv
import difflib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ANALYSIS = ROOT / "06_analysis"
EVIDENCE = ROOT / "05_evidence"
JSON_DIR = ANALYSIS / "json"
WEIGHTS_DIR = ANALYSIS / "weights"
CSV_DIR = ANALYSIS / "csv"

MODELS = {
    "mnv2": "lib_mobilenetv2_M0",
    "yolov8n": "lib_yolov8n_M0",
}


def read_json(stem):
    path = JSON_DIR / f"{stem}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing analysis JSON: {path}")
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def read_weights(stem):
    path = WEIGHTS_DIR / f"{stem}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing weights archive: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator > 0 else 0.0


def operation_sequence(record):
    return [
        op["op"] for op in record["ops"]
        if op["op"] not in ("QUANTIZE", "DEQUANTIZE")
    ]


def weight_shapes(record):
    return [tuple(item.get("shape", [])) for item in record["weighted"]]


def align_weight_layers(reference, variant):
    """Align weighted layers by ordered shape sequence."""
    matcher = difflib.SequenceMatcher(
        None,
        weight_shapes(reference),
        weight_shapes(variant),
        autojunk=False,
    )
    return [
        (block.a + offset, block.b + offset)
        for block in matcher.get_matching_blocks()
        for offset in range(block.size)
    ]


def compare_identity(library_json, library_weights, variant_json, variant_weights):
    shape_score = difflib.SequenceMatcher(
        None,
        weight_shapes(library_json),
        weight_shapes(variant_json),
        autojunk=False,
    ).ratio()

    op_score = difflib.SequenceMatcher(
        None,
        operation_sequence(library_json),
        operation_sequence(variant_json),
        autojunk=False,
    ).ratio()

    total_cosine = 0.0
    aligned_comparisons = 0

    for library_index, variant_index in align_weight_layers(
        library_json, variant_json
    ):
        a = library_weights.get(f"{library_index:03d}_w")
        b = variant_weights.get(f"{variant_index:03d}_w")

        # Unmatched, unavailable or shape-mismatched weights contribute zero.
        if a is None or b is None or a.shape != b.shape:
            continue

        total_cosine += cosine(a, b)
        aligned_comparisons += 1

    # Protocol denominator: all weighted layers in the variant.
    weight_score = total_cosine / max(1, len(variant_json["weighted"]))

    return shape_score, op_score, weight_score, aligned_comparisons


def rank_of(rows, field, true_parent):
    parent_score = next(
        row[field] for row in rows
        if row["library_model"] == true_parent
    )
    # Ties are ranked behind the tied candidate, as in the protocol.
    return 1 + sum(
        row["library_model"] != true_parent and row[field] >= parent_score
        for row in rows
    )


def main():
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    comparison_rows = []
    rank_rows = []

    for model, true_parent in MODELS.items():
        variant_files = sorted(EVIDENCE.glob(f"{model}_M*.tflite"))
        if not variant_files:
            raise FileNotFoundError(
                f"No {model} variant TFLite files found in {EVIDENCE}"
            )

        library_stems = sorted(
            path.stem for path in JSON_DIR.glob("lib_*_M0.json")
        )
        if true_parent not in library_stems:
            raise RuntimeError(
                f"True-parent reference {true_parent} is missing for {model}"
            )

        library = {
            stem: (read_json(stem), read_weights(stem))
            for stem in library_stems
        }

        for variant_path in variant_files:
            variant = variant_path.stem
            variant_json = read_json(variant)
            variant_weights = read_weights(variant)

            rows = []
            for library_stem in library_stems:
                library_json, library_weights = library[library_stem]
                shape_score, op_score, weight_score, aligned = compare_identity(
                    library_json,
                    library_weights,
                    variant_json,
                    variant_weights,
                )

                row = {
                    "model": model,
                    "variant": variant,
                    "library_model": library_stem,
                    "shape_ratio": shape_score,
                    "op_ratio": op_score,
                    "weight_similarity": weight_score,
                    "aligned_weight_tensors": aligned,
                    "variant_weighted_tensors": len(variant_json["weighted"]),
                }
                rows.append(row)
                comparison_rows.append(row)

            rank_weights = rank_of(rows, "weight_similarity", true_parent)
            rank_shapes = rank_of(rows, "shape_ratio", true_parent)
            rank_ops = rank_of(rows, "op_ratio", true_parent)

            true_row = next(
                row for row in rows
                if row["library_model"] == true_parent
            )
            identity_score = (
                1.0 if rank_weights == 1 and true_row["weight_similarity"] > 0
                else 0.5 if rank_shapes == 1 or rank_ops == 1
                else 0.0
            )

            rank_rows.append({
                "model": model,
                "variant": variant,
                "true_parent": true_parent,
                "true_parent_weight_similarity": true_row["weight_similarity"],
                "true_parent_shape_ratio": true_row["shape_ratio"],
                "true_parent_op_ratio": true_row["op_ratio"],
                "rank_weights": rank_weights,
                "rank_shapes": rank_shapes,
                "rank_ops": rank_ops,
                "identity_score": identity_score,
            })

            print(
                f"{variant}: weight rank={rank_weights}, "
                f"shape rank={rank_shapes}, op rank={rank_ops}, "
                f"ID={identity_score:.1f}"
            )

    comparison_path = CSV_DIR / "stage6g_identity_comparisons.csv"
    ranks_path = CSV_DIR / "stage6g_identity_ranks.csv"

    for path, rows in (
        (comparison_path, comparison_rows),
        (ranks_path, rank_rows),
    ):
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print(f"\nComparison detail: {comparison_path.relative_to(ROOT)}")
    print(f"Parent rankings:    {ranks_path.relative_to(ROOT)}")
    print(f"Variants compared:  {len(rank_rows)}")
    print(f"Library comparisons: {len(comparison_rows)}")


if __name__ == "__main__":
    main()
