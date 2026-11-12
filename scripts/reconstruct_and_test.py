#!/usr/bin/env python3

import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.lite.tools import flatbuffer_utils

ROOT = Path("/root/test1")
WEIGHTS = ROOT / "06_analysis/weights"
JSON_DIR = ROOT / "06_analysis/json"
OUTPUT_DIR = ROOT / "06_analysis/reconstructed"

VARIANTS = {
    "M1": "fp16",
    "M2": "int8dyn",
    "M3": "int8full_calA",
    "M4": "int8full_calB",
}

MODELS = ("mnv2", "yolov8n")
BASE_SEED = 20261106


def load_json(path):
    return json.loads(path.read_text())


def recovered_array(data, key, shape, rng, missing):
    if key not in data:
        missing.append(key)
        return rng.standard_normal(shape).astype(np.float32)

    array = np.asarray(data[key], dtype=np.float32)

    if tuple(array.shape) != tuple(shape):
        raise ValueError(
            f"{key}: recovered shape {array.shape} != expected {tuple(shape)}"
        )

    if not np.isfinite(array).all():
        raise ValueError(f"{key}: non-finite values")

    return array


def replace_buffer(model, tensor_index, values, label):
    subgraph = model.subgraphs[0]

    if not 0 <= tensor_index < len(subgraph.tensors):
        raise ValueError(f"{label}: tensor index out of range: {tensor_index}")

    tensor = subgraph.tensors[tensor_index]

    if list(tensor.shape) != list(values.shape):
        raise ValueError(
            f"{label}: graph shape {list(tensor.shape)} "
            f"!= replacement shape {list(values.shape)}"
        )

    # M0 weighted tensors must be FLOAT32.
    if int(tensor.type) != 0:
        raise ValueError(
            f"{label}: expected FLOAT32 tensor type 0, got {tensor.type}"
        )

    buffer_index = tensor.buffer
    if not 0 <= buffer_index < len(model.buffers):
        raise ValueError(f"{label}: buffer index out of range")

    raw = np.asarray(values, dtype="<f4").tobytes(order="C")
    expected_bytes = int(np.prod(tensor.shape)) * 4

    if len(raw) != expected_bytes:
        raise ValueError(f"{label}: incorrect replacement byte length")

    model.buffers[buffer_index].data = np.frombuffer(
        raw, dtype=np.uint8
    ).copy()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Preflight all inputs before writing any reconstructed model.
    for model_name in MODELS:
        base_path = (
            ROOT / "03_variants" / model_name /
            f"{model_name}_M0_fp32.tflite"
        )
        base_meta_path = JSON_DIR / f"{model_name}_M0_fp32.json"

        if not base_path.is_file() or not base_meta_path.is_file():
            raise FileNotFoundError(f"Missing M0 input for {model_name}")

        base_records = load_json(base_meta_path)["weighted"]

        for variant, suffix in VARIANTS.items():
            stem = f"{model_name}_{variant}_{suffix}"
            meta_path = JSON_DIR / f"{stem}.json"
            npz_path = WEIGHTS / f"{stem}.npz"

            if not meta_path.is_file() or not npz_path.is_file():
                raise FileNotFoundError(f"Missing metadata or NPZ for {stem}")

            records = load_json(meta_path)["weighted"]

            if len(records) != len(base_records):
                raise ValueError(f"{stem}: weighted layer count differs")

            with np.load(npz_path, allow_pickle=False) as data:
                for i, (base, record) in enumerate(
                    zip(base_records, records)
                ):
                    if (
                        base["k"] != record["k"]
                        or base["op"] != record["op"]
                        or base["shape"] != record["shape"]
                    ):
                        raise ValueError(
                            f"{stem}: layer correspondence failure at {i}"
                        )

                    for suffix_key in ("w", "b"):
                        key = f"{i:03d}_{suffix_key}"
                        if key in data:
                            array = data[key]
                            if not np.isfinite(array).all():
                                raise ValueError(
                                    f"{stem}: non-finite values in {key}"
                                )

    print("Preflight: PASS for all eight variants")

    # Reconstruct each variant by replacing buffers in a fresh M0 graph.
    for model_number, model_name in enumerate(MODELS):
        base_path = (
            ROOT / "03_variants" / model_name /
            f"{model_name}_M0_fp32.tflite"
        )
        base_records = load_json(
            JSON_DIR / f"{model_name}_M0_fp32.json"
        )["weighted"]

        for variant_number, (variant, suffix) in enumerate(VARIANTS.items()):
            stem = f"{model_name}_{variant}_{suffix}"
            records = load_json(JSON_DIR / f"{stem}.json")["weighted"]
            npz_path = WEIGHTS / f"{stem}.npz"

            model = flatbuffer_utils.read_model(str(base_path))

            if len(model.subgraphs) != 1:
                raise ValueError(f"{stem}: expected one M0 subgraph")

            referenced_buffers = []
            for record in base_records:
                for tensor_index in (
                    record["w_tensor"], record["b_tensor"]
                ):
                    referenced_buffers.append(
                        model.subgraphs[0].tensors[tensor_index].buffer
                    )

            if len(referenced_buffers) != len(set(referenced_buffers)):
                raise ValueError(
                    f"{stem}: shared M0 buffers detected; refusing replacement"
                )

            rng = np.random.default_rng(
                BASE_SEED + model_number * 100 + variant_number
            )
            missing = []

            with np.load(npz_path, allow_pickle=False) as data:
                for i, (base, record) in enumerate(
                    zip(base_records, records)
                ):
                    w_index = base["w_tensor"]
                    b_index = base["b_tensor"]

                    w_shape = model.subgraphs[0].tensors[w_index].shape
                    b_shape = model.subgraphs[0].tensors[b_index].shape

                    weight = recovered_array(
                        data, f"{i:03d}_w", w_shape, rng, missing
                    )
                    bias = recovered_array(
                        data, f"{i:03d}_b", b_shape, rng, missing
                    )

                    replace_buffer(
                        model, w_index, weight, f"{stem} layer {i} weight"
                    )
                    replace_buffer(
                        model, b_index, bias, f"{stem} layer {i} bias"
                    )

            output = OUTPUT_DIR / (
                f"{model_name}_{variant}_reconstructed_from_M0.tflite"
            )
            temporary = output.with_suffix(".tmp.tflite")

            flatbuffer_utils.write_model(model, str(temporary))

            # Confirm that the written FlatBuffer can be loaded and allocated.
            interpreter = tf.lite.Interpreter(model_path=str(temporary))
            interpreter.allocate_tensors()

            os.replace(temporary, output)

            print(
                f"{stem}: PASS | output={output.name} | "
                f"bytes={output.stat().st_size} | "
                f"random-filled tensors={len(missing)}"
            )
            if missing:
                print("  Random-filled:", ", ".join(missing))

    print("\nRECONSTRUCTION COMPLETE")


if __name__ == "__main__":
    main()
