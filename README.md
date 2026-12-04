# DNS_LASR

Mitigation-by-design framework for model identification and weight-recovery resistance through seeded channel permutation and native compilation.

## Project Inventory

- **Hardware:** Raspberry Pi 5 (8 GB), Coral USB Accelerator.
- **Build platform:** x86-64 Docker / Ubuntu 22.04.
- **Test 2 TVM:** 0.14.0, AArch64 target.
- **Test 2 seeds:** 1001–1030.

## Test 2 Build

Build V0–V3 for each model:

```bash
python scripts/make_variants_t2.py \
  --model mnv2 \
  --m3 03_variants/M3/mnv2_M3_int8full_calA.tflite \
  --seeds 30 --compile-n 30 --frac-sweep

python scripts/make_variants_t2.py \
  --model mnv1 \
  --m3 03_variants/M3/mnv1_M3_int8full_calA.tflite \
  --seeds 30 --compile-n 30 --frac-sweep

python scripts/make_variants_t2.py \
  --model yolov8n \
  --m3 03_variants/M3/yolov8n_M3_int8full_calA.tflite \
  --seeds 30 --compile-n 30 --frac-sweep
```

The builder uses seeds **1001–1030** and records model variants and build information under `t2/`.

## Permute a Model with `perm_engine.py`

permute MobileNetV2 with seed 1001:

```bash
python scripts/perm_engine.py \
  --in 03_variants/M3/mnv2_M3_int8full_calA.tflite \
  --out t2/models/mnv2/V2/mnv2_V2_s1001.tflite \
  --seed 1001 \
  --report t2/models/mnv2/reports/mnv2_s1001.json \
  --verify 20
```

Run multiple seeds:

```bash
M=mnv2

mkdir -p "t2/models/$M/V2" "t2/models/$M/reports"

for SEED in 1001 1002 1003 1004 1005; do
  python scripts/perm_engine.py \
    --in "03_variants/M3/${M}_M3_int8full_calA.tflite" \
    --out "t2/models/$M/V2/${M}_V2_s${SEED}.tflite" \
    --seed "$SEED" \
    --report "t2/models/$M/reports/${M}_s${SEED}.json" \
    --verify 20
done
```

Change `M` to `mnv1` or `yolov8n` to permute the other models. Use a different integer for each seed to produce a different deterministic permutation.

Optional partial permutation:

```bash
python scripts/perm_engine.py \
  --in input.tflite \
  --out output.tflite \
  --seed 1001 \
  --frac 0.5 \
  --report permutation_report.json \
  --verify 20
```

`--frac` controls the fraction of eligible permutation groups. Unsupported or frozen operators remain unchanged; check the report for permutation coverage.

## Variant Definitions

| Variant | Description |
|---|---|
| M0 | Baseline FP32 TFLite |
| M1 | Baseline INT8 TFLite |
| M4/M5 | Compiled Edge TPU |
| V0/M3 | Baseline INT8 TFLite |
| V1 | TVM-compiled V0 |
| V2 | V0 with seeded channel permutation |
| V3 | TVM-compiled V2 |

## Main Test 2 Scripts

- `perm_engine.py` — seeded channel permutation and verification.
- `make_variants_t2.py` — builds V0–V3 across seeds.
- `compile_tvm.py` — TVM compilation and native inference.
- `bench_pi.py` — Raspberry Pi benchmarking and output capture.
- `score_t2.py` — Test 2 scoring and result tables.

## Output

Test 2 artefacts are stored under `t2/`, including model variants, reports, manifests, benchmark outputs and results.

Do not modify the original Test 1 evidence or baseline M3 models.

## Copyright and Usage

**All Rights Reserved.**

Unless otherwise identified, the original scripts, documentation and
figures in this repository are proprietary project materials.

No general permission is granted to copy, modify, redistribute,
republish or commercially exploit these materials without prior written
permission from the relevant copyright holder.

Third-party software, models and other materials remain subject to their
respective licences and terms. The proprietary notice does not override
third-party rights.
