# Technical Repository and Project Inventory

**Project:** DNS_LASR --- Mitigation-by-Design Security Framework\
**Repository purpose:** Project archive, technical inventory and
research showcase\
**Environment record:** November 2026

------------------------------------------------------------------------

## Hardware Inventory

### Target computing platform

  Component                 Recorded specification
  ------------------------- ------------------------------
  Single-board computer     Raspberry Pi 5
  Memory                    8 GB
  Device operating system   Debian GNU/Linux 13 (Trixie)
  Kernel                    6.18.50+rpt-rpi-2712
  Architecture              AArch64
  Device Python             3.13.5

### Accelerator hardware

  Component         Specification
  ----------------- ------------------------------
  Accelerator       Google Coral USB Accelerator
  Runtime package   `libedgetpu1-std`
  Runtime version   `16.0tf2.18.1-1.trixie`
  Runtime library   `libedgetpu.so.1`

### Workstation and build platform

  Component                          Recorded specification
  ---------------------------------- -------------------------------
  Host operating system              Kali GNU/Linux Rolling 2026.3
  Host architecture                  x86_64
  Host kernel                        7.1.5+kali-amd64
  Host Python                        3.14.8
  Container platform                 Docker
  Docker version                     28.5.2+dfsg4
  Build container operating system   Ubuntu 22.04.5 LTS
  Container architecture             x86_64
  Container Python                   3.10.12

------------------------------------------------------------------------

## Software and Development Environment

### Main model build environment

Environment name: `venv_t1`

  Software     Version
  ------------ ---------
  Python       3.10.12
  TensorFlow   2.15.1
  NumPy        1.26.4
  Keras        2.15.0

### YOLO development environment

Environment name: `venv_yolo`

  Software      Version
  ------------- ---------
  TensorFlow    2.19.0
  NumPy         2.1.3
  Ultralytics   8.4.202
  ONNX          1.22.0
  Protobuf      5.29.6

### Edge TPU compilation environment

  --------------------------------------------------------------------------------------------------------
  Component                           Version / specification
  ----------------------------------- --------------------------------------------------------------------
  Edge TPU Compiler                   16.0.384591198

  Compiler architecture               x86_64

  Active compiler generation          Version 16.0

  Compiler distribution               Third-party release mirror

  Compiler archive SHA-256            `f9a97adbf2ff621d24a91721191264f2abc3c1db31e63d9a266d988f907269ce`
  --------------------------------------------------------------------------------------------------------

### Device inference software

  Component       Version
  --------------- ---------------------------------------
  LiteRT          ai-edge-litert 2.3.0
  Python          3.13.5
  NumPy           2.5.4
  Coral runtime   libedgetpu1-std 16.0tf2.18.1-1.trixie

### Test 2 --- TVM compilation environment

  --------------------------------------------------------------------------------------------------------------------------------
  Component                           Recorded specification
  ----------------------------------- --------------------------------------------------------------------------------------------
  TVM                                 0.14.0

  Target                              `llvm -keys=arm_cpu,cpu -mattr=+neon,+dotprod -mcpu=cortex-a76 -mtriple=aarch64-linux-gnu`

  Output                              AArch64 native shared libraries (`.so`)

  Pipeline                            V0 → V1; V0 → V2 → V3 (V3 compiled from V2)
  --------------------------------------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

## Model Artefact Inventory

The repository contains fourteen TensorFlow Lite model files, organised
into two model families with seven variants per family.

### MobileNetV2

  ---------------------------------------------------------------------------------------------------------------------------------------------------
  Variant       Description   Filename                              Size (bytes) SHA-256
  ------------- ------------- -------------------------------- ----------------- --------------------------------------------------------------------
  M0            FP32          `mnv2_M0_fp32.tflite`                   13,986,764 `ad2ec96d50c674289b0d53178c1e62c4f7d3ccbe7a18e1c8eb2712a34174cb1d`

  M1            FP16          `mnv2_M1_fp16.tflite`                    7,028,680 `edc192257fcfc7fd2f63893f999c242b82eb9a7593b68c36d0425f7cd8604309`

  M2            INT8 Dynamic  `mnv2_M2_int8dyn.tflite`                 3,788,944 `b8051810f1131a8cc7c344e0d291a62f84648d3438ae537a8e9fff2fc963e7b6`

  M3            INT8 Full --- `mnv2_M3_int8full_calA.tflite`           3,992,160 `9f4ce98630109ca0304a09404aacd10794fb1b6442c75e8ff4aee360f1be4745`
                calA                                                             

  M4            INT8 Full --- `mnv2_M4_int8full_calB.tflite`           3,992,160 `a7fcf4aabc37c6166ae66938c0a2135b8adcd12ef165556d7131d877dd8d295f`
                calB                                                             

  M5            Edge TPU ---  `mnv2_M5_edgetpu_calA.tflite`            4,252,288 `0e3c15956e31ba5dc4a8b6d01011186e1c45824a8fd8a039188ca506cafe0394`
                calA                                                             

  M6            Edge TPU ---  `mnv2_M6_edgetpu_calB.tflite`            4,252,288 `6affef66d592338445e2607c28cad989e94fc3e84425275a1db0116e1b1ae2f3`
                calB                                                             
  ---------------------------------------------------------------------------------------------------------------------------------------------------

### YOLOv8n

  ------------------------------------------------------------------------------------------------------------------------------------------------------
  Variant       Description   Filename                                 Size (bytes) SHA-256
  ------------- ------------- ----------------------------------- ----------------- --------------------------------------------------------------------
  M0            FP32          `yolov8n_M0_fp32.tflite`                   12,693,284 `7d884423cd616a16cb901a259a941b40df3c7806a13493bcee9a076a44ab8c36`

  M1            FP16          `yolov8n_M1_fp16.tflite`                    6,393,024 `7e091ecc9b1c84baef19e7b337e4ac51f9efa72f70ae5f993de4f2e43410f3a1`

  M2            INT8 Dynamic  `yolov8n_M2_int8dyn.tflite`                 3,326,152 `4f817c08d4f5121d63b527d8dc456c3a559768830e4913f8502471eeab36a972`

  M3            INT8 Full --- `yolov8n_M3_int8full_calA.tflite`           3,385,504 `6833e61d3ace82169d245a92ac25e3c9113c45ff4afe32d2248c2b7d7be5b337`
                calA                                                                

  M4            INT8 Full --- `yolov8n_M4_int8full_calB.tflite`           3,385,336 `e7a670695530da5c871b00f57433d43198a422cb143b9a24bd80ffe647699193`
                calB                                                                

  M5            Edge TPU ---  `yolov8n_M5_edgetpu_calA.tflite`            4,024,000 `98fccc8b4c8743090010ab8e95ebefb383591b9f29fa2ddcba832c401ef9a0af`
                calA                                                                

  M6            Edge TPU ---  `yolov8n_M6_edgetpu_calB.tflite`            4,024,000 `9cfa38c41e5e7edae5ba3490f8b9170009a77fb3ec03d26e0d83c66d5a454771`
                calB                                                                
  ------------------------------------------------------------------------------------------------------------------------------------------------------

**Total:** 14 model files --- seven MobileNetV2 and seven YOLOv8n
variants.

### Test 2 --- permutation and TVM artefacts

Test 2 uses the V0--V3 pipeline:

  Variant   Description
  --------- ------------------------------------
  V0        Test 2 baseline INT8 TFLite
  V1        TVM-compiled V0
  V2        V0 with seeded channel permutation
  V3        TVM-compiled V2

Test 2 includes MobileNetV1 and YOLOv8n models, TFLite variants,
compiled TVM `.so` libraries and JSON sidecars. These artefacts are
separate from the fourteen Test 1 M0--M6 models listed above.

------------------------------------------------------------------------

## Python Script Inventory

The repository includes the following Test 1 project scripts.

    No. Filename
  ----- -------------------------------------
      1 `analyse_artefact.py`
      2 `blob_search.py`
      3 `build_library.py`
      4 `build_variants.py`
      5 `compare_and_score.py`
      6 `compare_identity.py`
      7 `compare_reconstruction_outputs.py`
      8 `device_gate.py`
      9 `make_sets.py`
     10 `reconstruct_and_test.py`
     11 `score_stage8.py`

### Test 2 scripts

  -----------------------------------------------------------------------
  Filename                            Purpose
  ----------------------------------- -----------------------------------
  `bench_pi.py`                       Runs Test 2 inference on the
                                      Raspberry Pi and saves probe
                                      outputs.

  `score_t2.py`                       Scores Test 2 comparisons,
                                      including output agreement and
                                      tensor-difference metrics.
  -----------------------------------------------------------------------

**Updated script inventory:** 13 listed project scripts (11 Test 1
scripts and 2 Test 2 scripts).

------------------------------------------------------------------------

## Test 2 Supporting Data and Analysis Artefacts

Test 2 working artefacts include:

-   Compressed probe-output files (`*_outputs.npz`), containing 50 probe
    outputs per benchmark run.
-   Test 2 benchmark JSON results.
-   TVM native shared libraries (`.so`) and JSON sidecars.
-   Ghidra decompilation outputs for the examined MobileNetV1 V3
    library, including decompiled C-like source, kernel callback output
    and extracted read-only data.
-   Recovered weight-tensor analysis for the examined compiled library.

These are artefact types used in the Test 2 workflow; this inventory
does not imply that every intermediate or raw output is committed to the
repository.

------------------------------------------------------------------------

## Excluded Material

The following categories are intentionally outside the scope of this
repository:

-   Original image datasets and calibration image collections.
-   Temporary and scratch files.
-   Development virtual environments.
-   Extracted intermediate weight archives.
-   Reconstructed model files.
-   Compiler executable distributions and bundled libraries.
-   Temporary device-transfer archives.
-   Raw intermediate analysis outputs and working files.

Their exclusion keeps the repository focused on the selected model
artefacts, source scripts and figures.

------------------------------------------------------------------------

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

------------------------------------------------------------------------

## Inventory Summary

  Category                                         Quantity
  --------------------------------- -----------------------
  Test 1 model families                                   2
  MobileNetV2 model variants                              7
  YOLOv8n model variants                                  7
  Test 1 model files                                 **14**
  Test 1 Python scripts                                  11
  Test 2 Python scripts added                             2
  Python scripts listed                              **13**
  Test 2 model families recorded                          2
  Main hardware platform               Raspberry Pi 5, 8 GB
  Edge accelerator                    Coral USB Accelerator
  Active Edge TPU compiler                   16.0.384591198
  TVM version recorded for Test 2                    0.14.0

**End of repository inventory.**
