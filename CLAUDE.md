# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Fork of Ultralytics YOLO (v8.4.2) with custom **contour-based attention mechanisms** (CBAM) for a thesis project. The key modification adds OpenCV-based contour detection as a spatial attention hint within YOLO detection heads, targeting improved object detection (e.g., glaucoma detection in `GlaucomaYOLO_resized/` dataset).

## Common Commands

```bash
# Install in development mode
pip install -e .

# Install with dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest tests/

# Run a single test file
pytest tests/test_python.py

# Run a specific test
pytest tests/test_python.py::test_predict

# Run with verbose output and no doctest
pytest tests/test_python.py -v --override-ini="addopts="

# Lint with ruff (line length 120)
ruff check ultralytics/
ruff format ultralytics/

# CLI usage
yolo predict model=yolo11n.pt source=image.jpg
yolo train model=yolo11n.pt data=coco8.yaml epochs=100
yolo val model=yolo11n.pt data=coco8.yaml
```

## Architecture

### Engine Layer (`ultralytics/engine/`)
Core training/inference pipeline. All model types share these base classes:
- `model.py` — Base `Model` class; entry point for `YOLO(...)` API
- `trainer.py` — Training loop (mixed precision, multi-GPU, callbacks)
- `validator.py` — Validation with metrics
- `predictor.py` — Inference pipeline
- `exporter.py` — Export to ONNX, TensorFlow, OpenVINO, CoreML, etc.

### Model Definitions (`ultralytics/models/yolo/`)
`model.py` contains the `YOLO` class which auto-selects task-specific trainer/validator/predictor via `task_map`. Each task (detect, segment, classify, pose, obb) has its own subdirectory with train/predict/val implementations.

### Neural Network Modules (`ultralytics/nn/`)
- `tasks.py` — Model construction from YAML configs; `parse_model()` builds the PyTorch model from YAML layer definitions
- `modules/block.py` — Building blocks (C3k2, SPPF, C2PSA, etc.) — **also contains the custom CBAM/ChannelAttention/SpatialAttention classes**
- `modules/conv.py` — Convolution variants (Conv, DWConv, etc.) — has an upstream CBAM class that is overridden by the one in block.py
- `modules/head.py` — Detection/segmentation/pose heads

### Model YAML Configs (`ultralytics/cfg/models/`)
Model architectures are defined as YAML files. The custom attention configs are:
- `v9/yolov9c-contourcbam.yaml`, `v9/yolov9c-contourcbam-kornia.yaml` — the proposed module (`ContourCBAM`, Kornia backend) at P3, P4 and P5; the `-p3`, `-p4` and `-p5` variants use it at that level only
- `v9/yolov9c-contourcbam-gpu.yaml` — the same with the GPU backend
- `v9/yolov9c-stdcbam.yaml`, `v9/yolov9c-coordatt.yaml` — comparison modules (standard CBAM, coordinate attention)
- `12/yolo12-contourcbam-{kornia,gpu}.yaml`, `26/yolo26-contourcbam-{kornia,gpu}.yaml` — the proposed module on YOLO12 and YOLO26
- `11/yolo11{n,s,m}-cbam.yaml` — the earlier YOLO11 nano/small/medium configs

These insert the attention modules after the P3/P4/P5 outputs in the detection head before the final `Detect` layer.

## Custom Attention Mechanism (Key Modification)

The contour-based attention is implemented in two locations:
1. **`modified_yolo.py`** (standalone version) — reference implementation with all classes
2. **`ultralytics/nn/modules/block.py`** (integrated) — production version used by the framework

Three modules work together:
- **`ChannelAttention`** — AdaptiveAvgPool + AdaptiveMaxPool → MLP → sigmoid. Weights initialized to zero so output starts at 0.5.
- **`SpatialAttention`** — Converts feature maps to grayscale → GaussianBlur → Canny edge detection → `cv2.findContours` → filled contour mask. Multi-scale conv branches (kernels 1,3,5) refine the mask. Initialized to output zero (identity behavior).
- **`CBAM`** — Combines both: additive channel attention residual (`x + x * ca(x)`) followed by spatial attention. Designed for stable training from initialization. `ContourCBAM` is an alias of this class and the name to use in new configs; `StandardCBAM` is the original Woo et al. module.

**Important**: `compute_contours` has three backends, chosen by the YAML args `[use_gpu_contours, ratio, variant, use_kornia]`: OpenCV on the CPU (the default; it slows down training), GPU, and Kornia (`[False, 16, 0, True]`; falls back to GPU if `kornia` is not installed). The contour step is detached from the computation graph, except in the differentiable variants 11 and 12. This is intentional for the thesis.

### How CBAM integrates with model parsing
In `ultralytics/nn/tasks.py`, `parse_model()` has a special case for the attention modules (`CBAM`/`ContourCBAM`, `StandardCBAM`, `SEAttention`, `ECAAttention`, `SimAMAttention`, `CoordAttention`, `GAMAttention`): it sets `c1 = c2 = ch[f]` (channel passthrough) and puts them before the YAML args. The CBAM import comes from `ultralytics.nn.modules.block` (not `conv`), so the contour-based version is used.

## Code Style
- Line length: 120 characters
- Linting: ruff
- Formatting: ruff format, yapf (PEP8-based)
- Docstrings: Google style, formatted with docformatter
- Import sorting: isort (line_length=120)
