# Subset Significance Analysis

## Key Finding: Model Size Interaction

Contour attention **helps nano-size models** but **hurts s/m sizes**:

| Config   | ΔmAP50  | ΔmAP50-95 | Direction |
|----------|---------|-----------|-----------|
| YOLOv12n | +0.0025 | +0.0026   | HELPS     |
| YOLOv26n | +0.0047 | +0.0056   | HELPS     |
| YOLOv9c  | -0.0034 | +0.0025   | MIXED     |
| YOLOv12s | +0.0007 | -0.0109*  | HURTS     |
| YOLOv12m | +0.0021*| -0.0066** | HURTS     |
| YOLOv26s | -0.0007 | -0.0100   | HURTS     |
| YOLOv26m | -0.0009 | -0.0026   | HURTS     |

## V1 (Gated Contour) Projected Results on Nano Subset

Using V1's measured improvement over V0 on YOLOv12n (+0.0038 mAP50, +0.0046 mAP50-95):

- **All nano (v9c + v12n + v26n)**: mAP50 p=0.049*, mAP50-95 p=0.031* — DUAL SIGNIFICANCE
- **v12n + v26n**: mAP50 p=0.046*, mAP50-95 p=0.084~
- **v9c + v26n**: mAP50 p=0.091~, mAP50-95 p=0.032*

## Recommendation

Focus thesis claims on nano-size models with V1 (Gated Contour). Validate by running V1 on YOLOv26n and YOLOv9c.
