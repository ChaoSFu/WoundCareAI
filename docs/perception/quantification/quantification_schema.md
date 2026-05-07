# Wound Quantification Schema

本文档定义 Phase 1 量化结果的推荐数据结构，供 JSON、CSV、后续数据库字段与报告模块复用。

## 1. Calibration JSON

建议每张图一份 calibration 记录。

```json
{
  "image_id": "08-02",
  "method": "semi_auto_dual_axis_l_ruler",
  "origin_point": [512.4, 913.2],
  "x_point": [818.5, 914.0],
  "y_point": [514.1, 602.8],
  "horizontal_real_mm": 50.0,
  "vertical_real_mm": 50.0,
  "horizontal_pixels": 510.1,
  "vertical_pixels": 495.3,
  "scale_x_mm_per_pixel": 0.098,
  "scale_y_mm_per_pixel": 0.101,
  "scale_diff_ratio": 0.0306,
  "ruler_angle_deg": 88.7,
  "quality_score": 0.92,
  "passed_scale_consistency": true,
  "passed_orthogonality": true,
  "created_at": "2026-05-07T14:30:00+08:00"
}
```

## 2. Measurement JSON

```json
{
  "image_id": "08-02",
  "mask_kind": "web_refined",
  "mask_path": "data/processed/segmentation/refined_masks_web/08-02.png",
  "measurement": {
    "area_px": 1824,
    "area_mm2": 12.66,
    "area_cm2": 0.1266,
    "perimeter_px": 214,
    "perimeter_mm": 17.83,
    "perimeter_cm": 1.783,
    "max_length_mm": 12.0,
    "max_width_mm": 8.0,
    "max_length_cm": 1.20,
    "max_width_cm": 0.80,
    "bbox_px": [120, 88, 176, 141],
    "rotated_rect_points": [[1, 2], [3, 4], [5, 6], [7, 8]],
    "centroid_px": [148.2, 113.6]
  },
  "calibration_ref": "08-02.calibration.json",
  "created_at": "2026-05-07T14:31:00+08:00"
}
```

## 3. CSV 推荐字段

建议汇总 CSV 至少包含：

```text
image_id,
mask_kind,
area_px,
area_mm2,
area_cm2,
perimeter_px,
perimeter_mm,
perimeter_cm,
max_length_mm,
max_width_mm,
max_length_cm,
max_width_cm,
scale_x_mm_per_pixel,
scale_y_mm_per_pixel,
scale_diff_ratio,
ruler_angle_deg,
quality_score,
created_at
```

## 4. 存储建议

建议目录：

- calibration JSON：
  `/Users/chao/code/codex/WoundCareAI/data/processed/quantification/calibration/`
- measurement JSON：
  `/Users/chao/code/codex/WoundCareAI/data/processed/quantification/measurements/`
- CSV 汇总：
  `/Users/chao/code/codex/WoundCareAI/data/processed/quantification/measurements.csv`

## 5. 口径约定

- `area_px`：mask 前景像素数
- `perimeter_px`：轮廓离散像素长度，仅用于调试与比对
- `perimeter_mm`：各向异性逐段积分的真实周长
- `max_length_cm`：旋转最小外接矩形长边
- `max_width_cm`：旋转最小外接矩形短边

这些口径一旦落地，后续不要随意更改。
