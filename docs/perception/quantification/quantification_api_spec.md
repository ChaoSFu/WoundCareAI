# Wound Quantification API Spec

本文档描述 Phase 1 量化能力建议新增的 API 契约。目标不是一次做全，而是先把“半自动标尺标定 + 结构化定量输出”这条主线打通。

## 1. 设计原则

- 标定与定量是独立步骤，但共享同一张图像和同一个 mask。
- API 返回值优先结构化，方便后续写 JSON、CSV 和报告。
- 标定质量控制结果必须和 measurement 一起返回。

## 2. 建议接口

### `GET /api/quantification/{image_id}`

用途：

- 获取当前图像的 calibration / measurement 结果
- 页面初始化时回显已有量化结果

返回示例：

```json
{
  "image_id": "08-02",
  "has_calibration": true,
  "has_measurement": true,
  "calibration": {},
  "measurement": {}
}
```

### `POST /api/quantification/{image_id}/calibration`

用途：

- 保存半自动双轴标定点与真实尺寸

请求体：

```json
{
  "origin_point": [512.4, 913.2],
  "x_point": [818.5, 914.0],
  "y_point": [514.1, 602.8],
  "horizontal_real_mm": 50.0,
  "vertical_real_mm": 50.0,
  "source_mask_kind": "web_refined"
}
```

返回：

- 计算后的 `scale_x_mm_per_pixel`
- `scale_y_mm_per_pixel`
- `quality`

### `POST /api/quantification/{image_id}/measure`

用途：

- 基于当前 calibration 和指定 mask 计算 measurement

请求体：

```json
{
  "mask_kind": "web_refined",
  "recompute": true
}
```

返回：

```json
{
  "image_id": "08-02",
  "mask_kind": "web_refined",
  "measurement": {},
  "calibration": {}
}
```

### `GET /api/quantification/{image_id}/overlay`

用途：

- 返回用于页面展示的定量 overlay 图
- 图上可叠加：mask、rotated bbox、长宽标签、标尺点

### `GET /api/quantification/export.csv`

用途：

- 导出所有已完成 measurement 的结构化汇总 CSV

## 3. 错误处理建议

### 标定错误

- 点缺失
- 标定段过短
- X / Y 与 O 重合
- 标定质量过低

返回示例：

```json
{
  "error": "calibration_quality_failed",
  "message": "Scale inconsistency is too high; please recalibrate."
}
```

### 定量错误

- 缺少 mask
- 缺少 calibration
- mask 为空

## 4. 与现有服务的衔接

建议在：

- `/Users/chao/code/codex/WoundCareAI/src/perception/segmentation/annotation_web.py`

中新增上述接口，先复用现有 Web 工具，不必另起新服务。
