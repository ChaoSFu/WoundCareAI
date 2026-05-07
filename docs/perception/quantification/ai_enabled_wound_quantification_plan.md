# AI-Enabled Wound Quantification 方案路线图

本文档用于统一管理伤口定量分析系统的设计、分阶段实施计划、输入输出契约与落地顺序，方便后续按步骤开发、验证和迭代。

当前目标不是一步到位追求“全自动”，而是先做：

- 高质量伤口分割
- 高精度半自动双轴标定
- 各向异性几何定量
- 结构化结果输出

一句话总结：

> 第一版优先实现临床可接受、精度可控、工程稳定的半自动定量系统；自动化增强和临床级几何校正放到后续阶段。

## 1. 总体目标

构建一套面向真实临床伤口照片的定量分析系统，支持：

- 根据伤口 mask 计算面积、周长、长径、短径等几何指标
- 使用 L 型直角尺进行双轴标定
- 输出结构化定量结果
- 支持后续对接临床报告、风险分析和时序追踪

目标形式：

```text
[Image]
    ↓
[Segmentation Model]
    ↓
[Mask]
    ↓
[Ruler Calibration]
    ↓
[Geometry Quantification]
    ↓
[Structured Wound Schema]
    ↓
[LLM Report / Risk Analysis]
    ↓
[Longitudinal Monitoring]
```

## 2. 推荐实施路线

整体分为 3 个阶段：

### Phase 1：Semi-Automatic Dual-Axis Calibration

第一版正式系统，优先解决“可用、稳定、精确”。

实现重点：

- 使用已有伤口分割结果
- 通过用户点击 L 型尺 3 个关键点完成双轴标定
- 计算面积、周长、长径、短径
- 输出 overlay + JSON + CSV

### Phase 2：Automatic Calibration Enhancement

在 Phase 1 稳定后增强自动化能力。

实现重点：

- 自动检测直角尺
- 自动检测刻度
- 多刻度拟合估计比例尺
- 标定质量评分

### Phase 3：Clinical-Grade Geometric Calibration

面向论文/专利/高精度临床系统。

实现重点：

- 透视矫正
- 局部尺度场
- 更严格的几何归一化
- 高等级定量分析

## 3. 当前强烈推荐的正式路线

当前最推荐的系统核心为：

```text
Semi-Automatic Dual-Axis Calibration
+ High-Quality Segmentation
+ Anisotropic Geometry Quantification
```

原因：

| 能力 | 评价 |
| --- | --- |
| 精度 | 高 |
| 工程可落地 | 高 |
| 临床可接受 | 高 |
| 开发难度 | 中 |
| 论文/专利价值 | 高 |

## 4. Phase 1 详细流程

### Step 1：输入数据

输入：

- 原始伤口图像
- 二值伤口 mask

mask 来源可为：

- SAM2
- MedSAM2
- nnU-Net
- Web 人工精修 mask

输出：

- `binary wound mask`

### Step 2：半自动直角尺标定

用户在 Web 页面中标 3 个点：

- `O`：直角尺原点
- `X`：水平方向参考点
- `Y`：垂直方向参考点

同时输入：

- `horizontal_real_mm`
- `vertical_real_mm`

推荐界面约束：

- `O` 必须是 L 型尺的直角交点
- `X` 必须落在水平尺上
- `Y` 必须落在垂直尺上
- 建议尽量选择较长标定段，例如 30 mm ~ 50 mm

### Step 3：双方向尺度计算

水平尺度：

```text
horizontal_pixels = distance(O, X)
scale_x_mm_per_pixel = horizontal_real_mm / horizontal_pixels
```

垂直尺度：

```text
vertical_pixels = distance(O, Y)
scale_y_mm_per_pixel = vertical_real_mm / vertical_pixels
```

输出示例：

```json
{
  "scale_x_mm_per_pixel": 0.098,
  "scale_y_mm_per_pixel": 0.101
}
```

### Step 4：Calibration Quality Control

这一部分非常重要，必须和标定结果一起输出。

建议检查：

1. `scale_x` 与 `scale_y` 一致性
2. 直角尺夹角是否接近 90°
3. 标定段是否过短
4. 质量评分是否超过阈值

建议输出：

```json
{
  "quality": {
    "scale_x_mm_per_pixel": 0.098,
    "scale_y_mm_per_pixel": 0.101,
    "scale_diff_ratio": 0.0306,
    "ruler_angle_deg": 88.7,
    "passed_scale_consistency": true,
    "passed_orthogonality": true,
    "quality_score": 0.92
  }
}
```

若质量过低，页面提示：

```text
Please recalibrate or retake image.
```

### Step 5：面积计算

输入：

- `mask`
- `scale_x_mm_per_pixel`
- `scale_y_mm_per_pixel`

计算：

```text
area_px = foreground pixel count
area_mm2 = area_px × scale_x × scale_y
area_cm2 = area_mm2 / 100
```

### Step 6：周长计算

推荐临床级实现方式：

- 先提取 mask 外轮廓
- 再对相邻 contour 点逐段积分

单段真实距离：

```text
d_mm = sqrt((dx × scale_x)^2 + (dy × scale_y)^2)
```

总周长：

```text
perimeter_mm = sum(all contour segments)
perimeter_cm = perimeter_mm / 10
```

说明：

- 不推荐 `perimeter_px × average_scale`
- 当前仓库中的 `estimate_perimeter()` 更适合作为粗略估计或调试参考
- 正式定量应以轮廓积分实现为准

### Step 7：最大长径 / 宽径

推荐使用：

```python
cv2.minAreaRect()
```

得到最小外接旋转矩形后，对每条边做各向异性换算：

```text
edge_mm = sqrt((dx × scale_x)^2 + (dy × scale_y)^2)
```

最终输出：

- `max_length_cm`
- `max_width_cm`

统一定义：

- `max_length_cm`：旋转矩形长边
- `max_width_cm`：旋转矩形短边

### Step 8：可视化输出

页面需要展示：

- 原图
- 半透明 mask overlay
- 测量框 / rotated bounding box
- 标尺标定点与标定线
- 定量结果卡片

建议结果卡：

```json
{
  "area_cm2": 0.52,
  "perimeter_cm": 3.31,
  "max_length_cm": 1.20,
  "max_width_cm": 0.80
}
```

### Step 9：结构化输出

最终建议输出 JSON：

```json
{
  "image_id": "08-02",
  "mask_path": "data/processed/segmentation/refined_masks_web/08-02.png",
  "measurement": {
    "area_px": 1824,
    "perimeter_px": 214,
    "area_mm2": 12.66,
    "area_cm2": 0.1266,
    "perimeter_mm": 17.83,
    "perimeter_cm": 1.783,
    "max_length_cm": 1.20,
    "max_width_cm": 0.80
  },
  "calibration": {
    "method": "semi_auto_dual_axis_l_ruler",
    "origin_point": [512.4, 913.2],
    "x_point": [818.5, 914.0],
    "y_point": [514.1, 602.8],
    "horizontal_real_mm": 50.0,
    "vertical_real_mm": 50.0,
    "scale_x_mm_per_pixel": 0.098,
    "scale_y_mm_per_pixel": 0.101,
    "scale_diff_ratio": 0.0306,
    "ruler_angle_deg": 88.7,
    "quality_score": 0.92
  }
}
```

## 5. Phase 2 设计目标

在 Phase 1 稳定后再做：

### 5.1 自动直角尺检测

目标：

- 自动定位 L 型直角尺区域

可选方法：

- YOLO
- RT-DETR
- 传统检测 + 形状约束

### 5.2 自动刻度检测

目标：

- 自动识别尺子刻度线

可选方法：

- 投影峰值检测
- 线段检测
- 小目标检测网络

### 5.3 多刻度拟合

目标：

- 不再依赖单段人工点击
- 通过多刻度回归提升标定稳定性

## 6. Phase 3 设计目标

用于高等级几何精度和研究扩展：

### 6.1 Homography / Perspective Correction

目标：

- 利用 L 型尺几何约束做透视校正

### 6.2 Local Scale Field

目标：

- 尺度不再是单一常数
- 支持位置相关的局部尺度估计

### 6.3 曲面 / 皮肤几何修正

远期方向：

- 针对非平面创面做几何修正

## 7. 与当前仓库的衔接关系

当前仓库已经具备：

- 分割结果产生与管理
- Web 标注与人工精修
- Polygon / mask 结构化保存

当前量化模块仍为占位：

- `/Users/chao/code/codex/WoundCareAI/src/perception/quantification.py`

现有可复用能力：

- 读 mask：`/Users/chao/code/codex/WoundCareAI/src/perception/segmentation/mask_io.py`
- bbox：`/Users/chao/code/codex/WoundCareAI/src/perception/segmentation/mask_io.py`
- 粗周长估计：`/Users/chao/code/codex/WoundCareAI/src/perception/segmentation/mask_io.py`
- Web 前端交互：`/Users/chao/code/codex/WoundCareAI/src/perception/segmentation/webapp/`

## 8. 第一阶段工程实施拆解

### 8.1 前端

在现有 Web 工具中新增：

- 标尺标定模式
- `O / X / Y` 三点点击
- 真实长度输入框
- 标定质量提示
- 测量结果卡片
- 结果 overlay 展示

### 8.2 后端

新增 API 或数据保存能力：

- 保存 calibration JSON
- 保存 measurement JSON
- 导出 measurement CSV

### 8.3 量化计算模块

在 `/Users/chao/code/codex/WoundCareAI/src/perception/quantification.py` 中实现：

- `compute_area_px(mask)`
- `compute_area_mm2(mask, scale_x, scale_y)`
- `compute_perimeter_mm(mask, scale_x, scale_y)`
- `compute_rotated_bbox(mask)`
- `compute_major_minor_axis_mm(mask, scale_x, scale_y)`
- `compute_calibration_quality(...)`
- `quantify_wound(...)`

### 8.4 输出结构

建议统一输出：

- `measurement.json`
- `measurement.csv`
- 可视化 overlay 图

## 9. 推荐开发顺序

### 第一阶段：立刻做

必做：

- 高质量 segmentation
- 半自动 dual-axis calibration
- 面积 / 周长 / 长宽计算
- quantitative analysis page
- JSON structured output

### 第二阶段：增强

- 自动 ruler detection
- 自动 tick detection
- calibration quality estimation

### 第三阶段：研究级扩展

- perspective-aware calibration
- local geometric correction
- clinical-grade quantitative analysis

## 10. 当前结论

当前最推荐的正式方案是：

```text
Semi-Automatic Dual-Axis Calibration
+ High-Quality Segmentation
+ Anisotropic Geometry Quantification
```

这条路线的优势是：

- 精度高
- 工程上最容易先做稳
- 临床可接受度高
- 容易形成论文与专利壁垒

因此：

> 第一版不要追求全自动，先把“高精度半自动双轴标定 + 高质量分割 + 各向异性定量”做成稳定闭环。

---

## 附录：配套文档

为方便后续分阶段实施，量化方案配套拆成以下 4 份 Markdown：

1. `/Users/chao/code/codex/WoundCareAI/docs/perception/quantification/README.md`
   - 文档导航与阅读顺序
2. `/Users/chao/code/codex/WoundCareAI/docs/perception/quantification/quantification_api_spec.md`
   - 标定与定量 API 契约
3. `/Users/chao/code/codex/WoundCareAI/docs/perception/quantification/quantification_schema.md`
   - measurement JSON / CSV schema
4. `/Users/chao/code/codex/WoundCareAI/docs/perception/quantification/quantification_implementation_checklist.md`
   - 工程实施 checklist 与里程碑拆解

这样后续就能把：

- 方案路线
- API 契约
- 数据结构
- 开发任务

分开管理，便于按步骤推进。
