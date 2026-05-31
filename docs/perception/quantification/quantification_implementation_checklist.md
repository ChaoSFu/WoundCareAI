# Wound Quantification Implementation Checklist

本文档用于把 Phase 1 方案拆成可执行工程任务，便于逐项开发、联调与验收。

## Milestone 0：方案冻结

- [x] 确认 Phase 1 只做半自动双轴标定，不追求全自动
- [x] 确认输入 mask 固定使用 `web_refined`（量化必须经过人工精修，不回退到 `sam2`）
- [ ] 确认面积 / 周长 / 长宽的计算口径
- [ ] 确认 calibration / measurement 输出 JSON schema

## Milestone 1：前端交互 ✅

目标：在独立量化页面实现完整的标尺标定与结果展示闭环。

- [x] 新增”标尺标定模式”入口（`quantCalibrationBtn`，进入后由标定子工具栏接管）
- [x] 支持点击 `O / X / Y` 三点（自动依序切换，三点到位后自动计算）
- [x] 支持输入 `O→X` / `O→Y` 真实毫米距离（`calibRealXInput` / `calibRealYInput`）
- [x] 页面常驻展示标定点（O/X/Y 彩色圆点）和轴线（虚线）
- [x] 计算并显示 `quality_score`，保存时写入标定 JSON
- [x] 结果以紧凑条带（`quant-result-strip`）展示在画布下方，含面积 / 周长 / 最大长宽
- [x] 固定使用 `web_refined` mask，移除 mask 来源切换按钮
- [x] 单视口布局：无需滚动，工具栏 → 画布 → 结果条一屏完成
- [x] Ctrl/⌘+滚轮 / 双指捏合缩放（光标为锚点）
- [x] 拖拽平移
- [x] 亮度调节（gamma LUT 实现，有效提亮暗图阴影）
- [x] 上下文感知工具栏（标定模式下隐藏无关按钮）

相关文件：

- `/Users/chao/code/codex/WoundCareAI/src/perception/segmentation/webapp/quantification.html`
- `/Users/chao/code/codex/WoundCareAI/src/perception/segmentation/webapp/quantification.js`
- `/Users/chao/code/codex/WoundCareAI/src/perception/segmentation/webapp/styles.css`

## Milestone 2：后端 API

目标：保存 calibration、触发 measurement、提供结果读取。

- [ ] `GET /api/quantification/{image_id}`
- [ ] `POST /api/quantification/{image_id}/calibration`
- [ ] `POST /api/quantification/{image_id}/measure`
- [ ] `GET /api/quantification/{image_id}/overlay`
- [ ] `GET /api/quantification/export.csv`

相关文件：

- `/Users/chao/code/codex/WoundCareAI/src/perception/segmentation/annotation_web.py`

## Milestone 3：核心量化实现

目标：在 Python 模块中真正算出量化结果。

- [ ] 实现 `compute_area_px(mask)`
- [ ] 实现 `compute_area_mm2(mask, scale_x, scale_y)`
- [ ] 实现 contour-based `compute_perimeter_mm(mask, scale_x, scale_y)`
- [ ] 实现 `compute_rotated_bbox(mask)`
- [ ] 实现 `compute_major_minor_axis_mm(mask, scale_x, scale_y)`
- [ ] 实现 `compute_calibration_quality(...)`
- [ ] 实现统一入口 `quantify_wound(...)`

相关文件：

- `/Users/chao/code/codex/WoundCareAI/src/perception/quantification.py`

## Milestone 4：结构化输出

目标：把 calibration / measurement 按统一 schema 落盘。

- [ ] 写 calibration JSON
- [ ] 写 measurement JSON
- [ ] 写汇总 CSV
- [ ] 生成可视化 overlay 图

建议目录：

- `/Users/chao/code/codex/WoundCareAI/data/processed/quantification/calibration/`
- `/Users/chao/code/codex/WoundCareAI/data/processed/quantification/measurements/`
- `/Users/chao/code/codex/WoundCareAI/data/processed/quantification/measurements.csv`

## Milestone 5：验证与质控

目标：确认第一版结果稳定可信。

- [ ] 准备一批代表性样本图
- [ ] 对同一张图重复标定，检查结果波动
- [ ] 对同一张图替换不同 mask，检查 measurement 敏感性
- [ ] 记录 `scale_diff_ratio` 与 `quality_score`
- [ ] 明确哪些图应提示“重新标定 / 重新拍摄”

## Milestone 6：Phase 2 预研

- [ ] 评估自动直角尺检测可行性
- [ ] 评估自动刻度检测可行性
- [ ] 评估多刻度拟合是否稳定优于人工点击

## 验收标准（Phase 1）

满足以下条件，可认为 Phase 1 形成稳定闭环：

- [ ] Web 端可完成 `O / X / Y` 标定
- [ ] 系统能稳定输出 area / perimeter / long axis / short axis
- [ ] 有 calibration QC 提示
- [ ] 结果可导出 JSON / CSV
- [ ] 对一批真实临床图可连续运行
