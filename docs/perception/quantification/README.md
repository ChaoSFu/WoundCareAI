# Wound Quantification Docs

本文档用于统一管理伤口定量分析模块的方案、接口、数据结构与实施清单。

## 阅读顺序

1. `/Users/chao/code/codex/WoundCareAI/docs/perception/quantification/ai_enabled_wound_quantification_plan.md`
   - 先看整体路线、Phase 1~3 分期与临床导向判断。
2. `/Users/chao/code/codex/WoundCareAI/docs/perception/quantification/quantification_api_spec.md`
   - 再看前后端如何交互、需要哪些接口。
3. `/Users/chao/code/codex/WoundCareAI/docs/perception/quantification/quantification_schema.md`
   - 明确 calibration / measurement 的落盘结构。
4. `/Users/chao/code/codex/WoundCareAI/docs/perception/quantification/quantification_implementation_checklist.md`
   - 按 checklist 逐项落地开发、联调与验证。

## 当前推荐实施范围

当前建议先完成 Phase 1：

- 高质量 wound mask
- 半自动双轴标定（O / X / Y）
- 各向异性面积 / 周长 / 长宽计算
- 结构化 JSON / CSV 输出
- Web 端可视化与质量控制提示

## 与现有模块的关系

- 分割与人工精修：
  `/Users/chao/code/codex/WoundCareAI/docs/perception/segmentation/annotation_workflow.md`
- Prompt 标注 Web 工具：
  `/Users/chao/code/codex/WoundCareAI/docs/perception/segmentation/prompt_annotation_web.md`
- 量化模块入口：
  `/Users/chao/code/codex/WoundCareAI/src/perception/quantification.py`


## Web 页面入口

量化功能当前已经有独立页面骨架：

- `/`：项目总览主页
- `/segmentation`：上游分割标注与人工精修
- `/quantification`：Phase 1 量化工作台

其中 `/quantification` 当前已经接入：

- 图像列表
- 原图预览
- mask 来源切换（优先 `web_refined` / 仅 `sam2`）
- overlay 透明度控制
- Phase 1 后续开发任务说明
