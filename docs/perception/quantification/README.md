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

量化功能已有独立页面，三个路由如下：

- `/`：项目总览主页
- `/segmentation`：上游分割标注与人工精修
- `/quantification`：Phase 1 量化工作台

### `/quantification` 当前已实现的功能

**图像管理**
- 图像列表侧边栏，展示每张图的状态标签（精修 / 已标定 / 已测量）
- 选中即自动加载原图 + `web_refined` mask（固定使用精修 mask，不再支持切换来源）

**画布交互**
- 单视口布局：工具栏 → 画布 → 结果条，一屏完成全部操作
- Ctrl/⌘ + 滚轮 或 双指捏合缩放（光标为锚点）
- 拖拽平移（左键按住拖动）
- 缩放/适配窗口按钮
- mask overlay 透明度调节
- 亮度调节（gamma LUT，有效提亮暗图阴影区域）

**标尺标定**
- 点击"标尺标定"进入标定模式，画布光标变为十字
- 依次点击 O 原点 → X 轴点 → Y 轴点（自动依序切换）
- 输入 O→X / O→Y 的真实毫米距离
- 三点放置完毕后自动计算标定参数（含 quality_score），无需手动触发
- 保存后图像上常驻显示标定点和轴线
- 可随时"退出"/"清除"或通过"重新标定"覆盖已有标定

**定量计算**
- 标定保存后"执行定量计算"按钮自动启用
- 后端调用 `web_refined` mask 计算面积 / 周长 / 最大长宽（cm²/cm）
- 结果以紧凑条带展示在画布下方
- 支持下载 JSON 结果文件

**上下文感知工具栏**
- 标定模式激活时主工具栏的"标尺标定"按钮自动隐藏，由标定子工具栏接管
- "执行定量计算"仅在标定已存在且未处于标定模式时显示
