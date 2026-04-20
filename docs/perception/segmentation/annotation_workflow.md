# 标注工作流

本仓库支持两类标注工作流：

1. 轻量 Prompt 标注：通过仓库内置 Web 工具标注 box / 正点 / 负点，用于约束 SAM2 / MedSAM2 预标注。
2. 精修 Mask 标注：通过 CVAT、Labelme 等外部工具修订最终 mask，并导回仓库作为后续训练真值。

轻量 Prompt 标注不是最终真值，只用于降低预标注偏移和 mask 过大的问题。最终训练数据仍以人工精修 mask 为准。

## Prompt 标注 Web 工具

当自动 ROI + SAM2 分割区域过大，或扩展到正常皮肤、尺子、手套、背景布时，优先使用 Prompt 标注工具给模型明确约束。

启动方式：

```bash
scripts/perception/segmentation/launch_prompt_annotator.sh \
  --manifest data/processed/segmentation/manifest.csv \
  --prompts-json data/processed/segmentation/prompts/wound_prompts.json \
  --host 127.0.0.1 \
  --port 7861
```

浏览器打开：

```text
http://127.0.0.1:7861
```

服务器运行时推荐使用 SSH 端口转发：

```bash
ssh -L 7861:127.0.0.1:7861 fuchao@SERVER_HOST
```

标注原则：

- 每个主要伤口标 1 个紧框。
- 正点放在确定属于伤口的位置。
- 负点放在确定不属于伤口的位置，尤其是模型容易扩张的方向。
- 每张图建议 1 个 box、1 到 3 个正点、2 到 5 个负点。
- 当前阶段优先保证一个主伤口形成一块完整区域。

更完整的操作说明见：

```text
docs/perception/segmentation/prompt_annotation_web.md
```

用 prompt 重新运行 SAM2：

```bash
SAM2_CONDA_ENV=wound-sam2-official \
scripts/perception/segmentation/run_sam2.sh \
  --manifest data/processed/segmentation/manifest.csv \
  --output-manifest data/processed/segmentation/manifest_sam2_prompted.csv \
  --output-dir data/processed/segmentation/preannotations/sam2_prompted \
  --metadata-dir data/processed/segmentation/preannotations/sam2_prompted_metadata \
  --results-json data/processed/segmentation/preannotations/sam2_prompted_results.json \
  --device cuda \
  --checkpoint /home/fuchao/code/external/sam2/checkpoints/sam2.1_hiera_tiny.pt \
  --prompts-json data/processed/segmentation/prompts/wound_prompts.json \
  --overwrite
```

生成带 box / 正点 / 负点的 review panel：

```bash
scripts/perception/segmentation/visualize_review.sh \
  --manifest data/processed/segmentation/manifest_sam2_prompted.csv \
  --output-dir data/processed/segmentation/review_panels_sam2_prompted \
  --sam2-metadata-dir data/processed/segmentation/preannotations/sam2_prompted_metadata \
  --prompts-json data/processed/segmentation/prompts/wound_prompts.json
```

## 推荐实践
1. 为每张图像保持稳定不变的 `image_id`。
2. 先用自动 ROI 跑 SAM2，快速发现失败类型。
3. 对 mask 过大或定位错误的图像补充 box / 正点 / 负点。
4. 用 Prompt JSON 重新运行 SAM2 / MedSAM2 预标注。
5. 标注人员在外部工具中精修最终伤口轮廓，而不是重新从零开始描画。
6. 将外部工具导出的精修 mask 再导回仓库。
7. 在把精修结果作为训练数据前，先执行校验流程。
8. 使用对比报告评估 MedSAM2 或 SAM2 是否真正降低了人工标注成本。

## 说明
- MedSAM2 作为主模型，是因为它预计会更适配医学图像分割场景。
- SAM2 作为对照基线，用于量化医学适配带来的实际收益。
- 最终精修 mask 始终是真值来源。
- wrapper 层的设计目标是让 Mac 上的流程验证和 Linux/CUDA 上的正式运行共用同一套 CLI 和 manifest 契约。
- 推荐部署方式是“一个共享工作流环境 + 每个模型单独隔离环境”。
- 在服务器上建议优先使用 `conda` 管理这些环境，并通过仓库内置的启动脚本调用对应环境。
