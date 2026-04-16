# 阶段 1 与阶段 2 工作流

本文档描述当前已经在 `perception` 模块中实现的、以标注为中心的伤口分割工作流。

## 目标
- 使用 MedSAM2 作为主预标注模型
- 使用 SAM2 作为对照基线
- 从外部标注工具导入人工精修 mask
- 对精修结果进行校验，并评估预标注的实用性
- 为后续正式训练构建高质量的伤口分割数据集

## 工作流
1. 从原始伤口图像构建 manifest。
2. 按患者级别划分 train、val、test，避免后续出现 patient leakage。
3. 运行 MedSAM2 预标注，保存 mask 和元数据。
4. 运行 SAM2 预标注，作为对照结果一并保存。
5. 将预标注结果送入外部标注工具，由人工进一步修订。
6. 将精修后的 mask 导回项目。
7. 对精修 mask 做校验并生成报告。
8. 比较 MedSAM2、SAM2 与最终精修 mask 的一致性。
9. 生成复核面板，便于标注 QA 和临床协作。

## 运行策略
- 在 Mac 上，建议使用 `device=auto` 或 `device=mps` 来验证整条工作流。
- 在 Linux + NVIDIA GPU 上，可以将同一套 wrapper 切换为 `device=cuda`，而不需要改动 manifest、导入、校验和复核逻辑。
- 如果本机缺少 PyTorch、后端库或 checkpoint，wrapper 会自动回退到基于 prompt 的占位 mask，从而保证工作流仍可安全测试。

## 环境拆分
- 使用一个共享的 `base` 环境来运行不依赖模型推理的工作流脚本。
- 使用独立的 `sam2` 环境运行 SAM2 推理。
- 使用独立的 `medsam2` 环境运行 MedSAM2 推理。
- 未来的 nnU-Net 训练建议继续单独放在自己的环境里，不要直接并入标注工作流环境。

推荐 conda 环境名：
- `wound-base`
- `wound-sam2`
- `wound-medsam2`

当前启动脚本默认通过 `conda run -n <env>` 执行对应命令，因此更适合在共享服务器上使用。

推荐直接使用以下启动脚本：
- `scripts/perception/segmentation/build_manifest.sh`
- `scripts/perception/segmentation/split_manifest.sh`
- `scripts/perception/segmentation/run_medsam2.sh`
- `scripts/perception/segmentation/run_sam2.sh`
- `scripts/perception/segmentation/import_refined.sh`
- `scripts/perception/segmentation/validate_refined.sh`
- `scripts/perception/segmentation/compare_preannotations.sh`
- `scripts/perception/segmentation/visualize_review.sh`
