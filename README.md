# AI-Enabled Digital Wound Assessment and Care Support Platform

这是一个面向研究与开发的仓库，用于构建 AI 辅助的伤口评估与照护支持平台。项目结合了计算机视觉、结构化临床表示、大语言模型和纵向分析，目标是为临床团队提供更稳定、更规范的记录与决策支持流程。

## 系统概览
平台由四个核心层组成：

1. **AI 感知模块（计算机视觉）**：负责分割、几何量化、组织成分分析和外观估计。
2. **结构化表示层**：基于 JSON 的伤口数据结构，用于统一观测结果和模型输出。
3. **LLM 模块**：在结构化结果基础上进行报告生成、照护建议和风险评估。
4. **纵向分析模块**：跟踪伤口在不同时间点和随访中的变化趋势。

## 架构示意（概念）
``` 
[Image Capture] -> [Perception Module] -> [Structured Wound Schema]
                                   -> [LLM Module] -> [Clinical Report]
                                   -> [Longitudinal Analysis] -> [Trends & Alerts]
                                              ^
                                              |
                                   [Human-in-the-loop Review]
```

## 关键模块
- **Perception**：包含伤口分割与测量相关的计算机视觉能力。
- **Schema**：用于结构化临床记录的数据结构和校验工具。
- **LLM**：用于报告生成与照护建议的模板和接口骨架。
- **Longitudinal**：用于伤口变化趋势分析的时间序列模块。
- **Clinical Integration**：面向人工复核、审计记录和安全部署的集成能力。

## 安装
1. 创建虚拟环境。
2. 安装依赖。

```bash
conda create -n wound-base python=3.11 -y
conda activate wound-base
pip install -r requirements.txt
```

## 环境策略
本项目推荐“工作流环境共用，模型运行环境隔离”的方式，以减少多模型共存时的依赖冲突。

- `base` 环境：用于 manifest 构建、数据集切分、精修 mask 导入、校验、对比和可视化复核
- `sam2` 环境：用于运行 SAM2 预标注
- `medsam2` 环境：用于运行 MedSAM2 预标注
- 未来的 `nnunet` 环境：用于正式训练和推理，不建议与标注工作流环境混用

推荐初始化方式：

```bash
conda create -n wound-base python=3.11 -y
conda activate wound-base
pip install -r requirements/base.txt

conda create -n wound-sam2 python=3.11 -y
conda activate wound-sam2
pip install -r requirements/sam2.txt

conda create -n wound-medsam2 python=3.11 -y
conda activate wound-medsam2
pip install -r requirements/medsam2.txt
```

[scripts/perception/segmentation](/Users/chao/code/codex/WoundCareAI/scripts/perception/segmentation) 下的启动脚本默认使用以下 conda 环境名：
- `wound-base`
- `wound-sam2`
- `wound-medsam2`

也可以通过以下环境变量覆盖：
- `BASE_CONDA_ENV`
- `SAM2_CONDA_ENV`
- `MEDSAM2_CONDA_ENV`
- `CONDA_EXE`

如果你不想走 conda，也可以继续显式指定 Python 路径：
- `BASE_PYTHON_BIN`
- `SAM2_PYTHON_BIN`
- `MEDSAM2_PYTHON_BIN`

## 项目结构
```
configs/          配置模板
data/             数据目录（原始、处理后、标注）
docs/             系统文档与数据规范
notebooks/        研究探索与演示
scripts/          预处理、评估与工作流脚本
src/              核心代码
  perception/     视觉模块
  schema/         数据结构与校验
  llm/            语言模型接口骨架
  longitudinal/   纵向追踪模块
  utils/          I/O、可视化和日志工具
tests/            测试代码
```

## 阶段 1-2：伤口分割标注工作流
当前仓库主要聚焦于 AI 感知模块中的早期标注工作流。现阶段目标是构建高质量的伤口分割数据集，为后续的 nnU-Net 正式训练、伤口测量、结构化记录和纵向跟踪打好基础。

### 为什么选择 MedSAM2 和 SAM2
- **MedSAM2** 作为主预标注模型，因为它更贴近医学图像分割场景，理论上更有机会降低人工修订成本。
- **SAM2** 作为对照基线保留，用于评估医学适配模型相比通用模型到底带来了多大收益。
- **人工精修 mask** 仍然是必须的，因为最终数据集和后续训练都需要高质量的人类确认结果作为真值。

### 当前范围
- 构建包含患者和随访信息的数据集 manifest
- 用结构化 prompt 运行 MedSAM2 和 SAM2 预标注
- 从外部标注工具导入精修 mask
- 对精修 mask 进行校验并生成报告
- 对比预标注结果与最终精修 mask 的一致性
- 生成用于 QA 和临床协作的可视化复核图

### 示例命令
```bash
scripts/perception/segmentation/build_manifest.sh \
  --image-root data/raw/wound_images \
  --output data/processed/segmentation/manifest.csv

scripts/perception/segmentation/split_manifest.sh \
  --manifest data/processed/segmentation/manifest.csv \
  --output data/processed/segmentation/manifest_split.csv \
  --seed 42

scripts/perception/segmentation/run_medsam2.sh \
  --manifest data/processed/segmentation/manifest_split.csv \
  --output-manifest data/processed/segmentation/manifest_medsam2.csv \
  --output-dir data/processed/segmentation/preannotations/medsam2 \
  --metadata-dir data/processed/segmentation/preannotations/medsam2_metadata \
  --results-json data/processed/segmentation/preannotations/medsam2_results.json \
  --device auto

scripts/perception/segmentation/run_sam2.sh \
  --manifest data/processed/segmentation/manifest_medsam2.csv \
  --output-manifest data/processed/segmentation/manifest_preannotations.csv \
  --output-dir data/processed/segmentation/preannotations/sam2 \
  --metadata-dir data/processed/segmentation/preannotations/sam2_metadata \
  --results-json data/processed/segmentation/preannotations/sam2_results.json \
  --device auto

scripts/perception/segmentation/import_refined.sh \
  --manifest data/processed/segmentation/manifest_preannotations.csv \
  --output-manifest data/processed/segmentation/manifest_refined.csv \
  --external-mask-dir data/external_annotations/refined_masks \
  --destination-dir data/processed/segmentation/refined_masks \
  --report-json data/processed/segmentation/refined_import_report.json

scripts/perception/segmentation/validate_refined.sh \
  --manifest data/processed/segmentation/manifest_refined.csv \
  --output-csv data/processed/segmentation/reports/refined_validation.csv \
  --output-json data/processed/segmentation/reports/refined_validation.json

scripts/perception/segmentation/compare_preannotations.sh \
  --manifest data/processed/segmentation/manifest_refined.csv \
  --output-csv data/processed/segmentation/reports/preannotation_comparison.csv \
  --output-json data/processed/segmentation/reports/preannotation_comparison.json

scripts/perception/segmentation/visualize_review.sh \
  --manifest data/processed/segmentation/manifest_refined.csv \
  --output-dir data/processed/segmentation/review_panels
```

wrapper 层已经做了硬件适配：在 Mac 上可以用 `auto` 或 `mps` 验证整条流程，在 Linux + NVIDIA GPU 上则可以切换到 `cuda` 并加载真实 checkpoint，而无需修改外围的数据工作流代码。

## 后续路线
- 增加数据接入流程和标注工具支持
- 定义正式模型接口和训练钩子
- 增加面向结构化 schema 的 LLM 提示与评估
- 建立临床验证流程和治理规范

## 声明
本项目仅用于科研和临床决策支持，不可替代专业医疗判断，也不代表已经获得监管批准的医疗器械能力。
