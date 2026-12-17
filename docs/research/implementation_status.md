# SOP V2 实施状态

| 状态 | 内容 |
| --- | --- |
| 已实现 | 独立只读审计命令。按清单盘点录音、正式脱敏稿及候选标注，记录缺失元数据与现有审核口径。校验冻结比较材料。登记病例包、准备状态、运行报告和复评哈希，按保存的运行计划重算配对。可核对逐场检查点时汇总按事实 ID 匹配的得分变化。对已保存的评分失败场次，可启用采集评分引文的逐项复评。 |
| 已测试 | 使用本地冻结比较材料、合成病例回放索引和标准病例包运行审计。合成测试覆盖辅助文件、缺失分数、对话中断、复评关联和不一致参照。 |
| 初步实验支持 | 12 月 16 日双模型工程试跑已定位收尾、评分与证据字段问题。具体分母和差异见 [基线审计](current_state_audit.md)。 |
| 尚未验证 | 12 月 16 日 59 条配对事实的结构和计数已核验，原话与参考字段的语义仍待复核。006 引文复评待在原模型服务上运行。冻结与重算轨迹的差异仍需追溯。 |
| 待临床审核 | 适用字段、充分回答、必要补问和交接准则。新增知识片段与标准化患者设定。 |
| 后续开发 | 轨迹诊断、参照修订及自动评分校准、患者模拟评价、逐轮证据与可执行状态规则。使用少量回归病例验证后再增加正式实验组。 |

## 运行基线审计

在保存真实语料和实验结果的服务器执行。可将审计分支放在单独的检出目录，并用 `--project-root /data/code/WoundCareAI` 读取现有数据。输出路径应是未创建的新目录。

```bash
cd /data/code/WoundCareAI
/data/conda_envs/envs/wound-asr/bin/python scripts/interviews/sop_research_audit.py \
  --batch-id demo_2026_11_17_all --batch-id 20261210 \
  --out "data/processed/interviews/research_audit/$(date +%Y%m%d-%H%M%S)"
```

根据需要使用 `--evaluation-root` 指向其他结果归档，或用 `--comparison-dir` 指向冻结比较包。输出为 `research_inventory.json`、`data_quality_report.json`、`experiment_lineage.json` 和 `research_audit.md`。清单分别记录审计代码与数据目录所在项目的 Git 版本。事实配对统计中的重复轮次保留原计数单位。规则回放在本阶段登记版本和组别，重算针对现有双模型报告格式。

用 `--evaluation-root` 指向 12 月 16 日单轮目录，追加 `--case-id demo_003_e001 --case-id demo_011_e001`，可以列出两组逐事实的采集与终稿自动评分状态。历史评分仍需对照原话判断语义是否正确。`fact_flow` 按两组可比的事实 ID 计数，`record_credit_from_initial_chart` 单列已由既有病历支持的记录。
