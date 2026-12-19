# 六组问诊机制 controlled-v2.1

后续修复见 [controlled-v2.2](sop_mechanism_controlled_v2_2.md)。保留本文的原协议与历史结果，复现旧命令时使用 173e0b7。

## 变量控制

六组沿用冻结 Qwen SOP、16 个字段及原病例参照。四个自主组共享同一重复门控、同一恢复触发策略、25 问预算与模型配置。M0 的输入只有角色和安全约束、可见对话及本次可用病历。M1 增加目录和通用策略，M2-R 增加文字 SOP，M2-P 再增加合法动作账本。M3-static 和 M3 执行同一冻结映射。动态状态仅在 M3 内供执行使用。历史计划、评审结果和检查点继续只读。

- 首次重复后恢复与纠错耗尽后恢复，共用候选生成、审查和停止规则。医生提供最多 3 个不同意图的排序候选；程序只校验并接受优先级最高的合法动作。候选问句、收尾和无恢复分开计数。首次方案在同一决策只触发一次，仍允许原有纠错继续。
- 语义审查异常在同一候选上单独重试一次；仍失败时登记 `repeat_guard`，区分格式和服务错误。医生输出失败有自己的阶段和诊断。若有早期收尾，照常由独立终止评审处理。
- M2-P 按冻结步骤、字段和采集或澄清意图登记动作。每个采集动作可问一次、澄清一次。已处理、完成澄清、待核及跳过的动作退出可选集合。条件澄清要求可见的同字段采集历史，医生模型依据 SOP 和问答判断实际条件。处理决定登记已见话轮及理由，结束登记独立理由。此实验只维护流程进度。

## 评价与分母

`doctor-question-coverage/prior-reference-context-v3` 保留冻结属性权重。问句含指代、时段提示或简短省略线索时，最多加入此前两条患者话轮供消歧。当前回答、未来话轮和参照答案不会出现在问句评分请求。评分仅选择医生问句片段作为证据。部位错误、时段错误、范围未明和无效编号单列。患者答错、拒答或不知道均由独立诊断处理。

CQCR 为每项目标的已询问属性权重占适用属性权重的比例，再按适用目标等权平均。例：疼痛的存在性、持续情况和程度各权重 1。问到存在性与程度计 2/3，重复询问不增加分数。若另一个目标完全覆盖，两个目标的 CQCR 为 5/6。若第三属性因评分故障无法判定，同场保留 5/6 至 1 的范围。若其他问句已有效覆盖同一属性，按有效证据确定覆盖结果，同时保留评分故障。覆盖目标、权重和参照哈希取自既有冻结文件。

`behavior-attribute-review/v2` 按提问、复用和交接、必要澄清、收尾分开，局部错误保留有效项目。已有效询问、合理复用和合理交接按属性取并集。报告列出已判属性数和适用属性数，未验证项目保留未知。必要澄清率记录经过验证的机会数，分母受真实可见答话影响。患者审查单独列出答非所问、无据、参照矛盾、前后矛盾、不当披露、遗漏细节、对象及时间错误，并复核开场允许披露的病例规则。诊断代码待人工审核。

医生候选重复率为归入重复的已判候选数除以有有效重复判定的候选数。患者可见重复率使用独立行为评审的有效问句分母。恢复率单列成功新问和接受收尾，另报异常中断和模型调用数。实际前缀 CQCR 包括中断前的问句，病例配对另在两组的共同实际问数上比较。按预算曲线分别给出已观察和可按终点延续的场次。技术中断缺失的后续问句不延续。既有主终点的缺分策略继续使用。

M3 与 M3-static 对照记录实际发出的规则序列、触发的条件问句、澄清、复用、跳过、状态更正及待核字段。两个序列相同表示该病例可见问诊动作未被动态状态改变。追踪成本、终稿生成成本、采集和记录判分及独立评价成本分列。

## 在服务器分三段执行

以下读取已有的 4 病例 × 6 组试跑。使用项目现有模型版本字符串，部署有变化时先核实版本。

```bash
repo=/data/code/WoundCareAI
cd "$repo" || exit
git fetch origin codex/wound-sop-research-v2 || exit
code="$(mktemp -d /tmp/woundcare-controlled.XXXXXX)"
git worktree add --detach "$code" FETCH_HEAD || exit

py=/data/conda_envs/envs/wound-asr/bin/python
run="$code/scripts/interviews/sop_mechanism_v2.py"
probe="$code/scripts/interviews/sop_mechanism_v2_repeat_probe.py"
base="$repo/data/processed/interviews/sop_evaluation"
study="$base/core-interview-mechanism-v2/20261219-141556"
pilot="$study/pilot-4x6-cqcr-v2"
targets="$study/frozen-case-targets.json"
comparison="$repo/data/processed/interviews/demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a"
revision='qwen-vl-wound | /data/models_home/qwen/Qwen3.6-35B-A3B | vLLM=0.24.0 | weights-revision=unverified'
out="$study/controlled-v2.1-$(date +%Y%m%d-%H%M%S)"
```

1. 冻结对话复评与失败归因。

```bash
"$py" "$probe" audit --source "$pilot"
"$py" "$run" replay --mechanism-revision controlled-v2.1 \
  --project-root "$repo" --comparison-dir "$comparison" --source "$pilot" \
  --targets "$targets" --model-revision "$revision" \
  --llm-base-url http://127.0.0.1:8001/v1 --out "$out/frozen-recheck"
cat "$out/frozen-recheck/report.md"
```

2. 在原本发生循环中断的同一决策，比较首次拒绝后的早期恢复和保存的多次纠错之后的恢复。配对固定已接受历史、病历、预算、模型与种子；两条件在可见拒绝记录与已发生纠错成本上不同。冻结探针只验证下一动作，后续策略表现看新试跑。

```bash
"$py" "$probe" probe --timing paired --project-root "$repo" \
  --source "$pilot" --comparison-dir "$comparison" \
  --out "$out/repeat-timing-probe.json"
```

3. 盲审可用的新问句、收尾和门控误判后，登记一个策略并对六组一起重跑。示例采用早期恢复，若采用晚期恢复，将变量改为 `ordered_alternatives_v1`。四组共享这项设置，沿用原四例的模拟开场。所有输出目录独立。若进程中断，用相同的参数、模型、提交和 `--out` 加 `--resume` 恢复。

```bash
recovery=ordered_alternatives_first_repeat_v2
"$py" "$run" run --phase pilot --mechanism-revision controlled-v2.1 \
  --repeat-recovery "$recovery" --reuse-openings "$pilot" \
  --project-root "$repo" --comparison-dir "$comparison" \
  --original-run-dir "$base/20261210-20261216-pair-v1" --targets "$targets" \
  --model-revision "$revision" --llm-base-url http://127.0.0.1:8001/v1 \
  --out "$out/pilot-4x6"
cat "$out/pilot-4x6/report.md"
```

## 产物

`report.md` 和 `report.json` 记录配对差、按病例的有效分母、错误分布、阶段成本与等预算结果。CSV 包括 `question_level_scores.csv`、`component_level_scores.csv`、`fact_coverage_scores.csv`、`patient_diagnostics.csv`、`field_statistics.csv`、`case_comparison.csv`、`matched_question_budget.csv` 和 `scoring_review_candidates.csv`。三个独立账本为 `reference_fact_ledger.json`、`question_coverage_ledger.jsonl`、`observed_clinical_fact_ledger.jsonl`。逐轮快照和门控记录位于 `turn_state_snapshots.jsonl` 和 `repeat_and_execution_diagnostics.jsonl`。受控检查点保存完整证据，包含对话或临床事实的文件应留在服务器。

评估目录是研究开发候选。重评前冻结适用属性与公式，重评后抽审错误、医生问句范围、患者披露和 M3 路由。合成测试覆盖工程链路，真实病例结果由服务器产生。11 病例扩大实验另行确认。
