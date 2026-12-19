# 六组核心机制 controlled-v2.2

## 本次修复的依据

原 pilot 共 24 场，完成 9 场，循环中断 13 场，语义审查协议异常 2 场。controlled-v2.1 对原轨迹复评时 M1 的 002 病例从 CQCR 0.50 变为 0.00。两次冻结恢复探针各有 9/13 个候选动作通过校验（用户提供的汇总），提前与延后的语义质量和长程效果仍需验证。本轮预登记首次重复后的排序候选恢复，对全部四个自主问诊组统一启用。六组定义、冻结 Qwen SOP、病例参照、16 个字段和 25 问预算均沿用原研究。

1. 上一版上下文提示同时说没有提供患者答案，并要求此前患者答话消歧，还包含互不一致的范围枚举。新 `prior-reference-context-v4` 使用完整一致的提示，明确当前问句是证据，之前的答话仅解释指代。询问一般属性时不能由于缺少答案细节而漏计。新旧 CQCR 变动在真实检查点上通过逐问、逐属性审计定位。提示冲突是已确认的实现缺陷，具体哪句导致 002 差异仍需查看服务器产物。
2. 前一版把必要追问机会及其履行放在同一验证器中，后续问句与 CQCR 属性定位有冲突时整个机会丢失。新行为协议 `behavior-attribute-review/v3` 先按照冻结适用属性和澄清标准识别首个机会，再独立评估是否履行。链接失败保留机会和待核状态。逐组报告 none、needed、uncertain、missing 和校验异常。
3. 排序恢复候选逐个独立审核，同一候选审查协议失败可重试一次。重试失败仍可检查其余候选。只有通过校验才可进入实际问诊，保留失败类别、候选耗尽、恢复事件、每次模型调用及额外成本。
4. M2-P 的每个动作仍由医生自主选择。程序用冻结字段和规则核对合法编号、证据时序及必要采集动作完成状态。answered 必须有对应问题之后的患者话轮；独立评审只读取选中源动作、已见问答和处置理由，核对候选问句与源意图是否一致、handled/deferred/skipped 是否有依据。无法继续时可以明确待核或停止，不能把尚未处理的必需动作标为 interview_complete。没有隐藏参照、评价目录、独立评分结果或临床事实状态注入问诊。
5. 保留实际患者可见对话及内部执行轨迹，分别记录技术完成、预算耗尽、独立信息充分性、合理终止、可见结束陈述、内部收尾文案与待核交接字段。此前 M3 的 source_close 只在 trace 中保存，历史 M3 的内部交接不视为已经说给患者听。静态组亦没有额外终止陈述。新版保留冻结执行行为，分别报告两个层级，不将未发送的陈述补写进历史或新对话。所有实际医生询问保留前缀覆盖分或评分上下界。

## 指标口径

- CQCR 沿用已冻结每个目标的属性权重，先按目标内权重归一，再对适用目标等权平均。当前答话是否正确不改变医生实际询问的评分对象。技术失败后的后续缺失不算作漏问；已发生问句单列 prefix_cqcr 和上下界，主终点沿用原场次有效性规则。
- 已成立追问机会数 = 已履行 + 未履行 + 待核。没有后续问句的机会登记为未履行。已履行需要关联实际后续问句及对应属性，无法校验关联的机会仍在分母并计待核。召回点估计要求成立机会的履行状态完整，范围为已履行 / 全部成立机会至（已履行 + 待核）/ 全部成立机会。例：5 个机会，2 个已履行，2 个未履行，1 个待核，范围 40%–60%，点估计留空；机会本身未能确认的属性另列。
- 合理处理率保留有判定属性上的估计，另按全部适用属性给出下界与上界。例：6 个合理处理、2 个未处理、2 个未知，已判比例 6/8；全分母范围 6/10 至 8/10。
- 信息充分、合理结束均来自独立自动候选评审，等待临床复核；程序成功、实际可见结束、内部交接则来自记录。候选重复率与实际患者可见重复率单列。恢复成本为实际恢复作用域内的医生和审查调用，包含无效尝试。所有阶段保留各自 token 和耗时。
- M3 与 M3-static 使用旧冻结的同一套知识，按实际规则序列比较路径，并记录条件触发、复用、澄清、跳过、状态更正及交接字段。M2-P 新增的流程审查成本独立记录。

## 服务器执行

本地存在冻结 SOP 对照文件，但没有真实病例包、服务端检查点或对应推理服务。本地只使用合成数据验证，真实问诊试跑在授权服务器完成。以下命令在同一终端执行，固定新结果目录，旧结果只读。

```bash
repo=/data/code/WoundCareAI
cd "$repo" || exit
git fetch origin codex/wound-sop-research-v2 || exit
code="$(mktemp -d /tmp/woundcare-controlled-v22.XXXXXX)"
git worktree add --detach "$code" FETCH_HEAD || exit
py=/data/conda_envs/envs/wound-asr/bin/python
run="$code/scripts/interviews/sop_mechanism_v2.py"
audit="$code/scripts/interviews/sop_mechanism_v2_score_audit.py"
base="$repo/data/processed/interviews/sop_evaluation"
study="$base/core-interview-mechanism-v2/20261219-141556"
pilot="$study/pilot-4x6-cqcr-v2"
previous="$study/controlled-v2.1-20261219-165801/frozen-recheck"
targets="$study/frozen-case-targets.json"
comparison="$repo/data/processed/interviews/demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a"
revision='qwen-vl-wound | /data/models_home/qwen/Qwen3.6-35B-A3B | vLLM=0.24.0 | weights-revision=unverified'
out="$study/controlled-v2.2-$(date +%Y%m%d-%H%M%S)"
```

先无模型调用比较此前两份评估。校验相同冻结对话、目标和源报告后输出 002/M1 的逐问差异、属性加权贡献以及全部 24 场追问判定和错误统计。终端输出受控编号和统计，完整问题和证据留在服务器文件。

```bash
"$py" "$audit" --project-root "$repo" --pilot "$pilot" \
  --before "$pilot" --after "$previous" --out "$out/score-difference-v2-v3.json"
```

若还需用新版评审验证同一轨迹，执行以下冻结复评，再做同源对照。此步骤不产生新问答。

```bash
"$py" "$run" replay --mechanism-revision controlled-v2.2 \
  --project-root "$repo" --comparison-dir "$comparison" \
  --source "$pilot" --targets "$targets" --model-revision "$revision" \
  --llm-base-url http://127.0.0.1:8001/v1 --out "$out/frozen-recheck"

"$py" "$audit" --project-root "$repo" --pilot "$pilot" \
  --before "$previous" --after "$out/frozen-recheck" --out "$out/score-difference-v3-v4.json"
```

随后统一采用已登记早期策略重新运行 4 病例 × 6 组完整问诊，复用原试跑同病例的冻结开场。

```bash
"$py" "$run" run --phase pilot --mechanism-revision controlled-v2.2 \
  --repeat-recovery ordered_alternatives_first_repeat_v2 --reuse-openings "$pilot" \
  --project-root "$repo" --comparison-dir "$comparison" \
  --original-run-dir "$base/20261210-20261216-pair-v1" --targets "$targets" \
  --model-revision "$revision" --llm-base-url http://127.0.0.1:8001/v1 \
  --out "$out/pilot-4x6"

cat "$out/pilot-4x6/report.md"
```

若原病例包无法自动找到，在 run 增加 `--case-packet` 指向原文件。进程中断后使用相同参数、代码、模型及输出目录加 `--resume`。不自动启动 11 病例实验。

### 结果文件

原有 `report.md`、`report.json`、逐问/逐属性/逐事实 CSV、患者诊断、字段统计、配对报告、等预算曲线、人工复核候选和三个独立账本全部继续生成。新增分母、追问履行、阶段成本和状态轨迹写入相应表格和 JSON。两份 `score-difference-...` 私有审计文件保留对照版本、源哈希、逐问证据、匹配范围、属性权重与具体评分差异。评价输出仅用于开发研究，需后续人工语义核查。
