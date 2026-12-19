# 伤口问诊临床概念审计与 V2 候选目录

## 代码审计

- `configs/interview_concepts.json` 提供 16 个 V1 概念。运行时用精确 ID 判断注册，`get_observations` 还会应用版本匹配的已保存评审。原始注册率须在这一步之前计算。候选 SOP 允许经来源和证据检查的未注册观察参与发现，保留其候选概念，正式输入还需已有字段及人工接受或修订。
- 最早的离线抽取已请求 `concept_id`，但允许 `unknown` 且未传入字段目录。当时也没有统一记录说话来源、断言、时段、问诊段及观察 ID。后来的代码逐步加入目录、来源和问诊元数据。以是否有问诊段元数据分组是一种格式识别方法，具体记录的版本及各结构字段是否存在分别保留。应重新核对历史统计中的 42 份、1,206 条、1,004 条已注册和 202 条未注册。已有分类汇总无需作为本次审计的目标。
- 当前观察和 SOP 代码已区分引文定位、来源和说话角色。新入口复用逐字定位和问诊分段逻辑，另行输出身份风险、引文歧义、短答上下文、时段与对象缺失。标记都用于定位复核，临床语义支持始终待审。
- 原子事实账本有断言、对象、时段、来源、证据、冲突等结构，接受已审核定义或显式授权的冻结研究目录。State Tracker 另行记录目标的采集状态和完整性。当前 M0–M3、M3-static、Qwen/Codex SOP 和 G0–G2 继续使用各自的冻结版本。V2 候选目录通过单独入口读取。
- 旧版观察迁移采用独立的 `normalized_observations.jsonl`。若原始 ID 可以安全显示则同时保留它，否则用批次、录音、行号和源文件哈希回查。规则只填可验证的结构信息。对语义、未知对象及自由文本时间保留待审状态和来源位置。

## 审计和复核口径

| 指标或材料 | 口径 |
| --- | --- |
| 原始注册率 | 原始 ID 精确落入 V1 的观察数 ÷ 已读取候选观察数。按格式、文件、录音、问诊和条目类型再分层。 |
| 规则提出 V1 映射候选的比例 | 自动分类为 `MAP_EXISTING` 且有目标的未注册观察 ÷ 已读取的未注册观察。人工确认的映射正确率另行记录。 |
| 问诊范围外候选 | 临床检查或客观观察、临床决策或交接、行政流程。以全部观察为分母。保留这些来源以供其他研究用途。 |
| 潜在重复 | 同一录音内的同对象、同类观察、同一逐字引文位置等信息一致时分组。所有成员继续保留。 |
| 临床审核 | V1 文件若存在，报告可验证的一般观察评审数。专家身份、专家确认正确率与临床审核完成率待核实。 |
| 分析单位 | 候选观察、录音和问诊分列。旧格式回推的单问诊标为投影。独立患者数和独立事实数留空。 |

**三个需要优先复核的边界**

1. 别名只提供字段候选。标为糖尿病史的“血糖偏高”进入范围冲突待核队列。词语匹配和探索 CSV 都保持候选。
2. 旧用药、当前用药、计划处理、已经实施的处理分别保存时段与来源。同一次问诊中的多个伤口需要稳定对象标识。未识别到对象时保留未知。
3. 有引文的“没有”仍可能无法判定对应哪个字段。短答的问句候选须来自同问诊段内最近八段的医生问句，且与回答字段对应。该窗口是工程审核线索，可在逐字证据复核时纠正。问句的模型断言仅登记为问题质量标记。

隐私检查包含项目已有的电话、证件和邮箱模式，并增加身份、候诊和医护称谓线索。标记可能漏掉无提示词的姓名，也可能把正常对话标为待审。审计对全部输出保留待复核和外传阻断状态。结果按受控文件保存，不包含原文、概括或自由文本审核意见，人工证据核查应在服务器完成。

## V2 候选字段

V2 继承 V1 的 16 个定义，另外提供八项讨论草案。生成的目录快照包含别名、属性、对象、时段、来源、证据要求及待审状态。适用性、充分性、追问规则和必问状态留空。

| 候选 | 优先审核的建模选择 |
| --- | --- |
| `history.other_conditions` | 作为多条病史事件保存，审核与糖尿病和高血压的重叠 |
| `history.vascular` | 分开病史自述、检查经历和客观结果，审核哪些信息进入问诊 |
| `history.procedure_hospitalization` | 建模手术与住院事件及其时间、伤口关系 |
| `care.treatment_history` | 建模既往处理事件和对象，审核与当前处理、换药经历的重叠 |
| `medication.history` | 比较独立字段和共用用药事件模型，后者通过时段区分 |
| `wound.associated_symptoms` | 审核伴随症状事件及其与疼痛、变化的边界 |
| `wound.closure_device` | 审核装置信息是处理属性、事件还是独立对象 |
| `care.mobility_function` | 审核与居家照护支持、疼痛功能影响的边界 |

下一阶段建议先让医护复核未注册观察和已注册样本，再审核字段定义、适用情景和充分性。指南出处、语料证据和专家决定在版本目录中分别登记。临床审核后才建立版本化转换，已确认的概念与子属性进入 `FactDefinition`，对象和证据进入账本，适用性、充分性和潜在澄清由经过独立评审的规则映射到 `FieldTarget` 和动作策略。比较旧版和新版 SOP 构建时，复用相同的对话模型、患者模拟、独立评估与病例划分，先检查患者及来源录音独立性。让困难和失败场次保留在分析中。

## 在服务器运行

```bash
source_project=/data/code/WoundCareAI
cd "$source_project" || exit
git fetch origin codex/wound-sop-research-v2 || exit
audit_code="$(mktemp -d /tmp/woundcare-concepts.XXXXXX)"
git worktree add --detach "$audit_code" FETCH_HEAD || exit

py=/data/conda_envs/envs/wound-asr/bin/python
base="$source_project/data/processed/interviews/sop_evaluation"
run_id="$(date +%Y%m%d-%H%M%S)"
out="$base/concept-audit-v1-$run_id"

"$py" "$audit_code/scripts/interviews/sop_concept_audit.py" \
  --project-root "$source_project" \
  --batch-id demo_2026_11_17_all \
  --catalog "$audit_code/configs/interview_concepts_v2_candidate.json" \
  --out "$out"

cat "$out/report.md"
```

如有逐条初审 CSV，再用一个新输出目录运行上述入口，同时增加 `--review-csv "/服务器上的受控路径/实际初审文件.csv"`。可用生成的 `exploratory_import_template.csv` 对照表头。核心列为 `observation_id` 或 `demo_id` 加 `annotation_item`，以及 `candidate_category` 和 `candidate_concept_id`。候选映射至现有字段时目标必填。也支持 `观察ID`、`录音编号`、`标注序号`、`候选分类`、`候选映射概念`。只填写实际已有判断的行，原始探索文件内自由文本和审核人字段留在原文件。

### 输出目录

| 文件 | 用途 |
| --- | --- |
| `report.md`、`corpus_statistics.json` | 审计汇总、分母、分层分布及来源问题 |
| `audit_manifest.json` | 输入、配置、代码及产物哈希。文件最后生成，表示产物齐全 |
| `data_quality_report.json` | 证据匹配、缺失信息、问题类型和隐私标记位置 |
| `normalized_observations.jsonl`、`concept_frequency.csv` | 旧版与新版的可追溯候选观察和概念频次 |
| `unmapped_concept_audit.csv`、`registered_sample_review.csv` | 未注册观察和已注册抽样复核 |
| `legacy_mapping_candidates.csv`、`extension_candidates.csv` | 历史映射及扩展候选复核 |
| `clinical_catalog_v2_candidate.json`、`clinical_catalog_review.csv` | 继承展开的候选目录和字段定义评审 |
| `field_necessity_review.csv`、`field_sufficiency_review.csv` | 适用性、临床必要性、采集充分性及必要追问复核 |

### 可选的旧版重新抽取

先任选一个通过基础来源检查的旧格式录音，用工作表登记该份脱敏稿的版本和人工隐私核查后再试抽取。规划命令可以省略 `--demo-id`，用来估算所有旧格式文件的分块数和输出上限。示例中的旧格式录音编号以审计结果为准。

```bash
legacy_demo=demo_001
plan="$base/concept-reextract-plan-$run_id"
"$py" "$audit_code/scripts/interviews/sop_concept_reextract.py" plan \
  --project-root "$source_project" --audit-dir "$out" --demo-id "$legacy_demo" --out "$plan"
```

`plan.json` 列出每份录音的基础请求数、转写字符数和无重试的输出 token 上限。以默认值估算，每个最多 40 段的首轮请求最多生成 5,000 tokens。实际计算成本还取决于模型输入、输出及分段重试。发现风险的录音应先在原工作台修订受控脱敏稿并重新审计。审核通过后，在该输出目录下的 `privacy_clearance.csv` 填写对应行的 `privacy_status=approved_for_local_reextraction`、审核人和审核时间，保留转写哈希。

```bash
"$py" "$audit_code/scripts/interviews/sop_concept_reextract.py" run \
  --project-root "$source_project" --audit-dir "$out" --demo-id "$legacy_demo" \
  --privacy-clearance "$plan/privacy_clearance.csv" \
  --llm-base-url http://127.0.0.1:8001/v1 --model qwen-vl-wound \
  --out "$base/concept-reextract-candidate-$run_id"
```

重新抽取沿用统一的本机抽取协议，可以提出目录外概念。产物保留旧标注、脱敏稿及本次协议的校验值，候选文件存入隔离输出目录。该目录下的抽取候选 JSON 包含语料引文，限服务器内复核。各文件的输出和拒绝量由最终清单记录。

## 验证与边界

使用合成数据测试两种标注格式、原始口径、候选分类、对象与时段、引文与语义、CSV 和人工状态隔离、隐私风险、独立重抽取输出及字节级复现。本地工作区缺少原始批次清单、脱敏转写及标注。真实分布、探索 CSV 的实际表头兼容性、真实本机模型抽取质量和医护复审都须在服务器核验。
