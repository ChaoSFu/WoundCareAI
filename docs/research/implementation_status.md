# SOP V2 实施状态

## 原子事实与自适应 SOP 研发顺序

四例中静态清单与动态 M3 的采集及终稿正确计数相同，静态清单少 49.2% 全链路 token。其角色是采集、成本和最短有效问诊路径的工程基线。新的收益应表现为减少重复提问、保留同一事实的时间和对象、提升有证据的记录。冻结 Qwen SOP、历史参照和 42 份开发录音的使用范围继续按原方案保存。用户提案记录了早期两条件探针的 24 次失败请求，服务端的原始响应和实际请求在当时没有逐请求哈希，本轮单独核验请求机制。

| 阶段 | 实施与使用条件 |
| --- | --- |
| A 纠错机制 | 服务器 `008ffe9` 的四例 2×2 探针已完成，16 个决策、48 次请求全部耗尽，0 个候选动作。逐次种子导致每例每条件有 3 种请求哈希，但各条件助手文本和解析哈希均只有 1 种。保留失败结果，转入记录实验。温度与服务端内部行为未验证。 [服务端审计](current_state_audit.md#冻结决策-22-服务端纠错对照) |
| B 原子事实账本 | 独立模块保留患者、伤口和未识别对象，事件发生时间与临床时态独立。不同时间的事实共存，未知细节及冲突保留，明确更正经语义审核后替代旧事实，旧来源可追溯。抽取输入限可见患者话轮、适用病历及已批准字段定义。引文位置和语义复核独立。 |
| C 记录消融 | 已实现 010、009、006、004、011 五例、三组冻结对照入口与共同结构化评分。G0 使用原档案，G1/G2 共用抽取。病例原文及事实审核包保存在服务端受控目录。真实结果待运行。缺失终稿诊断独立保存实际新响应、解析与字段级错误、局部修复。 |
| D 复用与自适应 | [A1–A3 设计](adaptive_sop_design.md) 已细化。将已审核的复用条件接入独立 A1 原型后，按静态顺序比对覆盖和问数。A1 实际执行及后续 A2 补问与 A3 场景适用性待记录对照、开发门槛和临床规则审核。 |
| E、F 评估与分母 | 审计输出真实计划、尝试、程序完成、阶段完整和部分评分、共同有分病例及实际配对集合，并报告缺分边界。11 例中 7 例在四组都有终稿覆盖分，其中 006 M1 有终稿分但问诊阶段失败。要求四组同轮均程序完成并取得采集与终稿双评分时共有 6 例。费用按归档角色调用分别计入问诊、状态、终稿、患者模拟和评审。 |

### M2 冻结决策 2×2 对照

R0 为原 JSON 纠错和固定种子，R1 为原 JSON 纠错和预设的逐次种子，R2 为显式多轮纠错和固定种子，R3 为显式多轮纠错和逐次种子。四条件各获得相同历史和首次被拒动作，每条件最多 3 次请求。R1 与 R3 使用同一套按场景种子和重试序号计算的规则。消息条件比较原反馈与增加被拒 assistant 消息及不同询问意图要求的多轮反馈组合。首个历史拒绝只有已解析 JSON，后续显式纠错使用服务返回的助手文本，作为独立 assistant 消息发送。无可用助手文本时将该次标为回退。患者和评分服务不参与探针。请求和响应的哈希、格式及重复校验结果输出到新目录。只有人工核对实际询问意图或结束合理性后，候选动作才可计为成功。同义改写和未能判断的案例列为各自结果。

```bash
root=/data/code/WoundCareAI
base="$root/data/processed/interviews/sop_evaluation"
py=/data/conda_envs/envs/wound-asr/bin/python
out="$base/core-mechanism-pilot-m2-factorial-v1"
git -C "$root" fetch origin codex/wound-sop-research-v2
checkout=$(mktemp -d /tmp/woundcare-sop-factorial.XXXXXX)
git -C "$root" worktree add --detach "$checkout/code" FETCH_HEAD
"$py" "$checkout/code/scripts/interviews/sop_core_retry_factorial.py" run \
  --source "$base/core-mechanism-pilot-4x5-v1" --out "$out"
cat "$out/retry_probe_factorial_report.md"
```

中断可用相同路径加 `--resume`。`retry_request_diagnostics.json` 的 `request_sha256`、`response_sha256`、`content_sha256`、`parsed_output_sha256` 分别标识 HTTP 请求字节、HTTP 响应字节、助手文本和规范化解析结果。相同正文并不构成服务缓存的证据。`review/intent_cases.json` 是本机语义审核材料，条件映射单独保存。已取得候选动作时，在 `review/intent_decisions.csv` 填写 `distinct_reasonable_ask`、`reasonable_finish`、`paraphrase`、`inappropriate` 或 `unclear` 和审核人，再通过 `review` 子命令另存结果。若四个决策点仍无改善，保留结果并完成记录机制研发。温度比较另作独立探索。

### 终稿与复用的开发目标

010 按相同事实比较引文与终稿，对历史既往/当前用药、糖尿病对象、过敏确定性和伤口处理引用做独立审核。JSON 格式失败另登记解析、结构和字段错误，不从缺失档案追造模型原文。候选事实经过引文位置校验后可以保留为待评内容。临床确认需要单独的语义审核。

完成纠错探针后，可从原 44 场只运行三场缺失终稿的生成诊断。首次请求使用原终稿提示；已解析且仅个别条目格式无效时，修复请求针对无效行编号，程序复用其他原始条目。解析或整体格式失败时使用显式纠错反馈。实际新响应及修复请求保存在服务器私有检查点，结果用于诊断生成链路。

```bash
"$py" "$checkout/code/scripts/interviews/sop_clinical_record_diagnostics.py" \
  --source "$base/core-four-arm-full-11-record-v2" --out "$base/core-g0-generation-diagnostics-v1"
cat "$base/core-g0-generation-diagnostics-v1/report.md"
```

记录对照应冻结同一病例、同一对话及同一采集评分，先定义可比的语义、对象、时间和引文评分规则。G2 的工程目标为证据支持覆盖率高于 G0 至少 10 个百分点、终稿生成率 100%，无据内容和时间及对象错误均无增加。A1 的工程目标为采集下降不超过 3 个百分点、平均提问至少减少 20%，且关键字段遗漏无增加。关键字段及必要补问、合理交接需经医护定义和审核，缺失审核结果留空。未达门槛时保留完整结果，开发目标仅用于进入下一研发阶段。

### G0/G1/G2 五例冻结终稿对照

配置 `sop_atomic_record_pilot_config.json` 固定原 44 场中的 M3 第一轮 010、009、006、004、011，不改变问答、参照、采集盲评。G0 使用已保存原终稿及原生成阶段成本；G1/G2 对每例共用一次抽取（6000 token 上限），只允许冻结 SOP 中现有工程字段定义、明确对象和可见患者/既往资料，紧邻的医生问句仅解释短答。患者与当前伤口为独立登记的研究对象，未识别对象保持未知。此工程目录待临床语义审核，无法用于批准新的复用或跳过临床规则。

三组统一将结构化条目投影为 `sop-common-structured-record/v1`，摘要均不参加本轮主对照。原子事实额外元数据及审核状态保存在原生记录。独立评分 v2 对三组重新评，新增共同的保守门槛：已知参照时段或对象范围不能通过缺失限定获得证据支持的正确计数。分开汇总明确不匹配和限定信息缺失，原 v2 结果作为敏感性记录保留。自动证据支持正确属于候选内容评价，临床确认状态仍待审核。历史旧全文分数保留原值，不与新评分口径混合。

```bash
root=/data/code/WoundCareAI
data="$root/data/processed/interviews"
base="$data/sop_evaluation"
py=/data/conda_envs/envs/wound-asr/bin/python
git -C "$root" fetch origin codex/wound-sop-research-v2
checkout=$(mktemp -d /tmp/woundcare-atomic-record.XXXXXX)
git -C "$root" worktree add --detach "$checkout/code" FETCH_HEAD
"$py" "$checkout/code/scripts/interviews/sop_clinical_record_study.py" \
  --source "$base/core-four-arm-full-11-record-v2" \
  --comparison-dir "$data/demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a" \
  --out "$base/core-atomic-record-pilot-5x3-v1"
cat "$base/core-atomic-record-pilot-5x3-v1/report.md"
```

相同目录加 `--resume` 从保存的阶段产物续跑；部分抽取、生成失败和评分失败均按真实状态记录。`report.json` 包含分母、逐事实配对关系和代价；`review/<case_id>/fact_review.json` 保留供本机审核的原参照、冻结采集引文及其上下文、各组结构化记录及评分，优先复核 010。模型调用成本分别保留原 G0 归档生成、共享抽取、各组生成和评分；G1/G2 的可部署代理成本各自分摊一次抽取。无据率受条目数量和粒度影响，同时报告出现无据陈述的场次数。完成这轮真实结果后再锁定 A1 的复用规则与工程实验。

## 四组核心实验

| 状态 | 内容 |
| --- | --- |
| 已实现 | M0 最小问诊提示、M1 字段和通用策略、M2 冻结 Qwen 文字流程、M3 基于原步骤和状态的确定性执行。四组共用一次开场，随后各自产生问答。记录生成在结束后执行，采集与记录独立评分。 |
| 已测试 | 锁定实际 Qwen 文件和 16 字段。全源映射在无澄清触发时走 17 个提问回合，全部触发时走 25 个，均包含末尾核对。用实际冻结文件和 SP01、SP02 病例包完成 8 场离线模拟，验证 2 次共享开场、M0 提示隔离、独立评分、累计曲线、成本统计、试跑验收和中断续跑。模型响应来自测试脚本。 |
| 基线与科研解释 | 旧配对结果照常使用原评分协议。新对照统一独立评分，单列 M1−M0、M2−M1、M3−M2 和 M3−M0。M3 的源顺序、条件谓词与停止交接是组合干预。 |
| 服务器试跑 | 004、011 的 8 场已完成问诊，复评补齐全部终稿评分，2/2 病例达到同轮四组双评分验收。M3 合计采集 15/16，M2 为 7/16。按 M2 实际停止的回合数核对，两组各 7 条。下一轮为 11 例、44 场的四组开发对照。 [服务器试跑审计](current_state_audit.md) |
| 医护待审核 | 语义可用性、事实粒度、关键事实、充分回答和必要补问。当前结构与合成测试属于工程验证。 |

## 四组全批后的机制研究

`ddeaf96` 全批 11 例、44 场已记录。44 场有采集分，43 场完成，38 场有证据支持的完整终稿覆盖。M2 全部循环保护停止，M3 全部带未决字段交接。当前阶段优先进行机制排查，历史病例参照和冻结 Qwen SOP 保持原始版本。详情见 [全批结果](current_state_audit.md#11-例四组开发对照)。

| 任务 | 当前状态 |
| --- | --- |
| A、D、E、F 原场次审计 | 服务器已审计全部 44 场。按 M2 实际停止点，累计正确采集为 M2 21 条、M3 16 条，M3 后续新增 43 条。M3 发生两次条件澄清、零次复用，59 条正确采集中 58 条首次有效评分引文在基础采集问答后。11 场 M2 均缺被拒绝的模型输出。 |
| E 终稿缺分 | 服务器完成 `073de08` 缺分复评后，仍有 38/44 场取得终稿覆盖分。三场生成失败，三场已有终稿、评分部分通过。保留复评结果和原缺分，继续用逐事实证据区分终稿内容、引用和评分问题。 |
| B 共同循环纠错 | 保留 `legacy_global_loop_stop`，新增 `bounded_repeat_recovery`。M0–M2 相同通用纠错、每次决策最多三次纠错调用；患者仅接收通过校验的问句。记录拒绝的已解析 JSON、纠错、分类、额外调用和 token，无法从模型服务获取的原始文字标为缺失。保留原精确重复检测器，合理语义澄清需结合逐轮审核。 |
| C 静态消融 | `M3_static` 遍历相同 16 个 collect 问句和结束确认，全跳过原 8 个条件澄清。无状态抽取、无已知信息复用、无状态交接判定。保存独立映射；状态和临床完成为未评估。原 M3 的基础映射与条件规则沿用冻结版本。 |
| G 四例机制试跑 | 已按[冻结配置](sop_v2_mechanism_config.json)运行 002、004、010、011，共 20 场。采集分 20/20，完整终稿分 18/20。M3 和 M3_static 均采集 24/25 并正确记录 14/25，静态组模型调用和 token 分别少 43.6% 和 49.2%。M2 的四场仍由循环保护结束。 [详细结果](current_state_audit.md#四例五组机制试跑) |

### 先审计已有 44 场，再复评缺分

在授权服务器执行。先产出历史审计，再使用只改变记录复评入口的兼容提交，最后把补评分作为独立层再次审计。输出目录均为新目录；若已经有复评计划，复评命令加 `--resume`。临床原话及逐事实详情留在服务器，只需汇报 `mechanism_audit.md` 和复评状态码。

```bash
root=/data/code/WoundCareAI
base="$root/data/processed/interviews/sop_evaluation"
full="$base/core-four-arm-full-11-record-v2"
py=/data/conda_envs/envs/wound-asr/bin/python
git -C "$root" fetch origin codex/wound-sop-research-v2
checkout=$(mktemp -d /tmp/woundcare-mechanism.XXXXXX)
git -C "$root" worktree add --detach "$checkout/code" FETCH_HEAD
git -C "$root" worktree add --detach "$checkout/replay" 073de08
"$py" "$checkout/code/scripts/interviews/sop_core_mechanism_audit.py" \
  --source "$full" --out "$base/core-full-mechanism-audit-v1"
"$py" "$checkout/replay/scripts/interviews/sop_core_record_replay.py" \
  --source "$full" --out "$base/core-four-arm-full-11-record-v2-incomplete-replay" --incomplete-only
"$py" "$checkout/code/scripts/interviews/sop_core_mechanism_audit.py" \
  --source "$full" --record-replay "$base/core-four-arm-full-11-record-v2-incomplete-replay" \
  --out "$base/core-full-mechanism-audit-replayed-v1"
cat "$base/core-full-mechanism-audit-replayed-v1/mechanism_audit.md"
```

### 四例机制试跑

历史审计已完成。配置校验原冻结 SOP、病例包、原配对参照和 44 场计划。沿用历史模型服务记录，现有权重修订仍未核实。修复前后的 M2 比较属于历史机制线索。新 M3_static−M2 比较确定性采集清单和停止机制的组合，M3−M3_static 比较状态依赖的条件澄清、复用与交接组合。四个试跑病例中，原 M3 仅在 010 触发过条件澄清，同轮静态和动态对照的解释应记录实际执行差异。该试跑用于开发阶段机制验证。

```bash
(
  set -e
  root=/data/code/WoundCareAI
  data="$root/data/processed/interviews"
  base="$data/sop_evaluation"
  out="$base/core-mechanism-pilot-4x5-v1"
  py=/data/conda_envs/envs/wound-asr/bin/python
  git -C "$root" fetch origin codex/wound-sop-research-v2
  checkout=$(mktemp -d /tmp/woundcare-sop-pilot.XXXXXX)
  git -C "$root" worktree add --detach "$checkout/code" 4a6caac

  resume=()
  if [ -f "$out/run_plan.json" ]; then resume=(--resume); fi
  "$py" "$checkout/code/scripts/interviews/sop_core_study.py" run \
    --comparison-dir "$data/demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a" \
    --original-run-dir "$base/20261210-20261216-pair-v1" \
    --mechanism-from-report "$base/core-four-arm-full-11-record-v2/report.json" \
    --out "$out" "${resume[@]}"
  cat "$out/report.md"
  audit="$base/core-mechanism-pilot-4x5-audit-v1"
  if [ ! -f "$audit/mechanism_audit.md" ]; then
    "$py" "$checkout/code/scripts/interviews/sop_core_mechanism_audit.py" --source "$out" --out "$audit"
  fi
  cat "$audit/mechanism_audit.md"
)
```

重执行同一命令可续跑 20 场机制试验。所有失败场次和缺分纳入计划分母。查看各组问题数量、累计曲线、采集和记录配对差，重点核对 002 的饱和后提问、004 的改问以及 010、011 的信息与终稿流失。命令以只读审计汇总新运行，临床原话保存在服务器。

### 核查 M2 拒绝日志和 010 终稿

试跑后从现有审计文件读取 M2 每次循环停止的拒绝序列，核对重复输出、同字段候选和患者回答标注。当前纠错在理由相同时使用相同请求和场景种子，需据实际保存结果判断输出是否重复。010 逐事实对照动态和静态终稿，区分终稿内容、时段与范围、引文以及评分问题。以下命令只输出代码和话轮编号。

```bash
/data/conda_envs/envs/wound-asr/bin/python - <<'PY'
import json
from pathlib import Path

audit = Path('/data/code/WoundCareAI/data/processed/interviews/sop_evaluation/core-mechanism-pilot-4x5-audit-v1')
loops = json.loads((audit / 'loop_failure_analysis.json').read_text(encoding='utf-8'))['runs']
for run in loops:
    if run['arm'] != 'M2':
        continue
    attempts = run['attempts'] or []
    tail = [a for a in attempts if a['questions_sent'] == run['questions_used']]
    outputs = {json.dumps(a['model_output'], sort_keys=True) for a in tail if a['model_output_available']}
    accepted_repairs = [a['questions_sent'] + 1 for a in attempts if a['attempt'] and a['status'] == 'accepted']
    last_questions = [{'turn': q['turn_id'], 'fields': (q['saved_annotation'] or {}).get('fields'),
                       'answer_relation': (q['saved_annotation'] or {}).get('answer_relation'),
                       'matched_steps': [m['source_step_id'] for m in q['source_template_exact_matches']]}
                      for q in run['questions'][-2:]]
    print(run['case_id'], '已问/剩余', run['questions_used'], run['remaining_questions'],
          '末两问', last_questions, '收尾拒绝', [a['reason'] for a in tail],
          '收尾不同输出数', len(outputs), '成功改问回合', accepted_repairs)

facts = json.loads((audit / 'record_loss_detail.json').read_text(encoding='utf-8'))['facts']
for fact in facts:
    if fact['case_id'] != 'demo_010_e001' or fact['arm'] not in {'M3', 'M3_static'}:
        continue
    rating, ref = fact['rating'], fact['reference_fact']
    print(fact['arm'], fact['fact_number'], fact['field'], fact['capture_status'],
          fact['record_grade'], fact['supported_record_status'], fact['retained'],
          '候选原因', fact['candidate_loss_codes'], '评分提示', rating.get('support_warnings', []),
          '参照状态/时段/范围', (ref.get('state'), ref.get('temporal_status'), ref.get('scope')),
          '同字段记录', [(r['record_id'], r.get('state'), r.get('temporal_status'), r.get('scope'), r['turn_ids'])
                        for r in fact['candidate_records']],
          '评分引用', [r['record_id'] for r in (rating.get('record') or {}).get('evidence', [])],
          '患者话轮', [r['turn_id'] for r in fact['stored_capture_evidence']])
PY
```

### 冻结前缀纠错探针

四场 M2 的末次决策均在三次纠错后继续返回相同问句。`sop_core_retry_probe.py` 对照原 `bounded_repeat_recovery` 与 `diversified_repeat_recovery`。同场共用冻结问答、首次被拒输出、剩余问数、服务、模型、采样参数及种子。新策略按纠错次数调整通用工程说明，使用已发送的重复话轮编号。每条件最多调用医生模型 3 次，合计最多 24 次。探针只比较下一动作，结束动作与通过重复校验的新提问分别计数。原问诊检查点只读，医生文本留在本地私有 `review/`。原试跑和新对照分别保存。探针结果不能作为完整采集评估。

010 的重新审计额外输出 `reference_state_mismatch` 和 `capture_turn_not_linked_in_cited_record`。前者标出引用的结构化终稿与确认或否认参照不一致。后者表明正确采集的评分引用与被引结构化记录的出处没有交集，其他话轮仍可能提供支持。两项标记只用于审核，沿用已经保存的评分和记录。

```bash
root=/data/code/WoundCareAI
base="$root/data/processed/interviews/sop_evaluation"
source="$base/core-mechanism-pilot-4x5-v1"
py=/data/conda_envs/envs/wound-asr/bin/python
git -C "$root" fetch origin codex/wound-sop-research-v2
checkout=$(mktemp -d /tmp/woundcare-retry-probe.XXXXXX)
git -C "$root" worktree add --detach "$checkout/code" FETCH_HEAD
"$py" "$checkout/code/scripts/interviews/sop_core_retry_probe.py" \
  --source "$source" --out "$base/core-mechanism-pilot-m2-retry-probe-v1"
"$py" "$checkout/code/scripts/interviews/sop_core_mechanism_audit.py" \
  --source "$source" --out "$base/core-mechanism-pilot-4x5-audit-v2"
cat "$base/core-mechanism-pilot-m2-retry-probe-v1/report.md"
```

探针中断后对同一结果目录加 `--resume`。该轮的主要终点是通过现有校验的新提问次数，结束和重试耗尽作为单独的结局。是否加入整场对照，取决于新问句的复核、探针差异和事前锁定的条件。010 的评审优先核对五条确定性冲突、同一记录跨时段使用、糖尿病范围和当前处理话轮关联。冻结参照如有需修订之处，须由原话支持并另行留档。

### Adaptive SOP 后续设计（独立方法版本）

先依照 `state_handoff.csv` 和 `execution_analysis.json` 对照采集盲评与状态观察。逐项核对已采集却交接、伤口及时间范围冲突、无证据观测、充分性、未询问及未知状态、既有病历适用性。现有 M3 的全部 `reuse_confirmed` 设置及 clarify 原条件需继续记录。字段级状态与原子事实的粒度差意味着有证据的事实也可能需要交接，语义修订应由医护核对后另存。

| 下一阶段组件 | 设计输入与拟验证方式 |
| --- | --- |
| 就诊场景及适用性 | 42 份开发录音的审核归类、专家审核的适用规则。用额外病例评估规则准确性和必采字段遗漏。 |
| 原子事实状态 | 字段内独立子项、值、时段、伤口范围、来源和充分性。先在患者提供多项信息及多轮补充的合成病例上验证累积、冲突与纠正。 |
| 主动披露复用和澄清 | 从可定位患者证据更新对应子项，再按审核过的充分性和条件规则选择合法问句。比较复用数量、充分性、漏采和重复率。 |
| 主题预算与停止 | 分开记录个别主题无法推进、全局预算、自然结束和未决交接。各主题上限及停止条件在开发材料和专家审核中确定，使用冻结的独立评价病例检验。 |
| 规则登记 | 每条新增临床知识保留来源、版本、适用范围、审核状态和规则 ID。Adaptive 独立配置和实验组，在当前 M3、静态消融结果之后验证。 |

本轮审计结果出来前，暂未修改原 M3 的临床适用性或状态语义规则。Adaptive SOP 的效果需依赖下一次真实数据和医护审核。

### 服务器试跑四组

使用授权服务器上的原数据目录。先查看已有运行，再核验冻结映射。将 `MODEL_REVISION` 设置为实际权重和推理服务版本记录。

```bash
root=/data/code/WoundCareAI
git -C "$root" fetch origin codex/wound-sop-research-v2
git -C "$root" worktree list
checkout=$(mktemp -d /tmp/woundcare-sop-core.XXXXXX)
git -C "$root" worktree add --detach "$checkout/code" FETCH_HEAD
git -C "$checkout/code" log -1 --oneline
py=/data/conda_envs/envs/wound-asr/bin/python
base="$root/data/processed/interviews/sop_evaluation"
source="$root/data/processed/interviews/demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a"
history="$base/20261210-20261216-pair-v1"
study="$checkout/code/scripts/interviews/sop_core_study.py"
out="$base/core-four-arm-smoke-$(date +%Y%m%d-%H%M%S)"
find "$base" -maxdepth 2 -name report.md -path '*core-four-arm*' -print
"$py" "$study" map --comparison-dir "$source" --out "$checkout/qwen-mapping.json"
```

默认选取 011 和 004。程序核对原运行的病例包哈希，复用原两组保存的参照。若病例包放在评估目录外，可加 `--case-packet` 指向原文件。当前默认预算为 25 个患者可见提问回合，兼容源 SOP 全部 8 项条件触发和一次收尾核对。各组均按同一预算运行。

```bash
"$py" "$study" run --comparison-dir "$source" --original-run-dir "$history" \
  --model-revision "${MODEL_REVISION:?请先设置实际模型部署版本}" --out "$out"
cat "$out/report.md"
```

输出中的 `m0_doctor_prompt.txt` 为实际 M0 模板，`knowledge_consistency.json` 记录两组共享知识哈希和执行语义，`sop_mapping.json` 保存各问句映射。 `report.json` 含逐问题、逐事实候选和四组配对统计，`cumulative_capture.csv` 提供累计曲线数据。曲线按评分首次引用话轮定位。共享开场调用单列，后端未返回的 token 用量保留为空。原话轮、结构化终稿和语义证据保存在服务器权限受控的 `review/`。

中断时使用相同参数和输出目录加 `--resume`。

### 复评既有四组试跑的终稿

用上节检出的代码读取服务器原试跑目录。程序核对冻结问答、病例参照、采集评分和运行配置。在新目录使用同一版终稿评分协议处理 8 场。已有终稿原样保留，缺少且问诊已完成的终稿使用原记录模型和配置补生成。逐事实评分与无据陈述审查分别校验。首次评分未通过校验的事实可尝试一次针对性复评，已通过的项保留。复评日志保留各场原错误，失败项仍在结果中。中断后，使用同一输出目录和参数加 `--resume`。

```bash
old="$base/core-four-arm-smoke-20261218-092837"
out="$base/core-four-arm-smoke-20261218-092837-record-v2"
"$py" "$checkout/code/scripts/interviews/sop_core_record_replay.py" --source "$old" --out "$out"
cat "$out/report.md"
```

### 全批 11 例开发对照

使用 `ddeaf96` 及通过验收的终稿复评报告。以下命令从验收报告读取模型服务、问诊预算、随机配置和病例分析开关。入口另行校验冻结 SOP、病例参照和代码版本。11 例各运行一轮四组，计划 44 场，包含 004、011。每场的失败和缺分保留。使用相同命令可续跑已有计划。

```bash
(
  set -e
  root=/data/code/WoundCareAI
  base="$root/data/processed/interviews/sop_evaluation"
  smoke="$base/core-four-arm-smoke-20261218-092837-record-v2/report.json"
  full="$base/core-four-arm-full-11-record-v2"
  git -C "$root" fetch origin codex/wound-sop-research-v2
  checkout=$(mktemp -d /tmp/woundcare-sop-full.XXXXXX)
  git -C "$root" worktree add --detach "$checkout/code" ddeaf96
  /data/conda_envs/envs/wound-asr/bin/python - "$checkout/code" "$root" "$smoke" "$full" <<'PY'
import json
import os
import sys
from pathlib import Path

code, root, smoke, out = map(Path, sys.argv[1:])
setup = json.loads(smoke.read_text(encoding="utf-8"))["plan"]["setup"]
data = root / "data/processed/interviews"
history = data / "sop_evaluation/20261210-20261216-pair-v1"
source = data / "demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a"
case_count = len(json.loads((history / "run_plan.json").read_text(encoding="utf-8"))["cases"])
if case_count != 11 or setup["repeats"] != 1:
    raise SystemExit("请核对全批计划，预期为 11 例、每组 1 轮。")

args = [
    sys.executable, str(code / "scripts/interviews/sop_core_study.py"), "run",
    "--comparison-dir", str(source), "--original-run-dir", str(history),
    "--all-cases", "--accepted-smoke-report", str(smoke), "--out", str(out),
    "--model-revision", setup["model_revision"], "--llm-base-url", setup["endpoints"]["doctor"],
    "--max-questions", str(setup["max_questions"]), "--repeats", str(setup["repeats"]),
    "--seed", str(setup["seed"]), "--timeout", str(setup["timeout_seconds"]),
]
for role in ("doctor", "patient", "judge"):
    args.extend((f"--{role}-model", setup["models"][role]))
if not setup["annotate"]:
    args.append("--skip-case-annotation")
if (out / "run_plan.json").is_file():
    args.append("--resume")
print(f"计划 {case_count} 例 · {case_count * 4} 场 · {out}", flush=True)
os.execv(sys.executable, args)
PY
  cat "$full/report.md"
)
```

## 核心方法开发

| 模块 | 实施和验证状态 |
| --- | --- |
| 003 终稿工程诊断 | 两份终稿已生成，直接版留存 4/4。缺分复评按版本单独记录终稿及评分校验值。补齐后若协议不同，标注混合协议工程对照。是否已有服务器复评文件待查。 |
| 独立采集与记录 | 采集盲评输入限问答和参照，冻结哈希和事实判定。不同终稿共享同一冻结产物。事实评分与偏离审查独立保存状态，既有资料支持单列。人工核对可另存新版本。已做合成回归，真实模型语义待验证。 |
| 011 失败机制 | 已实现逐事实和提问预算导出，可选原本机评分服务生成候选归因。原评分引文与新候选分开，输出码值和定位编号。真实话轮和专家归因待在服务器核对。 |
| 42 份轨迹与概念 | 已实现逐阶段计数、按标注格式分层，以及概念候选和 16 字段审核表生成。实际候选数、丢失原因和人工配对一致性待服务器结果。 |
| 状态追踪与执行 | 研究入口校验患者引文，分开维护适用性、断言、充分性、时间和伤口范围。执行器选择合法动作并显示规则配置的问句。SP01 在合成疼痛场景提问 1 次后复用，SP02 提问 2 次且触发细节补问。SP02 在 1 问预算下记录预算停止并保留交接。 |
| 早期三组设计 | 固定清单、文字 SOP、状态感知可执行 SOP 的共享输入和指标保留为历史方案。现行研究使用本页四组配置。 |

## 服务器运行

在保存研究数据和授权本机模型的服务器终端设置路径。检出目录与部署目录分开。

```bash
root=/data/code/WoundCareAI
git -C "$root" fetch origin codex/wound-sop-research-v2
checkout=$(mktemp -d /tmp/woundcare-sop-v2.XXXXXX)
git -C "$root" worktree add --detach "$checkout/code" FETCH_HEAD
py=/data/conda_envs/envs/wound-asr/bin/python
base="$root/data/processed/interviews/sop_evaluation"
pair="$base/20261210-20261216-pair-v1"
```

003 仅在缺分复评产物缺失时执行。出现评分失败时，保留输出文件和待审核项。旧版复评产物可继续留档。

```bash
old_rescore="$base/20261210-003-record-pilot-rescore-757e317.json"
rescore="$base/20261210-003-record-pilot-v2-rescore.json"
if [ -f "$old_rescore" ]; then
  printf '已有复评 %s\n' "$old_rescore"
elif [ -f "$rescore" ]; then
  printf '已有复评 %s\n' "$rescore"
else
  "$py" "$checkout/code/scripts/interviews/sop_dialogue_record_pilot.py" \
    --report-dir "$pair" --case-id demo_003_e001 --arm with_sop \
    --rescore-from "$base/20261210-003-record-pilot-2dbfefa.json" --out "$rescore"
fi
```

以下两项可以独立运行。011 指令从保存的两组问答生成自动候选，会调用两次原本机评分服务。去掉 `--annotate-with-local-judge` 只做确定性读取。42 份轨迹诊断使用已有标注和脱敏稿。

```bash
output="$base/v2-method-$(date +%Y%m%d-%H%M%S)"
mkdir -m 700 "$output"
"$py" "$checkout/code/scripts/interviews/sop_case_011_audit.py" \
  --report-dir "$pair" --annotate-with-local-judge --out "$output/case-011"
"$py" "$checkout/code/scripts/interviews/sop_trajectory_audit.py" \
  --project-root "$root" --batch-id demo_2026_11_17_all --out "$output/trajectory-42"
```

对新方法验证，按病例冻结一次采集评价，然后对各终稿复用同一文件。模型名和地址按冻结的对照配置填写。以下以已选中的 `$checkpoint` 和已生成的 `$pilot` 为例，执行结果存在评分缺失时会保留产物及错误类型。

```bash
score="$checkout/code/scripts/interviews/sop_independent_scoring.py"
capture="$output/capture.json"
"$py" "$score" capture --checkpoint "$checkpoint" --judge-model qwen-vl-wound --out "$capture"
for variant in direct with_evidence; do
  "$py" "$score" record --checkpoint "$checkpoint" --capture "$capture" \
    --pilot-file "$pilot" --variant "$variant" --judge-model qwen-vl-wound \
    --out "$output/record-$variant.json"
done
```

按现有医护权限审核 `concept_discovery_review.csv` 和 `clinical_field_review.csv`。优先核对问答对应、充分答案、必要补问、适用范围、同一伤口与时段的复用，以及哪些概念须由指南或专家补证。

## 既有审计与试跑

| 状态 | 内容 |
| --- | --- |
| 已实现 | 独立只读审计命令。按清单盘点录音、正式脱敏稿及候选标注，记录缺失元数据与现有审核口径。校验冻结比较材料。登记病例包、准备状态、运行报告和复评哈希，按保存的运行计划重算配对。可核对逐场检查点时汇总按事实 ID 匹配的得分变化。对已保存的评分失败场次，可启用采集评分引文的逐项复评。对含问句的收尾失败，可从冻结话轮生成独立记录，并将缺少来源的待核对条目转入另存的交接记录。 |
| 已测试 | 使用本地冻结比较材料、合成病例回放索引和标准病例包运行审计。合成测试覆盖辅助文件、缺失分数、对话中断、复评关联和不一致参照。 |
| 终稿机制试跑 | 003 已在原模型服务生成两份终稿。直接版保留 4/4 条已采集事实；附引文版因记录引文校验失败缺分。已实现对保存终稿的单版复评，沿用固定分母并监测采集判定漂移。 |
| 初步实验支持 | 006 在原模型服务通过单项引文复评，补齐 11 对评分。其中两组均完成且可评分的有 10 对。008 用原话轮生成了独立收尾记录，离线检查将无有效来源的伤口成因移入交接，派生结果为 15 条记录、3 条交接、0 条结构化证据警告。具体分母和差异见 [基线审计](current_state_audit.md)。 |
| 尚未验证 | 原报告中 59 条配对事实的结构和计数已核验，原话与参考字段的语义仍待复核。008 已定位伤口成因的来源警告，并找到伤口变化和疼痛的候选终稿条目，语义留存待核对。冻结与重算轨迹的差异仍需追溯。 |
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
