# 伤口问诊机制 V2 开发研究

[controlled-v2.1 的变量控制、评价口径和服务器命令](sop_mechanism_controlled_v2_1.md) 单独登记了新版方案。本文保留早期试验口径和结果。




## P0 冻结决策诊断

本阶段只读取已完成的 `controlled-v2.4` 试跑，修复结束动作与评价口径，并在服务器重放冻结决策。`controlled-v2.5-p0` 是可选的验证版本。当前沿用默认采样、消息结构和 SOP 提示，P0 命令只运行定点诊断。

- `inspect` 仅读源检查点，检查话轮顺序、独立计算字面重复与属性并集覆盖，以及提取 004/M1 最后一次决策的历史解析输出。历史原始 HTTP 字节、助手原文和 `finish_reason` 若未记录，保留为空。纠错消息按 v2.4 的代码重建。
- `closing` 在 004/M1 的第 31 问后重放保存的候选决策请求，同一实时响应分别交给原校验和 P0 校验。明确要求患者回答的 `finish` 规范为 `ask` 并占用预算。礼貌性结语允许结束。意图仍不清楚时可纠错一次，服务失败另记。探针只采样最后决策，保留原对话和实际前缀分。
- `probe` 固定 002、004、010 的 M2-R 轨迹。每例使用第一次重复前和最晚仍预留六问的持续重复前缀。D0 重发原配置，D1 只变更消息组织，D2 使用预登记种子，D3 单独变更温度，D4 加入主题切换提示，D5 只替换顺序及收尾的提示块，D6 仅替换一处有原病例证据支持的患者答话。D6 留存待复核的答话和证据，缺乏证据时单列缺失。
- D0 和同配置条件保留重复抽样。下一问主题切换在至少两例中优于对应 D0 的设置，连同 D0 做后五轮短程跟踪。全部候选包括失败与无改善都保留。报告分开统计下一问、后五轮、唯一意图及新增属性，记录模型调用成本。后五轮筛选用于定位故障，效果需独立复现。
- 对实时调用保存交给 HTTP 请求对象的字节、请求和响应哈希、实际末条患者编号、历史与角色一致性、请求参数、服务回显模型、token 用量、生成停止原因及助手原文。日志区分发送参数与服务回显，缺少服务端内部配置、权重标识或缓存数据时保留缺失。相同输出哈希可证明观察到相同输出，无法单独区分采样、提示或服务缓存。
- P0 CQCR 用实际发出问句的有效属性并集，每个属性只计一次。字面与语义重复独立报告。若一条语义重复问句有经核验的新属性，该属性仍可得分。整场和技术中断的前缀覆盖在报告中分列。

### 服务器执行 P0

复制原 `controlled-v2.4` 试跑目录路径到 `V24`。探针和最后决策会调用 Qwen。三个命令共用一个新结果目录。

```bash
(
set -e
repo=/data/code/WoundCareAI
cd "$repo"
git fetch origin codex/wound-sop-research-v2
code="$(mktemp -d /tmp/woundcare-p0.XXXXXX)"
git worktree add --detach "$code" FETCH_HEAD

py=/data/conda_envs/envs/wound-asr/bin/python
base="$repo/data/processed/interviews/sop_evaluation"
comparison="$repo/data/processed/interviews/demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a"
V24="/替换为原controlled-v2.4试跑的绝对路径/pilot-4x6"
out="$base/p0-$(date +%Y%m%d-%H%M%S)"
for step in inspect closing probe; do
  "$py" "$code/scripts/interviews/sop_mechanism_p0.py" "$step" \
    --project-root "$repo" --comparison-dir "$comparison" --source "$V24" --out "$out"
done
cat "$out/inspection.md" "$out/m1-closing-regression.md" "$out/repeat-root-cause.md"
)
```

同一提交和来源可以继续使用相同输出目录。逐点检查点会校验冻结前缀和协议。请仅分享汇总 Markdown，患者对话和原请求保留在服务器受控目录。



### 响应格式对照

P0 的 102 次调用均正常生成结束，实际请求的历史、角色映射和配置匹配预期。D0 从第一次重复到持续重复的提示 token 数显著增长。报告没有收到服务端的缓存用量字段。D1 的两次失败均为可解析 JSON 未通过医生动作结构校验。D6 的六个前缀均未找到有病例证据支持的替换答话。

`sop_mechanism_p0_transport.py` 读取已保存的 P0 请求。三个持续重复前缀和两个无病例的正对照各测试两种 API 格式，每种各两次，共 20 次医生调用。对同一输入，唯一差异为请求中是否发送 `response_format: {"type":"json_object"}`。系统提示的 JSON 要求继续保留。探针校验实际 HTTP 请求字节，单独报告动作无效、字面重复和换问法。旧 D1 只输出 JSON 类型、缺少的固定字段及额外键数量。原始请求和助手原文保存在受控目录。

若合成正对照也持续不能按输入切换，优先核对服务的模板和输出路径。若合成对照通过、冻结前缀仍重复，再研究 SOP 长提示和对话历史对主题决策的影响。若关闭 API 格式约束后只改善问句措辞，需复核语义与新增覆盖后再调整运行方案。本对照不重跑病例。



### 冻结 SOP 与重复历史对照

请求格式对照中，两种 API 模式各六次病例请求均产生字面重复，两个合成正对照的八次请求均通过。旧 D1 的两次异常都是 JSON 缺少 `action`，并带有两个额外字段。

`sop_mechanism_p0_context.py` 使用三个原病例的冻结前缀。首次重复前只比较保留与移除 SOP 输入。持续重复时做 `SOP 保留/移除 × 完整/去冗余历史` 对照。移除 SOP 时保留字段目录、通用策略和病例资料。去冗余只处理问句和相邻答话字面完全相同的中间轮次，保留每组首次出现、最近一次问答、不同答话和原预算。没有可压缩轮次的病例分别列出。

每个可用设置重放两次，最多 36 次医生调用。独立评审使用完整冻结历史核对新询问意图和换题。所有请求均只重放下一问，正式六组的配置保持原样。若压缩方向有变化，还需长度对照区分重复模式与整体提示变短的作用。



## S0–S3 表达验证及 004 / M1 端到端回归

- S0 沿用字段目录和通用策略。S1 使用原始 Qwen SOP。S2 用自然语言逐条呈现冻结步骤、条件、模板、采集目标及收尾。S3 保留原结构和收尾，只把固定逐字问法改为同源的简短意图。逐步对应及改写记录见 `sop-expression-mapping.json`。各条件使用同一份原可见病例资料，评价目标与参照事实用于独立评审。
- 002、004、010 各使用首次重复前及持续重复时的冻结前缀。每种表达按原配对配置尝试两次，共 48 个计划下一问。原上下文对照中与本轮请求字节一致的 S0/S1 复用原响应。报告单列实发、复用、无效动作、字面重复、语义重复及换题。S2/S3 或 S0 产生新意图时，执行该问及最多五个后续问题，并给同一配对的可用 S1 做短程对照。完整原问答历史参与意图复核。
- 进入选择要求同一前缀两次均产生新询问意图，且在与 S1 共同的已发问数下，新增 CQCR 均更高。至少两例满足，所有可比短程轨迹均无下降。整场与技术中断前缀分别统计，患者异常独立记录。短程和 M1 使用 `weighted-attribute-union/v5`。
- M1 回归复用原 31 问及已验证的冻结医生原始回复，使用通用规范化执行第 32 问，调用患者模拟模型产生新的回答，再执行终稿生成、采集及终稿评审、整场评分与账本汇总。新患者回答缺失、32 问停止未达成或相关评分不可用时，端到端验收留为待核。
- 两项验收同时通过才生成 `six-arm-pilot-command.sh`。该脚本准备统一的原四病例六组试跑。提示组引用已验证的表达，执行组沿用同一冻结 Qwen 源定义。三个开发病例的结果用于筛选表达。

### 服务器运行表达验证

`--p0-source` 使用已完成的 P0 诊断目录。脚本按哈希定位原四病例试跑和上一轮上下文对照，可用 `--pilot` 与 `--context-source` 明确定位。`all` 先验证 M1，再核对重复机制与待核意图，最后比较 SOP 表达。所有结果保存到新目录。

```bash
(
set -e
repo=/data/code/WoundCareAI
cd "$repo"
git fetch origin codex/wound-sop-research-v2
code="$(mktemp -d /tmp/woundcare-expression.XXXXXX)"
git worktree add --detach "$code" FETCH_HEAD

base="$repo/data/processed/interviews/sop_evaluation"
out="$base/sop-expression-$(date +%Y%m%d-%H%M%S)"
comparison="$repo/data/processed/interviews/demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a"

/data/conda_envs/envs/wound-asr/bin/python "$code/scripts/interviews/sop_mechanism_expression_study.py" all \
  --project-root "$repo" --p0-source "$base/p0-20261220-144322" \
  --comparison-dir "$comparison" --out "$out"

cat "$out/m1-end-to-end.md" "$out/repeat-mechanism.md" "$out/sop-expression.md"
)
```


## controlled-v2.6-intent 开发验证

冻结病例 002、004、010。先在首次重复前缀运行三种单步诊断，各两次。原样对照保留请求。位置探针只交换首个步骤和后面第一个基础采集步骤的呈现位置，步骤内容、字段、分支和收尾沿用源定义。复用探针只更改首步 `reuse_confirmed`。位置探针同时改变模型看到的顺序提示，其结果用于定位位置与顺序线索，不能单独归因于模板。探针均使用原始 Qwen SOP 的副本。

原运行和单次意图规划分别回放首次重复、持续重复前缀，每个病例和前缀都做两次配对。最多新增六问，医生仍看到原 32 问预算。两组共用冻结前缀的评分缓存，独立评价实际发出的问句。对话证据、评审错误和传输记录留在服务器。问诊后计算语义重复率，报告其实际有效评审分母，并用属性加权并集计算 CQCR 和逐问新增。两组的末点覆盖以及共同已发问数处的增量分别报告。遇到技术中断保留已发问句。双阶段规划留待单次结果验证后决定。

每个已发问句记录模型给出的目标短语，必须能在实际问句中原样定位。缺失或无法定位的目标留空并记原因，患者只看到实际问句。账本仅来自医生实际已发的话轮，不附加字段目录、参照事实、评价信息或临床状态。M0、M1、M2-R、M2-P 共用相同的单次调用协议，M2-P 的原有进度仍按已有证据校验。M3-static 与 M3 继续使用冻结 SOP 及各自的原执行机制。

晋级要求至少两例在两个前缀的两次配对中都取得严格正的 CQCR 增量差，每次比较至少有两道共同已发问题且两场均正常结束。存在观察到的负差值或意图组技术失败时暂停晋级。仅原医生模型的验收结果用于生成四病例六组命令，第二医生模型的结果独立报告。六组命令保留原开场、模型配置、冻结知识和 32 问预算。开发通过后仍需在独立病例上评估外推。

### 服务器运行

```bash
(
set -e
repo=/data/code/WoundCareAI
cd "$repo"
git fetch origin codex/wound-sop-research-v2
code="$(mktemp -d /tmp/woundcare-intent.XXXXXX)"
git worktree add --detach "$code" FETCH_HEAD

base="$repo/data/processed/interviews/sop_evaluation"
out="$base/intent-study-$(date +%Y%m%d-%H%M%S)"
comparison="$repo/data/processed/interviews/demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a"
/data/conda_envs/envs/wound-asr/bin/python "$code/scripts/interviews/sop_mechanism_intent_study.py" \
  --project-root "$repo" --p0-source "$base/p0-20261220-144322" \
  --expression-source "$base/sop-expression-20261220-151805" \
  --comparison-dir "$comparison" --out "$out"

cat "$out/report.md"
)
```

同一版本和配置重启时使用原 `--out` 路径，已保存的检查点按哈希复用。若 P0 对应的试跑目录迁移，可通过 `--pilot` 指定其位置。第二医生模型已在授权服务器的回环 API 部署时，同时传入 `--second-doctor-model`、`--second-doctor-endpoint` 和 `--second-doctor-revision`。患者模型、评分配置和冻结前缀沿用原设置。晋级后才会生成独立的 `six-arm-pilot-command.sh`，开发命令不会启动六组回归。

### 六组试跑中的首问协议和 CQCR 定点复评

原试跑中，004 和 010 的 M2-R 首问及纠错输出都包含 `action`、字符串 `text` 和一个额外字段。定点回归沿用两场原始开场及医生响应，在患者可见动作校验前提取 `action` 和 `text`。其他元数据保留在受控记录，校验器仍检查动作、非空文本和结束意图。仅向原患者模拟模型实际发送已保存的首问，验证能否收到答复。原试跑与六组启动脚本沿用各自固定的代码版本。

004 的 M2-P 使用原冻结对话，仅复评出现 `unknown_component` 的 T018。只把该问尚待核的属性交给复评器，保留原有有效判定和其他问句评分，再按原 v5 属性并集计算 CQCR 及区间。

```bash
(
set -e
repo=/data/code/WoundCareAI
cd "$repo"
git fetch origin codex/wound-sop-research-v2
code="$(mktemp -d /tmp/woundcare-intent-regression.XXXXXX)"
git worktree add --detach "$code" FETCH_HEAD
base="$repo/data/processed/interviews/sop_evaluation"
out="$base/intent-protocol-regression-$(date +%Y%m%d-%H%M%S)"
/data/conda_envs/envs/wound-asr/bin/python "$code/scripts/interviews/sop_mechanism_intent_regression.py" \
  --project-root "$repo" \
  --pilot "$base/controlled-v2.6-intent-20261220-222026/pilot-4x6" \
  --comparison-dir "$repo/data/processed/interviews/demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a" \
  --out "$out"
cat "$out/report.md"
)
```

两场首问定点回归通过后，可在同一命令加上 `--attribute-recheck-only` 并指定新输出目录，单独复评 T018。原批量重试仍留有待核属性时，每次只评一个属性，由程序绑定属性编号。有效的问句片段继续按原 v5 规则计分。明确未问该属性记为未覆盖，证据引用异常或判断不确定的属性继续保留在 CQCR 区间里。该模式只调用评审模型。


## controlled-v2.6.1-integrated 四病例六组试跑

集成版沿用已登记的四个病例、六组、种子、开场、Qwen SOP、模型服务和 32 问预算。启动时核对原 v2.6 计划、意图对照、两场首问回归、T018 单属性复评及各自检查点的来源哈希。旧计划或本次续跑的配置不一致时停止启动。

M0、M1、M2-R、M2-P 共用动作投影。只把 `action` 和 `text` 交给患者可见动作的校验与规范化，`intent` 继续独立核对，M2-P 处置沿用原验证。六组常规覆盖评审遇到可恢复的编号、证据片段或范围引用错误时，仅对受影响的属性补做独立评审。每场最多 32 次额外调用，每属性最多一次，继续用 v5 属性并集评分。无法评审的属性保留区间和错误码。

### 在服务器后台执行

先从已提交版本建立固定工作树。保留此路径供后台进程和之后的续跑共同使用。

```bash
repo=/data/code/WoundCareAI
code=/data/code/WoundCareAI-v261-integrated
git -C "$repo" fetch origin codex/wound-sop-research-v2
git -C "$repo" worktree add --detach "$code" FETCH_HEAD
bash "$code/scripts/interviews/launch_sop_integrated_pilot.sh" start "$repo"
```

启动脚本用 `nohup` 在后台运行，输入从 `/dev/null` 读取。计划、逐场问诊和评分各自写入固定路径的原子检查点。SSH 断开后可重新登录查看状态。进程因服务或主机问题停止时，从已保存的检查点续跑。

```bash
repo=/data/code/WoundCareAI
code=/data/code/WoundCareAI-v261-integrated
bash "$code/scripts/interviews/launch_sop_integrated_pilot.sh" status "$repo"
tail -f "$repo/data/processed/interviews/sop_evaluation/controlled-v2.6.1-integrated/pilot.log"
```

```bash
bash /data/code/WoundCareAI-v261-integrated/scripts/interviews/launch_sop_integrated_pilot.sh resume /data/code/WoundCareAI
```

输出目录为 `data/processed/interviews/sop_evaluation/controlled-v2.6.1-integrated/pilot-4x6`。24 场处理完成后，`report.md` 和 `report.json` 提供六组对比、逐病例结果、统计分母及剩余失败。研判明细和失败记录随逐场检查点落盘，患者对话及原始模型请求保存在受控服务器。


## 集成版扩展到11病例六组

沿用 `controlled-v2.6.1-integrated` 和 `doctor-question-coverage/attribute-union-v6`。原 24 场必须有通过哈希校验的计划、开场、参照、问诊和评分，并且 24 场 CQCR 均有分。完整试跑比较冻结设置、注册病例、源定点回归证据和核心代码指纹。报告、启动器及辅助复评代码分别记录。辅助诊断的 partial 状态和缺分单列。

P0 使用原冻结问诊。失败终稿只重新生成并评审该终稿。M1 患者诊断只补评失败回复，必要追问保留已验证的触发与履行并仅补评失败条目。原批次未保存终稿生成的原始模型输出时标明缺失，重试解析输出保存在私有检查点。M2-P 进度诊断、M3 条件可观察性及低合理结束率报告为原轨迹或诊断现象，保留对应的失败码。

评分目录先冻结再启动新增问诊。按冻结病例适用目标选择至多两个不同临床主题，每个案例记录对象、时间范围、评分属性和临床依据。独立依据见 Wound Bed Preparation 2021、Queensland Health 慢性伤口评估路径及 Open RN《Wound Care》。候选表 `key_question_clinical_review.csv` 供医护审核。原四病例为回顾性评价，新增七病例为开跑前冻结的探索性评价。

### P0 复评、后台运行和续跑

```bash
repo=/data/code/WoundCareAI
code=/data/code/WoundCareAI-v261-extension
git -C "$repo" fetch origin codex/wound-sop-research-v2
git -C "$repo" worktree add --detach "$code" FETCH_HEAD

# 只运行 P0
bash "$code/scripts/interviews/launch_sop_integrated_full.sh" p0 "$repo"

# 直接运行完整流程时，start 会先补齐 P0 检查点，再启动新增42场
bash "$code/scripts/interviews/launch_sop_integrated_full.sh" start "$repo"
```

`status` 查看检查点和日志。用同一工作树和 `resume` 恢复中断的后台任务。

```bash
bash /data/code/WoundCareAI-v261-extension/scripts/interviews/launch_sop_integrated_full.sh status /data/code/WoundCareAI
bash /data/code/WoundCareAI-v261-extension/scripts/interviews/launch_sop_integrated_full.sh resume /data/code/WoundCareAI
```

目录 `controlled-v2.6.1-integrated-extension` 保存冻结目录、`pilot-auxiliary-review/report.md`、`full-11x6/report.md`、`job.log` 和逐场检查点。若核心校验失败，日志会给出原因。可使用启动器的 `independent` 模式并把具体原因作为第三个参数，在 `independent-11x6` 独立运行66场；仍使用同一原计划、冻结病例、开场、模型设置和定点回归证据。

CQCR 先计算每个目标内部属性加权比例，再对病例目标平均。宏平均给每个病例相同权重，微平均保留真实有效分母。例如两个病例分别覆盖 1/2 和 1/4 个目标分，宏平均 37.5%，微平均 2/6 即 33.3%。必要追问分母为已核实机会，另列待核机会。终稿正确留存以正确采集事实为分母。提前正常结束的等预算曲线延用已观测终点。逐指标有效病例、缺失、待核、分子、分母和配对胜平负写入 CSV。


## controlled-v2.4 自主问诊试跑

六组每场默认最多发出 32 个提问动作，通过 `--max-questions` 统一设置。医生模型可提前主动结束。重复问句、核对问句和冻结 SOP 中的收尾问句按实际发出的提问动作计数。固定调度完成、预算耗尽、主动结束和技术失败分别统计。前三类场次均可参与整场 CQCR，临床合理结束另外评价。

- M0、M1、M2-R、M2-P 使用共同的避免重复提示。合法问句直接发给患者。模型调用或输出格式失败才会触发有限次数的协议纠错。
- M2-P 的流程进度供下一轮自主决策参考。实际问句发出后，程序依据出问时可见的历史独立核验问句归属和每个处置。未验证的更新记录原因并保留原状态。有效更新仍可写入。收尾声明未达到流程条件时会记录，医生的合法收尾仍然生效。
- 问诊结束后独立复核实际问句是否无效重复。判定需引用此前同意图的医生问句。已确认的重复消耗一个预算并贡献零新增覆盖。CQCR 继续依据已冻结的目标与维度权重，每个维度最多计一次。任一组均无法看到评分器的覆盖结果。
- 保留逐问证据、事实和状态账本。技术失败只提供已发生对话的前缀评分。报告中的单问新增分是累计目标覆盖分除以实际提问次数。例如两个等权目标累计得到 1.5 分，提问 6 次，CQCR 为 75%，单问新增为 0.25 个目标分。曲线分别提供已观察对话的均值和已正常终止场次延用终点后的均值，数据在 `coverage_curve.csv`。
- 关键问题清单须在试跑前登记，可以用 `--key-questions` 提供独立评价清单。格式示例为 `{"schema":"sop-mechanism-key-questions/v1","targets_sha256":"冻结病例评价文件 SHA-256","cases":{"demo_002_e001":{"E001":["presence"]}}}`。病例内目标和维度 ID 从冻结病例评价文件查找。每个目标按选中维度的原权重归一，之后对这些目标平均。留空时关键问题指标报告为缺失。

### 服务器运行

从研究分支取本轮交付的提交。原目录为 12 月 19 日已保存的四病例试跑，可复用已核对的开场记录。以下仅运行 4×6，使用新目录，也可以给相同命令加 `--resume` 续跑同一输出。

```bash
(
set -e
repo=/data/code/WoundCareAI
cd "$repo"
git fetch origin codex/wound-sop-research-v2
code="$(mktemp -d /tmp/woundcare-v24.XXXXXX)"
git worktree add --detach "$code" FETCH_HEAD

py=/data/conda_envs/envs/wound-asr/bin/python
base="$repo/data/processed/interviews/sop_evaluation"
study="$base/core-interview-mechanism-v2/20261219-141556"
pilot="$study/pilot-4x6-cqcr-v2"
comparison="$repo/data/processed/interviews/demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a"
out="$study/controlled-v2.4-$(date +%Y%m%d-%H%M%S)"
revision="$("$py" -c 'import json, sys; print(json.load(open(sys.argv[1]))["setup"]["model_revision"])' \
  "$pilot/experiment_plan.json")"

"$py" "$code/scripts/interviews/sop_mechanism_v2.py" run --phase pilot \
  --project-root "$repo" --comparison-dir "$comparison" \
  --original-run-dir "$base/20261210-20261216-pair-v1" \
  --targets "$study/frozen-case-targets.json" --reuse-openings "$pilot" \
  --mechanism-revision controlled-v2.4 --max-questions 32 --model-revision "$revision" \
  --llm-base-url http://127.0.0.1:8001/v1 --out "$out"

cat "$out/report.md"
)
```

以下各节为历史试跑口径及命令。

## controlled-v2.3 开发试跑

主要指标为医生提问覆盖率 CQCR。正确事实采集、患者模拟忠实度和终稿留存分别评分。评价目标和权重沿用已冻结的病例评价目录，实验干预沿用同一份 Qwen SOP。当前目录没有独立预登记的临床关键问题，单独的关键问题覆盖率留空。

- M0、M1、M2-R、M2-P 共用重复审查和首次拦截时的排序候选恢复。重复审查使用独立的医生问句编号。一次有效澄清可以针对答复不清、未知或拒答留下的明确缺口。相同意图的额外候选继续被拒绝。审查格式错误最多修正一次，之后尝试由医生模型生成的其他候选。未通过审查的问句不会发出。
- M2-P 处置审查使用独立的处置编号。每个决定都需要程序校验和审查员的证据判断，通过后才写入进度。M3 的状态提取暂不可用时保留诊断并跳过该次状态更新。六组共享模拟患者的输出异常处理，技术缺答记为缺证据，并继续允许下一次合法问诊动作。
- 受控试跑逐轮维护独立的观察账本和医生问题评分，问诊结束后关联事实级采集评分、披露审查、必要追问和终稿。一轮一次独立问题评价，终点评分复用已经校验的结果。问诊、患者模拟和执行模型只接收各组协议允许的输入。冻结对话复评按原顺序重建相同的证据链。
- `fact_question_turn_ledger.jsonl` 包含原子事实、参照值、实际问答、已覆盖和未覆盖维度、未评分维度、模型声明的披露及独立评分证据。多个参照事实可能映射到一个评价目标，因此不能直接平均此账本的每事实行得到 CQCR。该账本只能在授权服务器复核。`fact_coverage_scores.csv` 提供不含逐字文本的摘要。
- 技术中断和候选用尽保留前缀及评分上下界。主 CQCR 报告计划场次及整场有分数，另报每场可校验问句数及配对共同预算。条件可观察性敏感性只标记 M3 已评估条件前的对应模拟答话异常或临床状态提取失败，报告成对排除这些病例轮次后的结果。该标记无法证明分支在反事实对话中必然触发。
- 例如，两个适用目标中，目标甲的三个等权维度问到两项，目标乙的两个维度全部问到。CQCR 为 (2/3 + 1) / 2 = 83.3%。若甲缺失的最后一项其实由于评分协议错误待核，则前缀覆盖的上下界为 83.3% 至 100%，点估计缺失。若随后合法问出这一维度，同一目标才能新增 1/3 分。病例只贡献一次配对差。

### 服务器运行顺序

本轮先核验并重放 13 个冻结终止点，再用同一批四例和相同开场运行 24 场。用本轮交付提交替换命令中的 `<commit>`。原试跑的 M2-P 使用节点级进度，探针沿用保存的节点轨迹。新版处置协议通过离线回归与新试跑单独验证。冻结点与新试跑都使用新目录。

```bash
(
set -e
repo=/data/code/WoundCareAI
branch=codex/wound-sop-research-v2
cd "$repo"
git fetch origin "$branch"
code="$(mktemp -d /tmp/woundcare-v23.XXXXXX)"
git worktree add --detach "$code" <commit>

py=/data/conda_envs/envs/wound-asr/bin/python
base="$repo/data/processed/interviews/sop_evaluation"
study="$base/core-interview-mechanism-v2/20261219-141556"
pilot="$study/pilot-4x6-cqcr-v2"
comparison="$repo/data/processed/interviews/demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a"
out="$study/controlled-v2.3-$(date +%Y%m%d-%H%M%S)"
revision='qwen-vl-wound | /data/models_home/qwen/Qwen3.6-35B-A3B | vLLM=0.24.0 | weights-revision=unverified'

"$py" "$code/scripts/interviews/sop_mechanism_v2_repeat_probe.py" probe \
  --project-root "$repo" --comparison-dir "$comparison" --source "$pilot" \
  --timing early --expect-points 13 --review-rejected --out "$out/repeat-probe.json"

"$py" "$code/scripts/interviews/sop_mechanism_v2.py" run --phase pilot \
  --project-root "$repo" --comparison-dir "$comparison" \
  --original-run-dir "$base/20261210-20261216-pair-v1" \
  --targets "$study/frozen-case-targets.json" --reuse-openings "$pilot" \
  --mechanism-revision controlled-v2.3 --model-revision "$revision" \
  --llm-base-url http://127.0.0.1:8001/v1 --out "$out/pilot-4x6"

cat "$out/pilot-4x6/report.md"
)
```

下文保留早期机制、历史复评和完整开发实验的运行记录。

## 审计结论与实验解释

历史四组的 44 场里，M2 全部因循环保护停止。在 M2 的实际停止点，采集评分累计 M2 有 21 条，M3 有 16 条，M3 在之后累计取得另外 43 条。先前四例试跑中，静态组与动态组均正确采集 24/25 条。两条结果分别提示应控制可用问诊轮次，并保留静态执行消融。历史数值沿用原评分协议。[历史批次结果](current_state_audit.md)

| 组别 | V2 处理 |
| --- | --- |
| M0 | 角色、安全、可见历史和适用病历，使用通用重复保护 |
| M1 | 在 M0 基础上增加冻结字段和通用问诊策略 |
| M2-R | 在 M1 基础上增加冻结 Qwen 文字 SOP。医生模型自主问诊 |
| M2-P | 额外回传步骤访问次数、已访问、未访问、待核和可选节点。模型登记选中节点并自行生成问句 |
| M3-static | 复用冻结静态执行，按固定顺序问基础问题与收尾核对 |
| M3 | 复用冻结的状态追踪、动态规则和确定性动作执行 |

M0、M1、M2-R 和 M2-P 使用同一重复保护。它处理过往所有实际问句，必要时允许每个意图一次澄清，用对象、时间和属性判断是否为新问题。原样重复只有在可见上下文内有明确对象或时段切换的逐字证据时才可通过。纠错最多三次，保存每次输出、拒绝原因和真正发给患者的问题。循环耗尽单列为问诊失败，保留实际问句的覆盖分。语义门控由独立模型判断，误拦、漏拦及澄清合理性仍需盲审。

预设对比包括 M1−M0、M2-R−M1、M2-P−M2-R、M3-static−M2-P、M3−M3-static、M3−M0。静态执行和进度组之间同时存在问句模板、步骤顺序和分支使用差异。动态和静态组间的差值反映状态管理、条件澄清、复用与交接的联合差异。重复保护自身的独立增益尚未随机对照，历史 M2 可提供诊断线索。各组原临床知识和共用患者模拟器沿用冻结版本。评价目录及账本从不传入问诊决策、患者模拟和 M3 的临床状态。

## 三个账本与计分

1. 参照账本冻结事实、病例适用目标、对象、时段、属性和归一权重。开发默认从可评历史参照的结构字段得到本次范围目标，排除未消歧的其他伤口。对疼痛、渗液等症状，存在性已在病例参照确立才默认纳入细节属性。它是开发用分母，应在真实试跑前复核。对于明确的不同伤口及历史时段，可用 `--targets-override` 预先登记，具体适用项在所有组开始前写入新版本文件。旧实验的重评分回看已发生的对话，分母方法可冻结，研究设计仍属回顾性。
2. 问诊覆盖账本逐轮看当前及此前的医生问句，排除患者答话及后续医生问句。评分模型选择候选属性编号、当前问句的证据片段编号和范围状态。程序从原始问句提取证据，累计同目标属性集合。仅靠医生问句无法消歧时记录 `scope_unclear`。主动披露、病历、复用和合理交接另用可见完整对话复核。
3. 观察事实账本从可见病历和本轮患者答话提取候选，紧邻问句只用于解释回答。每次保存账本快照和增量。发生冲突时保留双方证据。明确更正先登记待审更正，原事实需要审核才能被替代。该账本在问诊冻结后逐轮回放，与临床执行隔离。

### 指标与分母

| 指标 | 分子与分母 | 缺失或适用条件 |
| --- | --- | --- |
| CQCR | 每个目标已询问属性权重占该目标适用属性权重的比例，再对适用目标平均 | 无适用目标、主评分校验失败或技术中断为缺失。技术中断仍保留实际问句前缀分 |
| 完全覆盖率 | 所有适用属性均被询问的目标数 ÷ 适用目标数 | 与 CQCR 使用同一目标冻结版本 |
| 合理处理率 | 完全询问、证据支持的复用或合理交接目标的并集 ÷ 适用目标数 | 待专家复核，判断不全则缺失 |
| 必要追问召回 | 有引用且确有后续追问的候选机会数 ÷ 独立评审发现的候选机会数 | 分母随已发生的患者答话而变，无机会留空。临床必要性待复核 |
| 有效提问率、语义重复率 | 有效或合理澄清问句数、无效重复问句数分别 ÷ 实际患者可见提问数 | 任何问句未能判断时，该场该指标留空 |
| 单问覆盖增益 | 新增目标覆盖分之和 ÷ 实际患者可见提问数 | 无提问或无完整主分时留空 |
| 事实采集率、终稿记录率 | 原独立协议判为采集正确、记录正确的参照事实分别 ÷ 可评事实数 | 与 CQCR 并列，不合成总分。采集受到患者模拟影响 |
| 事实留存率 | 已正确采集且正确记录的事实数 ÷ 已正确采集事实数 | 复用历史独立评分口径 |
| 合理终止率 | 自动评审认为可合理结束或交接的场次 ÷ 有终止判定的场次，另报计划数 | 循环耗尽记为不合理，技术中断留空。专家盲审前作为开发指标 |
| 程序完成、异常停止 | 按计划场次统计完成、循环耗尽、技术失败和预算用尽 | 计划与有分场次独立报告，预算耗尽单列 |
| 模型成本 | 医生、模拟患者、状态提取、重复判定、终稿与独立评价分开记录调用数及 token | 服务未返回 usage 时总 token 留空。共用开场单列 |

例：病例目标有疼痛和部位两项。疼痛目标的三个等权属性中，医生问出存在性和程度，计 2/3。若部位的适用属性全部问到，计 1。整场 CQCR 为 5/6，即 83.3%，完整覆盖率为 1/2。患者回应“说不准”，同一句医生问句仍保留询问分。相同属性反复询问不会增加分数。患者回答是否有据和实际获得的事实由另外两套评分记录。

报告提供病例宏平均、目标微平均、有分/计划场次、按原录音分组重采样的 95% 区间、留一病例敏感性，以及只看观察回合与终点延续两种累计曲线。四病例的区间宽度与发现只宜用于诊断。医生和患者各自造成的信息损失，以及问诊已采集但终稿未保留的差异可据独立的逐轮、逐事实结果复核。

## 执行

在授权服务器上操作。该环境不能读取真实语料和本机模型，以下阶段的真实结果待运行。历史四组和五组分别写报告，两个历史批次有相同病例，保持各自的样本和协议。

```bash
repo=/data/code/WoundCareAI
cd "$repo" || exit
git fetch origin codex/wound-sop-research-v2 || exit
code="$(mktemp -d /tmp/woundcare-mechanism-v2.XXXXXX)"
git worktree add --detach "$code" FETCH_HEAD || exit
py=/data/conda_envs/envs/wound-asr/bin/python
script="$code/scripts/interviews/sop_mechanism_v2.py"
base="$repo/data/processed/interviews/sop_evaluation"
comparison="$repo/data/processed/interviews/demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a"
original="$base/20261210-20261216-pair-v1"
study="$base/core-interview-mechanism-v2/$(date +%Y%m%d-%H%M%S)"
frozen="$study/frozen-case-targets.json"
revision='qwen-vl-wound | /data/models_home/qwen/Qwen3.6-35B-A3B | vLLM=0.24.0 | weights-revision=unverified'
endpoint=http://127.0.0.1:8001/v1

"$py" "$script" freeze --project-root "$repo" --comparison-dir "$comparison" \
  --original-run-dir "$original" --out "$frozen"
```

以服务器当前部署核实并更新 `revision`。若原病例包未被找到，给 `freeze` 和 `run` 同时增加 `--case-packet` 指向原包。先核查冻结文件的病例、对象、时段及属性。人工覆盖 JSON 以病例 ID 为键，值为由 `evaluation_id`、`scope`、`period`、`subject_label`、`component_ids` 组成的目标列表。调整后使用新输出文件重新冻结，前后版本留存。

### 1. 历史冻结对话复评

```bash
"$py" "$script" replay --project-root "$repo" --comparison-dir "$comparison" \
  --source "$base/core-four-arm-full-11-record-v2" --targets "$frozen" \
  --model-revision "$revision" --llm-base-url "$endpoint" --out "$study/historical-rescore"

"$py" "$script" replay --project-root "$repo" --comparison-dir "$comparison" \
  --source "$base/core-mechanism-pilot-4x5-v1" --targets "$frozen" \
  --model-revision "$revision" --llm-base-url "$endpoint" --out "$study/historical-mechanism-rescore"
```

历史重评读取已保存的问答、旧采集分及终稿。新增 CQCR、患者披露诊断和逐轮事实账本，不重新模拟患者。每个医生问句调用一次主要评分，每个患者话轮调用一次候选事实提取。若评分格式校验失败，主要评分允许一次纠正请求。复评成本与原问诊成本分列。

若已用早期 CQCR 协议完整复评过同一个历史批次，可以加 `--reuse-evaluation` 指向已有输出目录，并为 `--out` 指定一个新目录。此入口核验原报告、逐场检查点、模型配置及冻结目标，重评全部问句以避免混用协议。患者诊断、观察事实账本和行为裁决沿用已保存结果。依赖 CQCR 的合理处理率使用新覆盖结果重新计算。逐问 CSV 中的 `score_attempt_errors` 区分模型输出、服务和编号等问题，复评表保留上一版分数以便抽查。

### 2. 六组试跑

```bash
"$py" "$script" run --phase pilot --project-root "$repo" --comparison-dir "$comparison" \
  --original-run-dir "$original" --targets "$frozen" \
  --model-revision "$revision" --llm-base-url "$endpoint" --out "$study/pilot-4x6"

cat "$study/pilot-4x6/report.md"
```

24 场的执行和评分检查通过后，抽查 `scoring_review_candidates.csv` 中的覆盖差、语义重复、错误时段和答非所问。四个病例特别核对 002、004、010、011。术后或多个伤口导致的否定范围，以及问句无法消歧的目标，应保留候选状态。模拟器优化如有需要，另行版本化并对六组同时切换。

### 诊断已保存的循环中断

`pilot-4x6-cqcr-v2` 已记录 24/24 场，问诊完成 9 场，失败 15 场，CQCR 有分 22 场。代码仅在循环保护耗尽时保留失败场次的整场 CQCR，因此可从进度行确认 13 场循环中断。剩余 2 场的错误码以服务端检查点为准。重复率只计算发给患者的问句，拦下的拟问句在决策日志中单列。已有 CQCR 说明模型问到了部分目标，合理收尾和技术完成要独立计数。

```bash
pilot="$study/pilot-4x6-cqcr-v2"
probe="$code/scripts/interviews/sop_mechanism_v2_repeat_probe.py"

"$py" "$probe" audit --source "$pilot"

"$py" "$probe" probe --project-root "$repo" --source "$pilot" \
  --comparison-dir "$comparison" --out "$study/pilot-repeat-alternatives-probe.json"
```

`audit` 只读，输出终止原因、末次拒绝原因、不同候选问句的数量及相关话轮编号。`probe` 只重放保存的循环中断决策，复用当时的可见历史、预算、语义保护和模型配置。它请求医生模型最多提出三个互异、按偏好排序的候选。程序挑出第一个通过原约束的候选，问句仍由医生模型产生。新问、结束及无动作分开统计，候选内容在服务器供盲审。两类结果都属于一次冻结决策，后续问诊完成率需由小规模新试跑检验。

如果人工抽查证实候选问题转向了值得采集的事项，可在命令 `run --phase pilot` 增加 `--repeat-recovery ordered_alternatives_v1` 并使用新输出目录，对四个模型自主组统一启用该策略，六组重新成对运行。原有纠错次数、患者预算和 SOP 知识继续固定。如果探针主要返回收尾陈述或仍重复，应先核对门控误拦与策略失误。完整实验验收时使用本次候选机制对应的试跑报告，并同步提供 `--repeat-recovery`。

### 3. 完整开发实验

```bash
"$py" "$script" run --phase full --project-root "$repo" --comparison-dir "$comparison" \
  --original-run-dir "$original" --targets "$frozen" --accepted-pilot "$study/pilot-4x6/report.json" \
  --model-revision "$revision" --llm-base-url "$endpoint" --out "$study/full-11x6"
```

完整运行要求相同模型、代码、目标文件和全部试跑对照有效 CQCR 及患者、行为诊断链路通过。验收条件不包含任何组的目标分数。若中途进程退出，用原命令加 `--resume`。程序重新校对源文件、配置、实例、开场和检查点。已完成的检查点直接复用，包括保存了缺分或异常的场次。若需改变评分配置或补做这些场次，用独立结果目录；留存原始失败记录。

## 产物与审核

`experiment_plan.json`、`evaluation_manifest.json`、`case_evaluation_targets.json` 和 `reference_fact_ledger.json` 记录实际提交、SOP、研究模型、病例版本、评价协议和参照。私有 `review/` 保留真实问答和试图发送的动作，`evaluation/` 保留分项裁决。各阶段同时输出 `question_level_scores.csv`、`component_level_scores.csv`、`fact_coverage_scores.csv`、`turn_state_snapshots.jsonl`、`patient_diagnostics.csv`、`old_vs_new_scores.csv`、`case_comparison.csv`、`field_statistics.csv`、`scoring_review_candidates.csv`、`report.json` 和 `report.md`。日志引用和个体语料保存在受控实验目录。

论文使用前，盲审双评阅者对医生问句及属性覆盖、真正的必要追问、回答一致性和合理结束做独立抽样。对比自动与专家判定的分歧及各组分布，记录题目、参考属性和误差类型。11 例均已参与开发，结论限于开发机制。冻结评价规则后再收集或划分相互独立的病例用于确认。
