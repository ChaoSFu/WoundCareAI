# 伤口问诊 SOP 效果评估

以每次问诊的关键病史正确采集率为主终点，同时记录错误、漏问、重复提问和耗时。先用合成病例检查实现，再用真人标准化患者比较问诊表现。真实门诊效果需要后续独立的前瞻对照。

## 从仓库在服务器运行

评估代码、合成病例和测试随仓库更新。`20261210` 的试跑固定使用旧批次的 `2026-12-10-03819e4a` 版对照材料。该版本包含三份 JSON。

| 文件 | 内容 |
| --- | --- |
| `sop_input.json` | 两份草案共用的生成提示、字段定义、旧批次汇总统计和版本信息 |
| `qwen_sop.json` | Qwen 草案的问法、采集字段、分支和结束核对 |
| `codex_sop.json` | Codex 草案的问法、采集字段、分支和结束核对 |

同一版本只需在服务器保存一次。默认目录是 `data/processed/interviews/demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a`。服务器若已有旧启动包，可以直接用其中的 `comparison/`，通过 `--comparison-dir` 指向它。已有三份文件时随后的重跑和扩批都复用同一目录。评估报告记录输入文件的 SHA-256。需要评估新版草案时，保存到新的版本目录。录音、校对稿、脱敏稿、病例参照和逐场结果保存在服务器数据目录。

如果已确认的脱敏稿仍欠缺说话人标注，可以先运行角色草稿试跑。该入口从已复核脱敏稿生成临时说话人建议和可追溯的病例包，再运行五组对照。工程结果仍待独立复核。已有标注继续使用，模型只为角色未知的片段生成建议。

```bash
cd /data/code/WoundCareAI
/data/conda_envs/envs/wound-asr/bin/python scripts/interviews/sop_dialogue_role_smoke.py \
  --batch-id 20261210 --case-id demo_012_e001 \
  --out data/processed/interviews/sop_evaluation/20261210-role-smoke-012-repo
```

五组均完成并得到评分时命令成功退出。结果在输出目录下的 `results/report.md` 和 `results/run_metrics.csv`。同一病例和配置可以复用输出目录续跑。已核实说话人的录音可使用下文的 `prepare` 和 `run`。

整批缺少说话人标注时，先准备候选病例。

```bash
cd /data/code/WoundCareAI
/data/conda_envs/envs/wound-asr/bin/python scripts/interviews/sop_dialogue_role_smoke.py \
  --batch-id 20261210 --prepare-batch \
  --out data/processed/interviews/sop_evaluation/20261210-reference-draft-v1
```

`batch_status.json` 记录每次问诊的角色分布、候选评分事实数和处理状态。`cases/` 保存逐场角色草稿、证据和失败信息。`reference_review.csv` 收录已抽取到评分证据的病例，供医护按原稿核对说话人和引文。批量准备只生成候选和审核材料，原脱敏稿与人工标签由既有工作流维护。中断后可用同一命令继续，已保存场次和人工审核表可以复用。需要重做已记录的失败场次或已修订的原稿时使用新的输出目录。

对于已有患者或照护者角色草稿、但没有可评分事实的病例，使用 `--prepare-batch --retry-evidence-from <原准备目录> --out <新目录>` 重抽证据。程序核对并复用原角色映射，只处理符合这两个条件的病例，按固定原因汇总候选拒绝情况。已有病例和审核表可继续用于原批次。

五组共享 `--max-turns` 指定的医生动作预算，最后一次动作保留给收尾。医生提出待患者回答的问题时使用提问动作，包含以句号结尾的确认或补充请求。收尾仍含新问题、医生输出结构不合格或本机模型 JSON 不合格时，同一动作可修正一次。

连续第三次提交同一问句时跳过该问句，并请求医生换主题或收尾。若换主题的请求仍产生重复问句或格式错误，同一动作用一次专门的收尾请求，要求写出已有依据的记录和待核对事项。报告分别统计主动收尾、到限收尾和这类循环收尾。收尾输出未通过校验时保留已有话轮和失败原因。

患者答话与模型自报的证据标注独立校验，丢弃无效标注并保留有效答话。连续不同问题收到相同的实质性答话时，同轮可重新核对一次回答是否相关。修正后仍重复时，向医生提供最近话轮和连续重复次数，用于换题或交接。盲评直接核对实际话轮和医生记录。多个否认项共用一句简短回答，或记录的否认、拒答只引用不确定回答时，记录复核标记。记录评分引用跨字段、缺少条目编号或引文不匹配时，逐条复核受影响的事实，记录证据限于同字段条目和摘要。逐场 CSV 记录停止原因、失败阶段、重复答话和校验修复情况。

运行规则更新后，复用同一个 `case_packet.json`，通过可重复的 `--case-id` 先选择少量病例，另建结果目录。可以用 `--suite pair --sop qwen` 先检查无 SOP 和 Qwen SOP 两组。用 `demo_009_e001` 核查连续同问与复合问题的证据，用 `demo_004_e001` 核查收尾和换药信息。检查实际话轮、终稿和评分证据后，再决定是否扩到整批。

对已结束的试跑，可以用 `sop_dialogue_evaluation.py rescore --report-dir <原结果目录> --out <新结果目录>` 单独复评评分失败的场次。复评使用原评审模型和核验规则，保留原对话、已通过的评分和原试跑目录。新报告记录复评数量、恢复数量和原记录的校验值。

原评分失败且提示对话引文无效时，可加 `--repair-dialogue-evidence`。复评先为失败场次生成一份新评分，再将其中引用无效的采集评分逐项交给原评审模型。替代引文须逐字匹配患者原话。整场评分再次通过校验后才计入覆盖率。患者偏离评分的引文仍按原流程整场校验。此选项允许用新版评分代码生成单独的工程诊断报告，记录评分代码校验值和修复项数，原有已评分场次继续使用历史评分。

原场次因收尾含问句而失败时，可用 `recover-closing --report-dir <原结果目录> --case-id <问诊编号> --arm with_sop --out <新 JSON 文件>` 诊断能否从已保存话轮生成交接记录。该命令用原医生模型生成一次记录，检查格式和引用编号，保留原失败状态与输入文件校验值。生成的记录供本机核查，不更新原话轮、终稿覆盖或配对统计。

加 `--from-recovery <已有恢复 JSON>` 可直接复查同一份记录。已知字段标记为 `uncertain` 或 `unknown`，且无可定位的患者话轮或同字段适用既往资料时，派生记录将其移入待核对交接。交接使用通用说明和空引用，避免沿用缺少来源的数值或描述。结果另存，包含原恢复文件的校验值和移入交接的原记录编号。该选项无需调用模型，语义准确性仍需人工核查。

### 固定话轮的终稿对照

`sop_dialogue_record_pilot.py --report-dir <原结果目录> --case-id demo_003_e001 --arm with_sop --out <新 JSON 文件>` 用原医生和评分模型比较直接生成终稿与附上已校验患者引文后生成终稿。两版终稿使用同一份保存的问答、字段目录和适用既往资料。原收尾话术、终稿、病例参照、模拟患者披露标注和评分均从生成端输入中移除。引文提取与写终稿使用同一医生模型，候选引文按字段、说话人和逐字匹配校验。

两版留存率采用同一个分母，以原对话判为采集正确的事实 ID 为准。评分调用沿用相同的盲评协议。报告记录每版正确记录的事实数量、记录警告、无据或矛盾陈述和采集判定变动。任一版重评采集时改变事实判定，汇总留存差留空，供核对评分波动。结果单独保存，适用于单场工程试跑。

已有终稿因评分失败而缺分时，可用相同入口加 `--rescore-from <已有终稿对照 JSON>`。使用原评分模型复评缺分版本，两份终稿和已通过的评分沿用原文件。复评提示列出本次可以引用的实际记录编号，仍须通过逐字引文校验。每版记录各自的终稿哈希、评分协议、提示版本、评审模型和尝试。允许一次缺分复评，失败时保存待人工审核项。补齐后若两版评分提示不同，报告标注混合协议工程对照。

### 评分更新与参考事实

评分协议更新时，在复评命令中加 `--all`，用同一版评分代码重新评估原试跑目录的全部已保存对话。新报告保留评分代码版本和原对话的校验值。

多个事实共用同一条引文时，复评会在逐场 CSV 计数，并在 `review/` 留下相关字段、事实和引文。审核时沿着参照原话核对这些事实表达的内容是否相同。同一句话中的不同信息可分别计分，例如疼痛、特定体位诱发疼痛和影响睡眠。

用 `rescore --all --reference-review <已填写的参考事实审核表>` 可以按复核后的核心事实重新评分。先对照原脱敏稿复核事实的字段、时段和含义，将同义重复项保留一个核心项。与字段无关、无法支持参考事实的内容应移出角色材料。报告保留审核表校验值，两组采用同一份审核决定。原有话轮仍由旧病例包生成，结果用于排查评分和角色材料。验证修订后的患者模拟时，使用审核表重新运行原两个病例。

## 四组先导对照

| 组别 | 问诊方式 |
| --- | --- |
| `A_usual` | 医护按日常方式问诊和记录 |
| `B_checklist` | 医护使用同一字段字典和固定顺序清单，可按情况追问 |
| `C_qwen` | 医护使用冻结的 Qwen 分支草案，可补问、更正或接管 |
| `D_codex` | 医护使用冻结的 Codex 分支草案，可补问、更正或接管 |

四组应看到相同的基础资料。三个辅助组统一主界面、字段、记录和结束核对方式。统一录音方式、演员披露规则及问诊停止口径。如果试验界面尚未共同实现两份草案，可由同一套主持人脚本呈现指定版本的提示，演练并记录执行偏离。正式试验前保存四组的实际执行协议和草案版本。一份暂停的会话可以用人工方式完成，记录原因和实际工作量。

预设 A 与候选动态 SOP 的主要比较，另外比较 B 对 A、动态 SOP 对 B 和 C 对 D。先导数据用于排查执行、校准评分及估计方差。若用先导结果选择候选动态版本，正式的主要比较使用新的病例和数据。

## 本地合成回放

```bash
python3 scripts/interviews/sop_evaluation.py \
  --out data/processed/interviews/sop_evaluation/replay_v1
```

默认读取本批次的 `sop_input.json`、`qwen_sop.json` 和 `codex_sop.json`。材料在其他目录时添加 `--comparison-dir`。`report.md` 展示每组覆盖率和配对差值，`report.json` 包含输入校验值和逐病例结果。

自动合成回放中，A 使用预设字段子集作为代理，B 按固定顺序各问一次。真人试验的 A 组由医护按常规完成，B 组可以根据回答主动追问。合成回放使用字段脚本生成患者回答，同一执行器生成待复核清单。报告分别列出采集覆盖、追问和先决条件，例如多处伤口场景下是否先确认指代再采集时间。医护与患者的实际耗时由后续互动记录。

本地问诊模型服务可用时，可以增加同模型有无 SOP 的合成病例对照。

```bash
python3 scripts/interviews/sop_evaluation_model.py \
  --model qwen-vl-wound \
  --llm-base-url http://127.0.0.1:8001/v1 \
  --sop codex \
  --out data/processed/interviews/sop_evaluation/model_v1
```

首测时可重复指定 `--case-id` 缩小病例范围。两组共用合成患者和评分。有 SOP 组收到冻结的流程指引，模型仍然选择下一问。脚本按模型声明的字段和动作给出合成回答，问句与字段的实际一致性可用输出轨迹复核。无 SOP 组也能看到相同的字段名称。

## 基于录音的双模型问诊

这项实验由同一医生模型用中文自然提问。患者模型依据已审核脱敏录音抽取的事实，以第一人称回答。医生只能看到字段名称与已交互的话轮，有 SOP 组另收到冻结的流程指引。患者不接收组别标识或 SOP。演员自报的事实编号用于排查披露偏差，评分仍需核对实际话轮中的证据。评分模型不知道组别，分别核对对话采集和最终记录，并标记患者复述的偏离及医生记录中缺乏依据的陈述。

### 三种参照各自回答的问题

| 参照 | 评价内容 | 判断口径 |
| --- | --- | --- |
| 录音证据事实 | 录音中已经出现的事实，在模拟中能否被重新采集和正确记录 | 逐条保留脱敏引文、说话者、伤口范围和时间。原录音未涉及的项目保持未知。发现录音外的陈述时，先区分可核实矛盾与缺乏证据，并核查是模拟患者提供的还是医生自行记录的。 |
| 专家审定的标准化病例 | 是否采齐了所有适用的必要项目，追问和收尾是否合理 | 在试验前由伤口医护冻结可获得的答案、适用条件、可接受的下一问和结束条件。对于历史录音缺少的关键信息，用独立设计并经审核的标准化病例测试。 |
| 实际常规人工问诊 | SOP 相比当前工作方式有多少增益 | 使用相同的标准化病例和评分，安排新的真人问诊。原录音可用于描述实际工作流和构建候选模式。 |

同一份录音一边用于定义可见事实、一边给录音中的原问诊计分，会造成循环评价。双模型试验将同一份证据清单作为两组的共同参照，比较两组对同一事实的重新采集；人工与 SOP 的优效检验在新病例上做。模型先问同模块内哪一个问题可以有多种合理答案，只有经专家预先确认的必要依赖才用于判定顺序错误。

### 服务器操作

在持有已复核脱敏稿和模型服务的服务器运行。准备阶段仅访问清单已经授权、转写和脱敏复核均通过的转写片段。使用应用已有的问诊分段，同一录音的不同问诊分别整理。

```bash
cd /data/code/WoundCareAI
/data/conda_envs/envs/wound-asr/bin/python scripts/interviews/sop_dialogue_evaluation.py prepare \
  --batch-id demo_2026_11_17_all --limit 1 \
  --out data/processed/interviews/sop_evaluation/dialogue_case_smoke
```

`case_packet.json` 含证据链接，`reference_review.csv` 为本机审核表。审阅原脱敏录音事实后，把直接可证实且对该病例重要的事实填 `core`，可用于演员背景的事实填 `context`，需要移出角色材料的事实填 `remove`。候选事实均需填写决定和审核人编号。对于转写或抽取遗漏，先核对原稿并保存修订后的参考事实。录音缺失的事实留给独立标准化病例验证。审核表、话轮和证据位于项目受控目录。

也可用 `sop_dialogue_evaluation.py review-reference --case-packet <病例包> --reference-review <已有审核表> --reviewer <实际审核人代号>` 在终端逐条填写。可重复指定 `--case-id` 只审核选中病例。每条决定立即保存，输入 `q` 暂停，重新运行会继续填写待审核条目。

```bash
/data/conda_envs/envs/wound-asr/bin/python scripts/interviews/sop_dialogue_evaluation.py run \
  --case-packet data/processed/interviews/sop_evaluation/dialogue_case_smoke/case_packet.json \
  --doctor-model qwen-vl-wound --patient-model qwen-vl-wound --judge-model qwen-vl-wound \
  --sop qwen \
  --out data/processed/interviews/sop_evaluation/dialogue_qwen_smoke
```

这条命令可用同一服务检查角色隔离，医生、患者和评分请求上下文独立。更换 `--patient-model` 和 `--judge-model` 可验证结果对患者模型和评审模型的敏感性。使用 `--reference-review <已填写表>` 可固定核心评分事实。`--sop fixed_checklist` 检查固定步骤对同一医生模型的影响，`--sop codex` 使用另一版冻结流程。`report.md` 和 `report.json` 记录分母、配对差、失败次数及运行配置，含话轮的审查材料位于 `review/`。

### 五组标准化病例对照

用现有 24 个标准化病例（12 对）运行双模型评估时，先冻结病例包。这一步无需运行模型或读取录音。默认病例包的事实、适用性及披露方式待医护审核，也可通过 `--cases` 读取同格式的新版病例。

```bash
python3 scripts/interviews/sop_dialogue_evaluation.py prepare-standardized \
  --out data/processed/interviews/sop_evaluation/standardized_v1
```

在模型服务所在服务器运行下列命令。默认比较同一医生模型下的无 SOP、固定清单、Qwen 草案、Codex 草案和 Qwen 草案去显式条件提示。使用 `--sop codex` 可换为 Codex 草案的条件消融。各组收到相同的字段目录、患者开场话语和适用范围已标注的既有资料。消融保留问法、步骤顺序、补问步骤、复用设置和收尾内容，医生仍可根据患者实际回答自行追问。`--limit 1` 只跑一个病例用于验收，整批运行时移除此参数。正式试验使用填写后的 `--reference-review` 和独立冻结的病例。

```bash
/data/conda_envs/envs/wound-asr/bin/python scripts/interviews/sop_dialogue_evaluation.py run \
  --case-packet data/processed/interviews/sop_evaluation/standardized_v1/case_packet.json \
  --suite study --sop qwen --limit 1 \
  --doctor-model qwen-vl-wound --patient-model qwen-vl-wound --judge-model qwen-vl-wound \
  --out data/processed/interviews/sop_evaluation/study_smoke_v1
```

患者和评分模型可通过 `--patient-llm-base-url`、`--judge-llm-base-url` 使用同机其他服务。中断后沿用原命令和输出目录，加 `--resume`。已保存的成功和失败场次均保留。各场次的数值和状态见 `run_metrics.csv`。同病例的重复试验先平均，再按病例配对；区间按原始录音或标准化病例族重采样。评分缺失时报告配对分母，并用缺失分数从 0 到 1 的范围显示结果的敏感性。适用于本次就诊并由医生明确引用的既有资料可计入记录正确率，对话采集率只计患者在本次对话提供的信息。

### 独立人工盲评

```bash
python3 scripts/interviews/sop_dialogue_adjudication.py export \
  --report-dir data/processed/interviews/sop_evaluation/study_smoke_v1 \
  --out data/processed/interviews/sop_evaluation/study_blind_v1
```

协调员保管 `coordinator/` 的场次对应表，分别把 `assessors/` 中两份材料交两位评审。材料含人工可定位的原始话轮与记录，隐藏模型、组别、来源编号和自动评分。每位评审使用自己的代号和材料独立填写。完成后使用 `compare --review-root <盲评目录> --out <新目录>` 汇总一致性并导出需要第三人裁决的条目。材料可能因问诊风格让评审推测组别，解释结果时报告这一限制。

### 论文验证

1. 已用于生成 SOP 的批次先用于排查错误。正式比较按患者及来源录音分组留出独立数据，冻结 SOP、参考答案、对照条件和主要终点。不同批次的患者也可能重叠，需要按授权范围内可确认的分组核对。
2. 将同一医生模型的自由问诊、固定清单和条件分支流程作为三种干预。要独立估计分支的作用，加做同一套字段与问法有无分支的消融。使用成对病例检验当前回答相同、前序伤口状态不同的场景。
3. 先由两位独立医护复核参考事实和一部分模拟话轮，报告语义评分的一致性、患者模型偏离和有无 SOP 各自的失败分母。自动引文核验只能证明文字证据存在，事实含义与临床适用性仍由独立医护核对。
4. 对独立病例报告每病例的正确采集率和正确记录率、配对差与区间、提问数及必要追问错误。再用真人标准化患者复验主要现象。模型推理耗时和真人问诊耗时分别报告。

## 导出真人先导试验材料

```bash
python3 scripts/interviews/sop_evaluation_pilot.py \
  --out data/processed/interviews/sop_evaluation/pilot_v1
```

输出目录需使用新路径。协调员留存 `coordinator/manifest.json` 的随机种子和病例材料摘要。同一份病例材料及相同 `--seed` 可复现排班。病例及字段处于待审状态。

脚本按 12 对共 24 个合成病例安排 96 场，每个病例四组各一场。12 个医护代号各有 8 场、每组 2 场，前四场与后四场各覆盖四组一次。每个出场序号的组别均衡，同对病例的两个变体分给不同医护。同一病例的四组使用同一演员代号。`encounter_order` 是该医护的出场顺序，协调员仍需安排实际时段、错开演员场次并预留休息时间。

| 导出文件 | 阅读与填写方式 |
| --- | --- |
| `field_review.csv`、`case_review.csv` | 伤口医护在试验前确认字段适用性、关键程度、充分答案、可接受的下一问和交接要求，留存决定、依据和流程版本。需要改动时先修订病例，再生成新版材料。 |
| `coordinator/allocation.csv`、`coordinator/manifest.json` | 协调员保存分组、角色对照和随机种子。按每次问诊向医护提供当前分组执行材料。 |
| `actors/case_cards.md`、`actors/schedule.csv` | 演员只接收分配给自己的卡片和场次，按规定何时主动提供、被问到才提供或保留未知。标为既有资料的事实由主持人给四组提供同样的材料。 |
| `coordinator/operations.csv` | 填写完成、中断及执行偏离，分别记录患者总耗时、医护询问、校对和交接用时。患者总耗时按会话开始到核对完毕的秒数，不能通过相加医护用时推算。 |
| `assessors/session_index.csv`、两个 `field_scores.csv` 和两个 `session_scores.csv` | 用 `run_id` 管理录音转写和最终记录，移除模型名、组别、医护及演员标识后交两位评审独立评分。分别把对应评分表交给两位评审。路径特征可能提示分组，评分前不向评审披露映射。 |
| `assessors/adjudicator/` | 第三位医护裁决分歧，保留两份原始评分和证据定位。 |

## 评分口径

1. 开始前确认哪些事实适用、原本可获得且必须采集。确认答案所需的细节和时间、伤口范围。患者主动披露或经核对可用的正确资料同样计入。用 `dialogue_evidence_ref` 指向具体话轮或资料条目，用 `record_evidence_ref` 指向最终记录条目。
2. 对话和记录分别填写 `correct_complete`、`correct_partial`、`missing`、`wrong`、`unavailable_acknowledged` 或 `not_applicable`。正确但属另一处伤口或不适用于当前时段时，记录 `wrong` 和 `scope_error`。确实不可获的推荐事实从主终点分母排除，另评有无如实交接。应可获取的事实在出现漏采时仍保留在分母。
3. 每场的正确采集率为正确且充分获取的事实数除以该场适用且可获取的必采事实数。记录正确率独立计算。盲评员另外标记必需的补问是否遗漏、何时多问、最终是否过早结束及交接是否完整。将影响评分的重复问和关键错误定位到话轮。
4. 记录全部分配的会话及中断原因。只有具备足够资料才能评分，保留缺失标记并在分析前约定缺失规则。先导报告写出每组分母、原始差值和执行偏离。正式报告按病例及医护处理重复测量，报告百分点差和 95% 置信区间。

当前病例为合成材料，导出不会联系医护、召集演员或使用患者记录。开展真实门诊研究前由项目方确认适用的临床与伦理审批，并单独验证患者结局。[DECIDE-AI](https://equator-network.org/reporting-guidelines/decide-ai/)
