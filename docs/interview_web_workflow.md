# 问诊语料与 SOP Web 工作台

本文说明如何在现有 WoundCareAI Web 页面中处理医患问诊音频，并完成脱敏与 SOP 草案审核。入口为 `/interviews`，使用现有 Web 登录，不新增账号体系。页面顶部五个步骤按钮可切换工作区；每次只显示当前步骤，打开已有批次时会定位到下一待处理阶段。

## 工作流

1. **上传音频**：选择「追加到已有批次」或「新建批次」。追加时从列表选择目标批次，新录音沿用该批次的样本编号顺序，从待授权开始。新建时可填写批次编号，也可由系统生成。支持 WAV、MP3、M4A、FLAC、AAC、OGG、OPUS，原始文件名不进入批次清单。
2. **本地转写**：管理员明确确认录音授权后，调用服务器上的 Qwen3-ASR 与 ForcedAligner。同一批次新增的待转写音频可一次加载模型后逐份处理。每段转写可编辑，并可标注患者、医护、照护者等说话人。点击时间范围可以回听对应片段。
3. **脱敏复核**：规则和本地 LLM 生成候选。模型输出被截断或结构无效时，系统会缩小片段批次重试。重试仍失败的样本继续保持待处理，日志给出片段编号和原因。管理员逐段对照受控原文和脱敏结果，编辑后保存或确认。已确认样本可点击“修订已确认稿”，修改对应片段并填写修订原因。全部样本确认后才能继续。
4. **SOP 归纳与审核**。结构化抽取完成后，可以先复核观察，再生成 SOP 草案。也可以在「SOP 节点评审」点击「用全批脱敏文本生成试审草案」。系统按问诊段分批研读每份录音的非空脱敏文本，将研读线索与已有可用观察归并，并从全批识别的主题检索专业资料。两种方式都可核对问题、字段和引文，逐节点批准、修改或驳回。
5. **问诊模拟**。按固定 SOP 快照输入虚构回答，可选择草案顺序、已审核拓扑或伤口现状试跑。会话支持澄清、字段缺项和逐事实复核。见 [模拟问诊手册](interview_simulation_sandbox.md)。

候选 SOP 以 `draft` 状态用于评审和模拟。已确认的转写保持锁定。未完成的转写和脱敏任务可续跑缺失样本，并保留已保存的审核稿。

追加录音后，已有样本继续使用此前的转写、脱敏和抽取结果。已完成的观察评审在来源与概念定义一致时继续有效。已有 SOP 提示待重建，完成新增样本的处理和观察复核后可生成新版，旧草案和历史模拟会话仍可回看。追加时按文件校验值检查重复音频，出现重复时整次提交退回。

### 一份录音包含多次问诊

在「转写与校对」打开待确认稿，回听后在下一次问诊的首个片段勾选「从本段开始新问诊」。也可保存校对稿后点击「模型建议分段」，用已配置的本机模型建议起点，回听核对后采纳。每个问诊段至少有一条非空转写，首次问诊从录音首段开始。确认后保留原录音、样本号和时间戳，按问诊段分别脱敏和抽取。观察证据记录原片段和问诊段号。

分段以转写片段为单位。已经确认且没有分段记录的历史录音按一段读取。如果同一个转写片段跨越真实的问诊边界，复核时以回听为准，需要精确切开时先在受控服务器上拆分原音频，再按独立录音上传。

## 接入专业知识库

本地知识库的默认路径为 `data/knowledge/interview_sop.json`。如 Web 服务设置了 `WOUNDCARE_SOP_KNOWLEDGE_BASE`，在 CLI 使用同一个值。专业资料审核需要核对来源、摘要和适用场景。

```bash
cd /data/code/WoundCareAI
ASR_PY=/data/conda_envs/envs/wound-asr/bin/python
PIPELINE=/data/code/WoundCareAI/scripts/interviews/offline_sop_pipeline.py
"$ASR_PY" "$PIPELINE" knowledge-status
"$ASR_PY" "$PIPELINE" knowledge-import
"$ASR_PY" "$PIPELINE" knowledge-status --list-pending
```

默认导入项目内的公开资料与医院资料包 `configs/interview_sop_public.json`，补入的片段进入待审。已有编号继续使用原片段和审核记录。可用 `--input` 选择其他同结构资料包。

用 `knowledge-status --chunk-id <片段ID>` 查看出处与正文。医护复核后，用 `knowledge-review --chunk-id <已复核ID> --status approved --reviewer "<实际审核人>"` 登记结果。支持一次输入多个明确的片段 ID。系统自动登记 ISO 时间，并在重新生成 SOP 时读取审核后的知识库。片段以 `concept_ids` 关联 [标准字段目录](../configs/interview_concepts.json)。

生成 SOP 时，服务按观察或全批研读得到的标准字段检索已审核资料，优先覆盖不同字段，再补充同主题资料。归并请求在预算内按字段和不同录音轮转取样，优先使用已标注说话人的提问、回答、医护所见与明确安排。节点引用须来自支持该采集字段的逐字引文。旧观察中发言类型或说话人缺失的引用可标为待核对。明确安排的换药保留计划标记，供评审时核对时间。试审草案显示研读覆盖、归并输入及节点最终引文的录音份数，也分别显示脱敏语料和专业资料的引用。知识库新增已审核资料后可重建。

首次纳入已审核资料、修改已审核内容或撤下资料后，现有草案会提示待重建。在「SOP 优化」点击生成新版，重新核对节点和拓扑。系统记录本次检索使用的知识库修订及片段 ID，新旧草案可分别回看。

已有草案时，可以在「SOP 节点评审」点击「重新生成全批试审草案」。新版生成成功后，原草案和评审归档，可从「SOP 版本」回看。

「SOP 节点评审」按采集字段显示问诊模块。可用「问诊模块」筛选卡片。跨模块或使用未归类字段的问题放入「待归类」，保存字段修订后更新归类。评审序号随展示顺序连续排列，节点 ID 沿用模型编号，供评审、拓扑和模拟引用。

生成新草案时依次归纳就诊目的、伤口基本信息、伤口现状与变化、患者病史、过敏与用药、伤口处理与后续照护、患者期望与结束核对。同一字段、同一采集目的的问法可归并，独立采集事项各自保留。新草案记录模型返回数与校验排除数，可展开查看各排除项的位置、标准编号及原因。

### 用问答轨迹发现分支

全批研读同时标注医护实际提问和患者或照护者的回答。系统用标准概念归并问法，按脱敏引文在同次问诊中的位置配对。在「SOP 节点评审」展开「问答轨迹与分流证据」，可以查看实际路径、每类回答的下一问分布、未对齐的后续与引文。录音末尾的去向记为未观察到。未归并提问会中断路径，避免把前后两问直接拼接。

转移统计按同次问诊中每个标准问题的首次提问计数，显示可观察去向的分母。程序对同一个问题的下一问分布做平滑，并记录在至少八成共同出现的问诊中保持同向的顺序。留一录音验证比较仅用当前问题与加入本轮回答后的下一问命中数。统计描述语料中的问法，采集范围和结束条件由医护审核确认。 [MedConsultBench，问诊逻辑与回放指标](https://arxiv.org/html/2601.12661v1#S3.SS3)

程序给问题之间的边按出现的问诊数计权，优先展示最少支持的边也有较多问诊佐证的实录路径，同时保留实际出现的其他路径。SOP 归并和拓扑生成的提示包含预算内的路径、转移和先后统计。分流可引用带样本分母的问答证据。相同回答因此前字段状态而出现不同去向时，作为评审线索呈现。 [从对话提取策略，EMNLP 2024](https://aclanthology.org/2024.emnlp-main.1060/)

## 配置问诊拓扑

已有独立疼痛或渗液问题时，优先点「建立分流草案」。系统保留当前 SOP 的通用采集顺序，在症状明确肯定后进入相应细节补问。补问完成后回到下一道主干问题，各条路径经末尾问题后结束。预览显示主干和条件补问数量，保存前检查每条路线是否都经过主干。

已有 SOP 草案时，在「SOP 优化 → 问诊拓扑」点击「模型生成拓扑草案」。模型参考当前节点、审核通过的脱敏转写、同次问诊内带引文的回答示例和后续主题，以及相关已审核知识片段。只有至少一个可达节点能随回答进入不同去向，模型草案才能进入预览。流程图上方可直接点选这些分流节点。规则中的「模型理由与引用」可展开核对。缺少引用的理由按流程假设看待。

系统优先给模型列出可核对的补问候选。候选来自相邻问题的共同字段，或来自不同问诊中明确肯否与后续主题的对照。模型审核明确否认时能否略过这一个补问，保留通用采集。选中分流节点时，「分流试例」显示规则引擎实际匹配的字段状态和下一问。医护可用这些试例复核适用条件。

生成结果先在编辑器预览。修改后可保存草案，审核通过后点「批准用于沙盒」。留存的引用绑定原规则，修改条件或去向后可按新规则重新核对。节点版本变化时，需要重新校验和审核相应拓扑。

在「SOP 优化 → 问诊拓扑」按问诊模块选择入口、待编辑问题及目标，为每个节点配置默认去向与可选条件。相同节点的条件按优先级数字从小到大检查，命中首条即进入目标节点。没有命中时走默认去向。目标可选另一问题或「结束问诊」。模型和对照预览会标明可能被跳过的 SOP 问题，以便复核分流依据。

- 条件可用本节点采集字段的状态、明确肯定或否定、精确值。未知、拒答、缺失和冲突可以单独配置，匹配值时要求信息明确。
- 用流向图核对入口、去向和结束路径。全图须无环，每个纳入节点必须从入口可达，且必须配置一个默认去向。
- 草稿可随时保存。点击审核确认后，当前版本才可在「问诊模拟」中选择。SOP 草案、节点评审或概念定义变化时，需要核对并重新审核拓扑。

用不同虚构回答测试分支时，核对分支命中记录、实际到达的问题与未进入的问题。未进入节点的字段不计入这条路径的缺项。

### 比较本机模型与另一份拓扑草案

对照命令从工作台使用的拓扑生成入口冻结一份材料。导出的 `topology_input.json` 包含当前 SOP 节点、标准字段、经确认的脱敏摘录、同次问诊线索和检索到的已审核知识片段。导出后核对摘录与专业资料是否在约定的共享范围内，再将材料发给对照方。

```bash
cd /data/code/WoundCareAI
ASR_PY=/data/conda_envs/envs/wound-asr/bin/python
TOPOLOGY=scripts/interviews/topology_comparison.py
PACKET=$("$ASR_PY" "$TOPOLOGY" export --batch-id demo_2026_11_17_all)
printf '材料文件 %s\n' "$PACKET"
"$ASR_PY" "$TOPOLOGY" baseline --packet "$PACKET"
```

在本地用 SCP 下载命令打印的材料路径，保留原文件作为本轮输入。`baseline` 使用同一份输入和工作台的生成与校验逻辑，在同目录记录本机 Qwen 结果。Qwen 两次尝试后仍只有串行去向时，对照会保留该串行图供回放，并记录分流校验结果。

在工作台点「载入 Qwen 对照」，可预览当前 SOP 版本最近一次基线。页面会标出首开时的「顺序模板」、待保存的模型草案或已保存的拓扑。有效基线载入后可查看分流试例，复核后再保存。

用 `inspect --packet "$PACKET"` 查看草案修订、纳入的问题编号、未纳入原因和摘录覆盖。问题编号允许跳号。批次录音数、匹配问诊次数和实际送入模型的摘录组数各有独立口径。把 `topology_input.json` 给对照方，Qwen 的 `qwen_topology.json` 留在服务器即可。

Qwen 基线未通过校验时，可运行 `baseline --packet "$PACKET" --retry-invalid`，沿用原材料并归档先前的失败结果。重试请模型只提议回答条件，程序沿 SOP 节点顺序生成兜底，最后一个节点的兜底为 `null`。对于条件列表，程序补齐省略的等于运算符，按每个起点的列表顺序分配省略的优先级。模型用 `=` 或 `==` 表示等于时，程序统一为 `eq`。条件分支继续按同一套规则校验目标节点、字段和可达性。对照结果会标明兜底来源。如果模型把 `present` 或 `absent` 填进 `state`，系统将字段目录支持的明确肯否条件规范到 `assertion_status` 并记录调整。

模型草案出现同优先级条件时，系统先检查较早规则筛选后剩下的回答。能安全排序的条件保留原有优先顺序并重新编号，调整记录随草案保存。同一个回答可能同时命中条件且去向不同，则要求模型明确先后。

模型重复输出同一个条件时，系统按首个生效的优先级保留去向。同去向的引文和理由会合并。最高优先级并列且去向不同的条件须由模型或审核者选定。重试沿用相同材料，集中核对最有依据的分流，保留完整的 SOP 兜底问序。

对照方交回的 JSON 须包含 `input_revision` 和 `topology`。`topology` 使用工作台的入口和规则格式。可在 `test_cases` 中给出虚构场景，每项包含 `case_id` 和 `states`。`states` 是标准字段状态列表，每项填写 `concept_id` 和 `state`。已知字段同时填写 `assertion_status` 和 `value`。

```bash
"$ASR_PY" "$TOPOLOGY" import --packet "$PACKET" --candidate "$HOME/topology_candidate.json"
```

结果保存在批次的 `review/topology_comparisons/` 下。`topology_comparison.json` 保存两份草案、有效分流节点和相同字段状态下的实际路径。回放用于比较路由规则，字段状态来自预先设定的虚构场景。工作台当前拓扑和对照结果各自有独立的记录。

## 审核与留痕

- 所有页面和 API 复用当前单管理员登录；审核人记录为当前配置的 Web 用户名。
- 转写按钮要求管理员逐批勾选授权确认；系统记录授权状态、审核人和时间。该勾选是工作流记录，不替代机构伦理、患者知情同意或数据使用授权文件。
- 转写和脱敏按样本逐一确认；SOP 按节点登记 `approve`、`edit` 或 `reject`。修改或驳回必须填写理由。
- 转写和 SOP 评审提交时核对加载时的版本。切换批次或样本后，旧请求的响应会被丢弃。SOP 只保存修改过的节点，因此其他节点的审核人和时间得以保留。发生版本冲突时，页面保留当前编辑，可重新加载评审后核对再提交。
- 批次清单记录阶段状态、审核人和时间；额外的操作事件写入 `review/web_workflow_audit.jsonl`。
- 保存已确认脱敏稿的修订时，原稿、原确认信息和修订原因归档至 `review/redaction_revisions/`。受影响样本的抽取、关联的批次 SOP 草案及其评审表一并归档。修订稿确认后，可重新抽取该样本、复核观察并生成新 SOP。已有模拟会话继续按原快照查看和使用。
- 结构化观察的模型文件位于 `annotations/`，人工复核旁存为 `review/observation_reviews.json`，包括修订、理由和历史。读取旧观察时生成稳定编号，不改写旧文件。未标注的否定/未知元数据保留 `null`，不能自动变成明确“不知道”。
- 观察复核绑定原始观察、脱敏证据、前置审核状态及概念目录 hash；来源或定义变化后旧决定失效，需重新复核。版本校验防止旧页面覆盖新审核。
- 已纳入的观察或其来源发生变化时，关联草案标记为「来源已变化 · 待重建」。完成观察复核后，点击「生成新版 SOP」。新草案生成成功后，旧草案与评审可通过 SOP 版本选择框回看。历史模拟会话保留当时的问题快照。
- 旧草案缺少完整的来源版本时，页面使用「历史草案」标记。系统仍检查其引用能否在脱敏语料中核对，以及引用的观察是否已被修订或排除。

## 初始概念目录

目录为 `configs/interview_concepts.json`，提供稳定 ID、中文名、定义、值类型、单位和允许状态。初始目录属于开发定义，仍需医护确认适用范围，不包含临床阈值或处置规则。

模型生成的未注册概念保留为候选，可在观察复核时映射到目录中的概念，或填写原因后排除；不会自动创建正式概念。若需要新增定义，由项目维护人修改目录并审核。目录变化会使相关批次既有观察审核失效。

## CLI 观察复核

页面复核与 CLI 使用同一个旁存文件和门禁。已完成转写/脱敏复核的批次可按以下命令处理；固定解释器路径避免误用 Conda base。

```bash
cd /data/code/WoundCareAI
ASR_PY=/data/conda_envs/envs/wound-asr/bin/python
PIPELINE=/data/code/WoundCareAI/scripts/interviews/offline_sop_pipeline.py
BATCH_ID=已完成脱敏复核且尚未生成SOP的批次ID

"$ASR_PY" "$PIPELINE" extract \
  --batch-id "$BATCH_ID" \
  --llm-base-url http://127.0.0.1:8001/v1 --model qwen-vl-wound

"$ASR_PY" "$PIPELINE" observation-review-export --batch-id "$BATCH_ID"
```

已有 `annotations/<demo_id>.json` 会复用，不覆盖。导出文件默认位于 `data/processed/interviews/<batch_id>/review/observation_review_export.json`，其中每条 `decision` 初始为 `pending`。人工填写 `approve`、`edit` 或 `reject`；修订/排除必须填写 `reason`。修改内容时选择 `edit`，保持来源证据不变，未知概念应映射后再纳入。未审条目可保持 pending，导入只保存已有明确决定的条目。

```bash
"$ASR_PY" "$PIPELINE" observation-review-import \
  --batch-id "$BATCH_ID" --reviewer "实际审核人" \
  --input "/data/code/WoundCareAI/data/processed/interviews/$BATCH_ID/review/observation_review_export.json"

"$ASR_PY" "$PIPELINE" build-sop \
  --batch-id "$BATCH_ID" \
  --llm-base-url http://127.0.0.1:8001/v1 --model qwen-vl-wound

"$ASR_PY" "$PIPELINE" review-pack --batch-id "$BATCH_ID"
```

导入时核对来源与审核版本。再次导出需通过 `--output` 指定新的受控文件路径。已有草案时，可在 `build-sop` 增加 `--rebuild`。生成成功后，旧草案与评审归档至 `review/sop_revisions/`。修订脱敏稿触发的归档仍位于 `review/redaction_revisions/`。这两类归档都可以在页面查看。

先生成全批试审草案时，在 `build-sop` 增加 `--include-pending-observations`，完成后照常执行 `review-pack`。旧版抽样试审草案可通过 `--rebuild` 归档重建。

## 服务器配置

服务器需要已有以下本地资源：

- ASR Python：`/data/conda_envs/envs/wound-asr/bin/python`
- Qwen3-ASR：`/data/models_home/asr/Qwen3-ASR-1.7B`
- ForcedAligner：`/data/models_home/asr/Qwen3-ForcedAligner-0.6B`
- FFmpeg：Qwen ASR 无法直接解码上传音频时，工作台从 ASR 环境的 `bin` 目录或系统 PATH 查找 FFmpeg，将录音解码为转写用的临时 16 kHz 单声道 WAV。录音原件和批次校验值保留，临时文件在转写后清理。
- 用于脱敏和 SOP 归纳的本地 OpenAI-compatible LLM API，默认 `http://127.0.0.1:8001/v1`，模型名 `qwen-vl-wound`

更新代码后，安装/刷新 systemd 环境配置：

```bash
cd /data/code/WoundCareAI
sudo scripts/manage_woundcare_services.sh install
```

该脚本会把问诊工作台配置加入 `/etc/woundcareai/woundcareai.env`。默认值与当前服务器目录匹配；若模型或 Conda 环境路径不同，应在安装前用环境变量覆盖对应的 `WOUNDCARE_ASR_*` 配置。然后重启 Web 服务加载配置：

```bash
sudo systemctl restart woundcare-web.service
sudo systemctl status woundcare-web.service --no-pager
```

默认配置包括：

```text
WOUNDCARE_INTERVIEW_PROJECT_ROOT=/data/code/WoundCareAI
WOUNDCARE_INTERVIEW_UPLOAD_TMP=/data/tmp/woundcare-interviews
WOUNDCARE_ASR_PYTHON=/data/conda_envs/envs/wound-asr/bin/python
WOUNDCARE_ASR_BACKEND=qwen3-asr
WOUNDCARE_ASR_MODEL_DIR=/data/models_home/asr/Qwen3-ASR-1.7B
WOUNDCARE_ASR_ALIGNER_DIR=/data/models_home/asr/Qwen3-ForcedAligner-0.6B
WOUNDCARE_ASR_DEVICE=cuda
WOUNDCARE_ASR_GPU_MEMORY_UTILIZATION=0.7
WOUNDCARE_LLM_BASE_URL=http://127.0.0.1:8001/v1
WOUNDCARE_LLM_MODEL=qwen-vl-wound
```

本地浏览器通过 SSH 隧道访问既有 Web 端口时，使用当前项目的登录流程，然后打开 `http://127.0.0.1:7861/interviews`。

## 单张 A100 的模型切换

当前 A100 还可能运行占用约 72 GiB 显存的 Qwen3.6-35B vLLM。转写前先释放这部分显存：

```bash
sudo systemctl stop woundcare-qwen.service
nvidia-smi
```

确认显存已释放后，在页面启动转写。转写任务完成后，再启动 LLM 服务用于模型分段建议、脱敏、观察抽取和 SOP 归纳：

```bash
sudo systemctl start woundcare-qwen.service
curl -fsS http://127.0.0.1:8001/v1/models
```

如果 Qwen 服务不由 systemd 管理，请用现有的 vLLM 启停方式操作；不要在显存不足时并行启动两个模型。

## 数据和日志位置

相对 `/data/code/WoundCareAI`：

- 原始音频：`data/raw/interview_audio/<batch_id>/`
- ASR 原始结果：`data/processed/interviews/<batch_id>/asr/`
- 可校对转写：`data/processed/interviews/<batch_id>/transcripts/`
- 脱敏候选和受控对照：`data/processed/interviews/<batch_id>/redaction/`
- SOP 候选：`data/processed/interviews/<batch_id>/sop_candidates/`
- 结构化观察：`data/processed/interviews/<batch_id>/annotations/`
- 观察复核：`data/processed/interviews/<batch_id>/review/observation_reviews.json`
- 医护评审表：`data/processed/interviews/<batch_id>/review/sop_review.csv`
- Web 审核事件：`data/processed/interviews/<batch_id>/review/web_workflow_audit.jsonl`
- Web 后台任务状态与日志：`data/processed/interviews/<batch_id>/review/web_workflow_state.json`、`review/web_jobs/`

上传暂存目录默认是 `/data/tmp/woundcare-interviews`。应用会将目录权限设为仅服务用户可访问，并以仅所有者可读写的权限保存音频、文本和日志。`data/` 下的数据已由 Git 忽略，不会随代码提交。

发生任务失败时，页面显示最近错误信息。管理员可在服务器检查相应批次的 `review/web_jobs/` 日志；对未完成的转写或脱敏阶段，返回页面再次启动即可补做缺失部分。如果 SOP 候选已生成但评审表生成中断，页面会提供“补齐 SOP 评审表”操作。已确认内容和现有 SOP 评审表不会被覆盖。
