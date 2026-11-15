# A 阶段技术运行手册：医患语音语料与初版问诊 SOP

产品目标、流程要求、角色、验收标准及当前实现状态见[离线语料治理与问诊 SOP 构建产品文档](/Users/chao/code/codex/WoundCareAI/docs/product/offline_corpus_sop_product_spec.md)。本文聚焦服务器上的操作步骤和文件格式。

本文用于启动 A 阶段：离线语料治理与 SOP 构建。当前 SOP 只是**待四段 demo 语音验证的结构骨架**；问题顺序、专科分支和触发条件须从转写语料中归纳，再由资深医护审核。未经审核的候选流程不进入患者端。

## 1. A 阶段交付物

每轮语料处理按一个不可变的 `batch_id` 归档。仓库提供的服务器 CLI 会生成：

```text
data/raw/interview_audio/{batch_id}/demo_001.{wav|mp3|m4a|flac}
data/processed/interviews/{batch_id}/corpus_manifest.csv
data/processed/interviews/{batch_id}/asr/{demo_id}.jsonl
data/processed/interviews/{batch_id}/transcripts/{demo_id}.jsonl
data/processed/interviews/{batch_id}/redaction/{demo_id}.jsonl
data/processed/interviews/{batch_id}/redaction/{demo_id}_restricted_review.jsonl
data/processed/interviews/{batch_id}/annotations/{demo_id}.json
data/processed/interviews/{batch_id}/sop_candidates/sop_candidate_v0.1.json
data/processed/interviews/{batch_id}/review/sop_review.csv
```

仓库 `.gitignore` 已忽略 `data/raw/` 和 `data/processed/`。录音、原始转写和身份映射不得提交到 Git。分享给研发处理前，使用 `demo_001` 至 `demo_004` 这类代号；真实身份映射留在医护受控位置。

### 语料清单字段

每个音频文件一行：

| 字段 | 说明 |
|---|---|
| `demo_id` | 去标识化样本 ID，例如 `demo_001` |
| `audio_path`、`sha256` | 批次内匿名音频路径和校验值，用于追踪文件及防止误替换；不保留原文件名 |
| `format`、`duration_seconds` | 格式和时长 |
| `encounter_stage` | 首诊、复诊、换药、居家随访等；未知则填 `unknown` |
| `wound_type_hint` | 仅记录医护原有描述；不得由模型自行定类 |
| `speaker_roles` | 医护、患者、照护者、不确定，可多选 |
| `authorization_status`、`authorization_reviewer`、`authorization_note` | 使用授权登记；未设为 `approved` 不进入 ASR |
| `asr_status`、`transcript_status`、`transcript_reviewer` | ASR 和人工转写校对状态 |
| `redaction_status`、`redaction_reviewer` | 脱敏及人工复核状态 |

## 2. 单段语音的处理步骤

1. **接收登记**：赋予 demo ID，记录文件校验值、格式、时长、场景和授权状态。无法确认用途或录音来源时暂停处理。
2. **本地 ASR**：生成带时间戳和说话人角色的逐轮转写；保留低置信片段，禁止把 ASR 输出直接当作临床事实。
3. **人工校对**：优先复核药名、部位、否定词、数量/单位、时间和说话人切换。修订另记版本，不覆盖机器原始转写。
4. **脱敏双检**：规则/实体识别先扫描直接标识符，再由本地模型复查，最后抽样人工验收。时间字段要在保留病程顺序/间隔与减少可识别性之间按用途处理。原始音频与身份映射限权保存。
5. **逐轮标注**：拆分问句、回答、追问、观察、决策和交接；每个事实保留原句、来源、否定/不确定状态和时间范围。
6. **跨样本归纳**：合并同义概念，统计遗漏与重复问题，追踪“回答后采取了什么记录/复核动作”。词频只用于检索，不能单独决定 SOP 优先级。
7. **形成候选流程**：LLM 只提出候选问题、字段映射和分支；临床人员核对依据、适用人群、例外、停止条件和转交规则，批准后才发布版本。

## 3. 逐轮标注结构

推荐每个说话轮次一条 JSONL。即使暂时无法规范化，也要保留原话并将状态记为 unknown：

```json
{
  "demo_id": "demo_001",
  "turn_id": "demo_001_t012",
  "start_ms": 45200,
  "end_ms": 50700,
  "speaker_role": "patient",
  "speaker_confidence": "reviewed",
  "raw_text_ref": "restricted://demo_001/audio#45200-50700",
  "deidentified_text": "大概两周前发现的",
  "turn_type": "answer",
  "question_intent": "建立伤口起始时间",
  "concept_id": "wound.onset",
  "assertion_status": "present",
  "normalized_value": 14,
  "unit": "day",
  "temporality": "approximate",
  "source_type": "patient_report",
  "extraction_confidence_raw": 0.91,
  "reviewer": "",
  "review_status": "unreviewed"
}
```

`raw_text_ref` 指向受控原始资料，不把未脱敏原句复制进普通研发文件。模型置信度是复核排序信号，不等于事实正确概率。至少区分：`present`、`denied`、`unknown`、`not_asked`、`declined`、`not_applicable`、`conflicting`。

## 4. 初版 SOP 骨架 v0.1

以下是待语料核验的问题框架。它不是从四段 demo 归纳出的结论，也没有定义任何自动诊断阈值。

| 顺序/节点 | 目标字段 | 初始问题意图 | 触发/后续 |
|---|---|---|---|
| `Q00` 开场与确认对象 | 会话对象、代答关系、当前伤口 | 确认正在讨论哪处伤口、由谁回答 | 伤口身份不清时先澄清，不合并其他伤口信息 |
| `Q01` 主诉与目标 | `patient_goal` | 了解本次最想解决的问题 | 开放式问题；保留患者原话 |
| `Q02` 部位 | `wound.site`、侧别 | 确认伤口位置 | 已有资料需确认是否仍对应当前伤口 |
| `Q03` 起始时间/可能原因 | `wound.onset`、`wound.cause_reported` | 了解何时发现、患者知道的起因 | 允许约数和“不清楚”，不强行补精确日期 |
| `Q04` 近期变化 | `wound.course` | 了解自上次记录以来的变化 | 首诊和复诊可使用不同问法；需与客观测量分开 |
| `Q05` 患者感受 | `symptom.*` | 了解患者感受到的疼痛/不适及其他主诉 | 具体症状字段和任何升级规则需医护审核 |
| `Q06` 当前处理与反应 | `care.current`、`care.response_reported` | 了解正在使用的护理方式及患者观察到的效果/困难 | 记录患者报告，不自动推断疗效 |
| `Q07` 相关背景与支持 | `history.relevant`、`home_support` | 补充可能影响本次护理的信息和居家支持情况 | 由已批准的伤口类型模块决定哪些字段适用 |
| `Q08` 总结确认 | `patient_confirmed_summary` | 用患者易懂的语言回述已记录内容 | 允许更正；修正作为新事件记录 |
| `Q09` 完成/转交 | `session_status`、`handoff_reason` | 结束采集或交给临床人员 | 安全条件由临床团队定稿；模型不得自行生成门槛 |

分支模块先保留占位：压力性损伤、糖尿病足、创伤/术后、静脉/动脉相关伤口。每个模块必须由医护填写 `trigger`、适用人群、必须字段、专业人员专属检查、转交条件和依据来源后，才可从 `draft` 变为 `approved`。

## 5. SOP 节点发布格式

每个节点至少需要如下字段，方便把问题、事实模型和临床依据分开管理：

```yaml
protocol_id: wound_intake_core
protocol_version: 0.1-draft
status: draft
question_id: Q03
concept_ids:
  - wound.onset
question_intent: 建立伤口起始时间
answer_type: approximate_datetime_or_unknown
trigger: wound.onset is missing or stale
branch_rules: []
stop_conditions: []
handoff_rules: []
evidence_refs: []
clinical_reviewer: null
approved_at: null
```

正式发布时要求 `status: approved`、临床审核人、依据和版本生效时间齐全。任何修改都生成新版本，并保留修改原因及历史病例回放结果。

## 6. 服务器 CLI 运行顺序

入口：`scripts/interviews/offline_sop_pipeline.py`。ASR 可选本地 Qwen3-ASR vLLM 后端或 faster-whisper；Qwen3-ASR 模型和 ForcedAligner 均要求传本地目录，Hugging Face/Transformers 离线变量会阻止加载时联网回退。脱敏、抽取和 SOP 构建只访问绑定在 loopback 地址的 OpenAI-compatible LLM 服务。未完成授权登记的音频不能转写。录音、原始转写、受控脱敏复核文件权限设为仅当前用户可读写（POSIX 系统）。

推荐先用 A100 80G 对四个 demo 试跑 Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B。它返回的强制对齐时间戳会被合并为适合人工校对的文本片段；分段的说话人仍置为 `unknown`，必须人工标注。ForcedAligner 官方说明支持最长 5 分钟语音；超过此长度的录音需先切分后分别转写。安装 Qwen ASR 时使用独立 Python 3.12 环境，避免与项目现有应用及 vLLM 依赖冲突。模型仓库及安装方式见[上游 README](https://github.com/QwenLM/Qwen3-ASR/blob/main/README.md)。

```bash
# 在项目服务器上获取部署分支；模型权重不提交到 Git。
cd ~/code/WoundCareAI
git fetch origin
git status --short
git switch codex/offline-sop-workflow || git switch --track origin/codex/offline-sop-workflow
git pull --ff-only origin codex/offline-sop-workflow

# 固定环境路径；显式使用 conda-forge，避免读取默认 Anaconda channels / ToS。
# 同时创建 Python 和 pip，避免新环境出现 "No module named pip"。
ASR_ENV=/data/conda_envs/envs/wound-asr
if [ ! -x "$ASR_ENV/bin/python" ]; then
  conda create -p "$ASR_ENV" --override-channels -c conda-forge python=3.12 pip -y
fi
ASR_PY="$ASR_ENV/bin/python"
if ! "$ASR_PY" -m pip --version >/dev/null 2>&1; then
  conda install -p "$ASR_ENV" --override-channels -c conda-forge pip -y
fi
"$ASR_PY" -m pip --version
"$ASR_PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version; print(sys.version); print(sys.executable)'

# 后台安装；使用绝对解释器路径，不依赖 shell 当前激活的是哪个环境。
mkdir -p /data/logs
nohup "$ASR_PY" -m pip install \
  -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple \
  -r requirements/interview_pipeline_qwen_asr.txt \
  > /data/logs/wound-asr-pip-install.log 2>&1 < /dev/null &
echo $! > /data/logs/wound-asr-pip-install.pid
# 查看日志：tail -f /data/logs/wound-asr-pip-install.log
# 核对进程：ps -p "$(cat /data/logs/wound-asr-pip-install.pid)" -o pid=,args=
```

等待后台安装结束后再继续。可以运行 `tail -f /data/logs/wound-asr-pip-install.log` 查看日志；出现 `Successfully installed` 后按 `Ctrl+C` 退出日志查看，并核对安装进程的 Python 路径指向 `/data/conda_envs/envs/wound-asr/bin/python`。这里按 `Ctrl+C` 只会退出 `tail`，不会中断安装。

```bash
# 如果是重新连接服务器后的新 shell，重新设置这两个变量。
ASR_ENV=/data/conda_envs/envs/wound-asr
ASR_PY="$ASR_ENV/bin/python"
"$ASR_PY" -m pip check

# 模型放在现有 /data/models_home 布局下。ModelScope 下载只发生在准备阶段。
mkdir -p /data/models_home/asr
"$ASR_ENV/bin/modelscope" download --model Qwen/Qwen3-ASR-1.7B \
  --local_dir /data/models_home/asr/Qwen3-ASR-1.7B
"$ASR_ENV/bin/modelscope" download --model Qwen/Qwen3-ForcedAligner-0.6B \
  --local_dir /data/models_home/asr/Qwen3-ForcedAligner-0.6B

# 确认本地快照完整：两目录均应含 config.json 与权重文件。
ls -lah /data/models_home/asr/Qwen3-ASR-1.7B
ls -lah /data/models_home/asr/Qwen3-ForcedAligner-0.6B

# 如果现有 LLM 已占用大部分 GPU，先用原有服务管理方式暂停 LLM。
# ASR 专用预检不调用 LLM，只加载本地 ASR 与 ForcedAligner；不读取患者音频。
"$ASR_PY" scripts/interviews/offline_sop_pipeline.py preflight \
  --asr-backend qwen3-asr \
  --model-dir /data/models_home/asr/Qwen3-ASR-1.7B \
  --aligner-dir /data/models_home/asr/Qwen3-ForcedAligner-0.6B \
  --device cuda --gpu-memory-utilization 0.7 --skip-llm-check

# input 目录中只放本批四段音频；支持 wav/mp3/m4a/flac/aac/ogg/opus
"$ASR_PY" scripts/interviews/offline_sop_pipeline.py init \
  --input-dir /srv/secure/incoming/demo_audio \
  --batch-id demo_2026_01

# 每个样本需要有授权/使用依据登记。未 approved 的样本不能进入转写。
for id in demo_001 demo_002 demo_003 demo_004; do
  "$ASR_PY" scripts/interviews/offline_sop_pipeline.py authorize \
    --batch-id demo_2026_01 --demo-id "$id" --status approved \
    --reviewer "数据负责人" --note "按机构批准的语料用途登记"
done

# 转写需要授权已批准的录音。Qwen ASR 使用 vLLM + ForcedAligner；启动后仅从本地模型目录读取权重。
"$ASR_PY" scripts/interviews/offline_sop_pipeline.py transcribe \
  --batch-id demo_2026_01 \
  --asr-backend qwen3-asr \
  --model-dir /data/models_home/asr/Qwen3-ASR-1.7B \
  --aligner-dir /data/models_home/asr/Qwen3-ForcedAligner-0.6B \
  --device cuda --gpu-memory-utilization 0.7 --language zh

# ASR 预检和转写结束后，若前面暂停了现有 LLM 服务，现在重新启动它，再运行后续 LLM 处理。

# 准备可校对 JSONL；逐段核对 raw_text、否定词/药名/数量/时间，并填写 speaker_role。
"$ASR_PY" scripts/interviews/offline_sop_pipeline.py prepare-review --batch-id demo_2026_01
# 编辑 data/processed/interviews/demo_2026_01/transcripts/*.jsonl 后，对每条样本显式确认：
for id in demo_001 demo_002 demo_003 demo_004; do
  "$ASR_PY" scripts/interviews/offline_sop_pipeline.py approve-transcript \
    --batch-id demo_2026_01 --demo-id "$id" --reviewer "转写校对人"
done

# 示例使用项目 Qwen 服务默认端口/served name；服务必须只监听本机回环地址。
LLM=http://127.0.0.1:8001/v1
MODEL=qwen-vl-wound
"$ASR_PY" scripts/interviews/offline_sop_pipeline.py redact \
  --batch-id demo_2026_01 --llm-base-url "$LLM" --model "$MODEL"
# 在受控服务器检查 *_restricted_review.jsonl 的原文/脱敏结果；通过后登记：
for id in demo_001 demo_002 demo_003 demo_004; do
  "$ASR_PY" scripts/interviews/offline_sop_pipeline.py approve-redaction \
    --batch-id demo_2026_01 --demo-id "$id" --reviewer "隐私复核人"
done

"$ASR_PY" scripts/interviews/offline_sop_pipeline.py extract \
  --batch-id demo_2026_01 --llm-base-url "$LLM" --model "$MODEL"
"$ASR_PY" scripts/interviews/offline_sop_pipeline.py build-sop \
  --batch-id demo_2026_01 --llm-base-url "$LLM" --model "$MODEL"
"$ASR_PY" scripts/interviews/offline_sop_pipeline.py review-pack --batch-id demo_2026_01
```

若需保留 faster-whisper 作为对照，使用现有独立环境并在 `preflight` / `transcribe` 上指定 `--asr-backend faster-whisper`，`--model-dir` 指向 CTranslate2 模型（包含 `model.bin`）。不要把 HF 格式的 Qwen 模型目录传给 faster-whisper。

如果后台安装期间断开 SSH，重新连接后需重新定义 `ASR_ENV=/data/conda_envs/envs/wound-asr` 和 `ASR_PY="$ASR_ENV/bin/python"` 再运行后续示例。`tail -f` 中按 `Ctrl+C` 只会退出日志查看，不会停止安装；需要停止安装时运行 `kill -INT "$(cat /data/logs/wound-asr-pip-install.pid)"`。

命令每阶段写回清单，可在检查 `corpus_manifest.csv` 后按阶段续跑。`redact` 会先做电话/证件号/邮箱规则替换，再让本地 LLM 找剩余直接标识符；每条改写只接受原文中精确匹配的片段。脱敏输出带一份受控的原文对照复核稿，必须由授权人员在服务器核验后执行 `approve-redaction`。LLM 响应和报错不会把原始对话打印到终端。网络层只接受 `localhost`、`127.0.0.1`、`::1` 的 HTTP 地址，避免把原文或病患文本发给远端 API。

证据抽取只保留能匹配到脱敏转写片段的逐字引文。候选 SOP 节点也要有有效引文，否则会被丢弃；输出固定为 `draft` 且 `automation_enabled=false`。这只能过滤无出处内容，不能证明模型解释正确，因此需要资深医护核对。`review-pack` 导出的 CSV 是评审记录模板，临床审核完成前不得把候选接入患者端。

如需核对状态或修复流程，应先备份并检查批次目录；不要把 `data/` 下文件放入 Git、工单或普通共享盘。当前脚本不自动判断语音授权是否合法，也不提供 ASR speaker diarization、端到端临床安全判断或数据销毁/保留策略。

## 7. 四段 demo 完成 A 阶段后的评审包

- 四份经校对和脱敏的逐轮转写，以及低置信/修订点清单。
- 问诊概念表：字段、定义、数据类型、来源、否定/缺失状态和原句证据。
- 话题与问句归并表：同义问法、重复问题、缺失信息、追问原因和后续记录动作。
- SOP 候选 v0.x：核心路径、分支条件、未知/矛盾处理、停止和转交节点；每条都标出来源 demo 与原句片段 ID。
- 临床审核表：同意/修改/删除、理由、审核人、日期、是否批准投入试点。

四段 demo 足以形成**初始候选流程**，不适合单独证明流程覆盖所有患者、伤口类型或安全场景。第一版 SOP 通过资深医护审核后，应使用后续病例回放和静默运行继续找漏项与重复项。
