# SOP 问诊模拟沙盒

## 用途与边界

问诊语料工作台新增“问诊模拟”步骤，供管理员用虚构回答回放当前 SOP 候选，查看逐题推进、澄清和结构化事实候选。它是流程开发和培训验证工具，不是患者端功能：不关联患者/伤口记录，不写入现有病历，不用于诊断、分诊或护理决策。页面会提醒不要输入真实患者身份信息。

目前生成的 SOP 仍为 draft。模拟时按节点顺序推进；`trigger_hypothesis` 和 `next_step_hypothesis` 仅供流程评审，不作为可执行分支。最多澄清两轮，仍无法理解的回答会留下不确定候选并继续。任何 SOP 评审为 `reject` 的节点不会进入新会话。

## 对话与抽取

1. 管理员选择已有语料批次，进入“问诊模拟”，点击“开始新模拟”。
2. 服务端读取当时有效的 SOP 候选及 `clinician_edit`，生成不可变的问题快照和修订哈希；每个问题只采用当时的候选问法与稳定 `concept_id`。
3. 页面逐题呈现 SOP 问题，管理员只需在“模拟患者回答”框输入虚构的自然语言回答。
4. 普通回答发送到配置的本机 OpenAI-compatible LLM。LLM 只解析当前问题的回答，不能选下一个节点、修改流程或给临床建议。澄清问法由模型生成；节点推进由服务端按快照顺序控制。
5. 本机 LLM 从回答文本自动分类为正常回答、不确定/估计、不知道/无法回忆、暂不回答或不适用。用户不手动选择回答状态。若回答答非所问或意思不清，模型可以澄清，最多两轮。
6. 服务端只接受当前问题允许的 `concept_id`，并要求证据引文是该轮回答中的逐字子串。事实以“模拟患者输入 / 待医护复核”写入候选区；界面显示值、原话、来源轮次和模型分类。
7. 完成后保留会话和事实候选，供管理员检查问题顺序、澄清质量和字段映射。

## SOP 与事实结构兼容

会话记录 `protocol_id`、`protocol_version`、`protocol_revision`（本次有效问题快照的 SHA-256）、`fact_schema_id`、`fact_schema_version` 和抽取器/模型标识。新会话使用 `woundcare.interview_fact` `1.1.0`，新增 `assertion_status=unknown`，用于区分明确不知道与有部分信息但不确定。

事实记录采用统一信封，不按问题或 SOP 节点动态建表/建列：

```json
{
  "fact_id": "随机标识",
  "fact_schema_id": "woundcare.interview_fact",
  "fact_schema_version": "1.1.0",
  "concept_id": "wound.onset",
  "value": "约两周",
  "assertion_status": "present",
  "source_type": "simulation_patient_input",
  "simulation_mode": "admin_sandbox",
  "source_turn_id": "对应回答轮次",
  "original_quote": "大概两周前发现的",
  "review_status": "pending_clinician_review"
}
```

调整措辞、顺序或 SOP 草案不会改变事实信封，也不会影响已经创建的会话。新会话读取当时最新的 SOP 评审内容；旧会话始终使用自己的节点快照。未来若改变概念含义、值类型或单位，应升级事实 schema 并制定显式映射；模拟候选不得静默迁移成新语义。

已有 `1.0.0` 会话继续时仍按其原 schema 写入；若模型把回答判定为“不知道”，旧 schema 中以 `assertion_status=uncertain` 兼容保存，新建的 `1.1.0` 会话则记录 `unknown`。回答轮次另外保留 `response_class`、分类标签和当轮抽取器版本，因此可以查看模型当时如何分类，而不把 SOP 的 `question_id` 变成数据字段。

## 存储与接口

每批数据保存在项目忽略的本地目录：

```text
data/processed/interviews/<batch_id>/review/simulations/<session_id>.json
```

目录权限为 `0700`，会话文件权限为 `0600`。API 受现有单管理员登录保护，并返回 `Cache-Control: no-store`：

- `GET /api/interviews/batches/{batch_id}/simulations`：列出会话概要。
- `POST /api/interviews/batches/{batch_id}/simulations`：按当前 SOP 建立新会话。
- `GET /api/interviews/batches/{batch_id}/simulations/{session_id}`：读取会话。
- `POST /api/interviews/batches/{batch_id}/simulations/{session_id}/turn`：提交模拟回答。

每次创建/提交都会在批次 `review/web_workflow_audit.jsonl` 记录会话 ID、SOP 修订、schema 版本和计数；不把对话原文写入审计日志。

## 运行要求

Web 服务必须能访问本机 LLM。默认读取 `WOUNDCARE_LLM_BASE_URL` 与 `WOUNDCARE_LLM_MODEL`（可由 `configs/model.yaml` 的环境变量配置项覆盖）。地址复用语料脱敏环节的本机 OpenAI-compatible 服务，且客户端强制只接受 loopback HTTP。每次普通回答触发一次 JSON 结构化请求；“不知道 / 暂不回答 / 不适用”由服务端直接登记并跳到下一题，不调用模型。

运行时需要评估模型服务与 ASR 的 GPU 显存竞争。若同一张 A100 不能同时驻留 vLLM 与 ASR，应安排串行使用：启动模拟期间保证问诊 LLM 在线，运行 ASR 前按服务器既定流程释放 GPU。

## 仍需临床验证的部分

- 当前 SOP 候选不具备已审核的机器可执行分支，模拟器按顺序回放，不验证分支准确性。
- 模型抽取结果是候选，不是经校准的置信结论；精确引文校验只能确认出处，不能证明医学解释正确。
- 这一版本支持模拟输入与逐轮抽取；未接入真实患者身份、患者确认、医生签署、数据库病历或量化分析。
- 模拟器只应使用虚构/合成回答。临床人员仍需检查事实、否定、时间范围、来源和概念映射。
