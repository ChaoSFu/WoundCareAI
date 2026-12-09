# SOP 问诊模拟沙盒

## 用途与边界

问诊语料工作台新增“问诊模拟”步骤，供管理员用虚构回答回放当前 SOP 候选，查看逐题推进、澄清和结构化事实候选。它是流程开发和培训验证工具，不是患者端功能：不关联患者/伤口记录，不写入现有病历，不用于诊断、分诊或护理决策。页面会提醒不要输入真实患者身份信息。

目前生成的 SOP 仍为 draft。模拟支持按草案顺序、按已审核拓扑和伤口现状试跑。每题最多澄清两轮，仍缺失或冲突的字段保留原状态，随后按所选方式推进。新会话排除评审为 `reject` 的节点。

拓扑模式由服务端根据字段状态或明确值执行审核后的分支，记录命中的规则和去向。`trigger_hypothesis` 和 `next_step_hypothesis` 仍供评审参考。验证时应覆盖肯定、否定、未知及兜底的去向。各路径只对已到达问题统计字段缺项。

「伤口现状试跑」适用于近期变化之后紧接疼痛或渗液问题的草案。近期变化的回答若直接说明了本处伤口的当前症状，会保留相应字段和逐字引文。明确否认时复用回答，明确肯定时补问程度或渗液细节。只描述近期变化、时间不明确或指向另一处伤口时，继续采集对应字段。「查看协议版本与问诊去向」显示复用的节点、来源问题及引文。

## 对话与抽取

1. 管理员选择已有语料批次，进入“问诊模拟”，点击“开始新模拟”。
2. 选择问诊方式。服务端读取有效 SOP 及评审修改，保存问题快照和修订哈希。拓扑模式保存本次执行的拓扑规则与版本，试跑模式保存可复用的伤口现状字段及对应节点。
3. 页面逐题呈现 SOP 问题，在“模拟患者回答”框输入虚构的自然语言回答。
4. 本机 LLM 获得当前主题的相关问答、实际澄清句、已有候选事实和待补字段。服务端保存已抽出的事实，按字段状态决定是否需要追问。
5. 模型自动判断整轮回答类别，并为每个字段单独给出断言状态。界面分别展示问题处理进度、字段处理进度、已有明确结果与缺项或冲突。
6. 服务端只接受当前节点允许的概念与逐字证据。跨轮结论可以同时引用多条患者原话。已登记概念按会话创建时固定的目录校验类型和状态。
7. 管理员可接受、修订或驳回事实。修订另存一条事实并关联旧记录，驳回保留原候选。界面可按复核状态筛选事实，定位原话并查看复核历史。
8. 回答在调用模型前保存。模型失败或服务中断后，打开同一会话可重试原回答。请求编号用于去重，会话修订号用于拦截旧页面的并发操作。

## SOP 与事实结构兼容

会话记录协议快照和 SHA-256 修订、事实结构版本、概念目录快照和抽取器标识。新会话使用 `woundcare.interview_fact` `1.2.0`，支持字段状态、跨轮证据和复核修订。每轮记录使用的模型标识。

事实记录采用统一信封，不按问题或 SOP 节点动态建表/建列：

```json
{
  "fact_id": "随机标识",
  "fact_schema_id": "woundcare.interview_fact",
  "fact_schema_version": "1.2.0",
  "concept_id": "wound.onset",
  "value": "约两周",
  "assertion_status": "uncertain",
  "source_type": "simulation_patient_input",
  "simulation_mode": "admin_sandbox",
  "source_turn_id": "对应回答轮次",
  "original_quote": "大概两周前发现的",
  "evidence": [{"source_turn_id": "对应回答轮次", "quote": "大概两周前发现的"}],
  "review_status": "pending_clinician_review"
}
```

调整措辞、顺序或 SOP 草案不会改变事实信封，也不会影响已经创建的会话。新会话读取当时最新的 SOP 评审内容；旧会话始终使用自己的节点快照。未来若改变概念含义、值类型或单位，应升级事实 schema 并制定显式映射；模拟候选不得静默迁移成新语义。

已有 `1.0.0` 和 `1.1.0` 会话继续按原版本保存，保留原问句及概念编号。`1.0.0` 用 `assertion_status=uncertain` 兼容存储明确不知道，通过 `collection_status=unknown` 保留独立含义。旧记录的单轮证据仍可查看。旧 SOP 中尚未登记的概念保留现有编号，新生成的 SOP 使用已审核观察对应的标准概念。

## 存储与接口

每批数据保存在项目忽略的本地目录：

```text
data/processed/interviews/<batch_id>/review/simulations/<session_id>.json
```

目录权限为 `0700`，会话文件权限为 `0600`。API 受现有单管理员登录保护，并返回 `Cache-Control: no-store`：

- `GET /api/interviews/batches/{batch_id}/simulations`：列出会话概要。
- `POST /api/interviews/batches/{batch_id}/simulations`：按当前 SOP 建立新会话，传入 `routing_mode` 为 `sequential` 或 `topology`。省略时按草案顺序执行。
- `GET /api/interviews/batches/{batch_id}/simulations/{session_id}`：读取会话。
- `POST /api/interviews/batches/{batch_id}/simulations/{session_id}/turn`：提交 `message`、`request_id`、`expected_revision`。重试沿用该条回答的 `request_id`。
- `PUT /api/interviews/batches/{batch_id}/simulations/{session_id}/facts/{fact_id}/review`：提交 `approve`、`edit` 或 `reject`。修订时附值与状态，修订和驳回须填写理由。

每次创建/提交都会在批次 `review/web_workflow_audit.jsonl` 记录会话 ID、SOP 修订、schema 版本和计数；不把对话原文写入审计日志。

## 运行要求

Web 服务必须能访问本机 LLM。默认读取 `WOUNDCARE_LLM_BASE_URL` 与 `WOUNDCARE_LLM_MODEL`（可由 `configs/model.yaml` 的环境变量配置项覆盖）。地址复用语料脱敏环节的本机 OpenAI-compatible 服务，客户端只接受 loopback HTTP。每条自然语言回答均由模型分类和抽取。服务器在单个待补字段收到明确的“不知道”等字样时，可在模型未返回候选的情况下登记对应状态。

运行时需要评估模型服务与 ASR 的 GPU 显存竞争。若同一张 A100 不能同时驻留 vLLM 与 ASR，应安排串行使用：启动模拟期间保证问诊 LLM 在线，运行 ASR 前按服务器既定流程释放 GPU。

## 仍需临床验证的部分

- 已审核拓扑用于管理员沙盒回放。规则的场景适用性与分支质量仍需用独立测试案例验证。
- 模型抽取结果是候选，不是经校准的置信结论；精确引文校验只能确认出处，不能证明医学解释正确。
- 这一版本支持模拟输入与逐轮抽取；未接入真实患者身份、患者确认、医生签署、数据库病历或量化分析。
- 模拟器只应使用虚构/合成回答。临床人员仍需检查事实、否定、时间范围、来源和概念映射。
