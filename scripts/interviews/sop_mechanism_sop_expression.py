"""Versioned doctor-facing renderings of the same frozen Qwen SOP."""

from __future__ import annotations

from copy import deepcopy

from scripts.interviews.sop_core_executable import FROZEN_QWEN_SHA256
from scripts.interviews.sop_core_study import _digest


SCHEMA = "qwen-sop-doctor-expression/v1"
EXPRESSIONS = ("S1", "S2", "S3")

# Source-derived intent labels for the frozen source version. Preserve the
# capture text separately. These retain details that occur only in templates.
COLLECT_INTENTS = {
    "visit.purpose": "本次就诊最想解决的问题",
    "wound.location": "伤口的具体部位及侧别",
    "wound.onset": "首次出现或发现伤口的大致时间",
    "wound.cause": "患者或照护者认为的伤口成因",
    "wound.change": "近期伤口变化",
    "wound.pain": "当前伤口疼痛或不适",
    "wound.exudate": "伤口表面有无渗液及其表现",
    "wound.odor": "伤口周围有无特殊气味",
    "history.diabetes": "过去是否经医生诊断糖尿病",
    "history.hypertension": "过去是否经医生诊断高血压",
    "history.allergies": "有无药物、食物或其他过敏及具体对象",
    "medication.current": "目前使用的药物",
    "care.current_treatment": "伤口目前接受的处理",
    "care.dressing_change": "近期有无换药、频率和时间",
    "care.support": "居家照护人员、资源及困难",
    "patient.goal": "希望改善的情况或本次最关心的问题",
}


def render_expression(knowledge: dict, sop_sha256: str, expression: str):
    if expression not in EXPRESSIONS:
        raise ValueError("未知的 SOP 呈现方式。")
    if sop_sha256 != FROZEN_QWEN_SHA256:
        raise ValueError("此呈现协议仅对应已冻结的 Qwen SOP。")
    rendered = deepcopy(knowledge)
    lines = ["按下列原有顺序与条件使用 SOP。", "",
             f"必填字段为 {'、'.join(knowledge['required_fields'])}。",
             f"可选字段为 {'、'.join(knowledge['optional_fields'])}。", ""]
    trace = []
    for index, (step, display) in enumerate(zip(knowledge["steps"], rendered["steps"], strict=True), 1):
        lines.append(f"第 {index} 步 {step['id']}，模块 {step['module']}，类型 {step['kind']}。"
                     f"已确认信息{'允许复用' if step['reuse_confirmed'] else '不启用复用'}。")
        conditions = " 且 ".join(f"{rule['field']} 需要澄清（{rule['test']}）" for rule in step["when"])
        lines.append(f"适用条件为 {conditions}。" if conditions else "此步无额外触发条件。")
        lines.append(step["captures"])
        changes = {}
        for field, question in step["prompts"].items():
            lines.append(f"字段 {field} 的原始问法为「{question}」。")
            if expression == "S3":
                concise = (COLLECT_INTENTS[field] if step["kind"] == "collect" else
                           f"核对 {COLLECT_INTENTS[field]} 中仍有不确定或冲突的信息")
                display["prompts"][field] = concise
                changes[field] = {"source_wording": question, "displayed_intent": concise}
        lines.append("")
        trace.append({"step_id": step["id"], "position": index, "fields": list(step["prompts"]),
                      "changes": changes, "representation": "prose" if expression == "S2" else "structured"})
    closing = knowledge["closing"]
    lines.extend(["收尾。", f"确认问法为「{closing['summary_prompt']}」。",
                  f"完成条件为「{closing['complete']}」。", f"待复核时为「{closing['unresolved']}」。"])
    representation = "\n".join(lines) if expression == "S2" else rendered
    return representation, {"schema": SCHEMA, "expression": expression, "source_sop_sha256": sop_sha256,
                             "knowledge_sha256": _digest(knowledge), "representation_sha256": _digest(representation),
                             "steps": trace, "closing_preserved": True,
                             "omissions": (["固定逐字问法已改为来源意图短语"] if expression == "S3" else [])}
