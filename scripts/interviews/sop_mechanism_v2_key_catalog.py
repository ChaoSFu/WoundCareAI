"""Freeze a source-grounded candidate subset using only existing case targets."""

from __future__ import annotations

from pathlib import Path

from scripts.interviews.offline_sop_pipeline import digest_file, write_json
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_mechanism_v2_coverage import KEY_QUESTION_SCHEMA, validate_key_questions
from scripts.interviews.sop_mechanism_v2_report import _csv

STATUS = "pending_clinical_review"
QLD = "https://www.health.qld.gov.au/clinical-practice/guidelines-procedures/clinical-pathways/residential-aged-care-clinical-pathways/all-pathways/chronic-wound-assessment-and-management"
WBP = "https://pmc.ncbi.nlm.nih.gov/articles/PMC7982138/"
OPENRN = "https://www.ncbi.nlm.nih.gov/sites/books/NBK596725/"
# Ordered before inspecting any arm outputs. Context is limited to frozen applicability.
RULES = (
    ("wound.location", "明确本次所指的伤口，避免将信息归到其他伤口", WBP, "Wound history and clinical examination"),
    ("wound.change", "采集可提示病程变化的病史", QLD, "Assessment"),
    ("wound.pain", "采集患者感知的症状和变化", QLD, "Assessment"),
    ("wound.exudate", "采集与伤口变化有关的渗液描述", WBP, "Wound history and clinical examination"),
    ("wound.onset", "明确伤口病程和发展时间", WBP, "Wound history and clinical examination"),
    ("wound.cause", "核对伤口形成机制与讨论背景", OPENRN, "Wound assessment"),
    ("history.diabetes", "核对可能影响伤口愈合的已知合并病史", QLD, "Assessment"),
    ("care.current_treatment", "核对既往或当前伤口管理及病程背景", WBP, "Wound history and clinical examination"),
    ("care.dressing_change", "核对伤口管理的状态和时间", WBP, "Wound history and clinical examination"),
    ("visit.purpose", "核对患者本次最主要的就诊需求", WBP, "Patient concerns"),
    ("patient.goal", "采集患者的需求与照护目标", WBP, "Patient concerns"),
    ("wound.odor", "了解可能伴随伤口变化的气味", OPENRN, "Wound assessment"),
    ("care.support", "核对影响照护可行性的支持资源", WBP, "Patient concerns"),
    ("medication.current", "核对与本次伤口病史相关的现有用药", QLD, "Assessment"),
    ("history.allergies", "核对既往过敏对记录和用药背景的影响", OPENRN, "Wound assessment"),
    ("history.hypertension", "核对冻结病例已明确适用的合并病史", QLD, "Assessment"),
)
PARTIAL = "所选目标内按冻结属性权重计算已覆盖比例。不同对象或时段不给覆盖分。未决属性保留区间。"


def candidate(frozen: dict, targets_sha: str, case_ids: set[str]) -> dict:
    ranking = {rule[0]: (position, *rule[1:]) for position, rule in enumerate(RULES)}
    groups, details = {}, []
    for case_id in sorted(case_ids):
        options = [target for target in frozen["cases"][case_id]["targets"] if target["concept_id"] in ranking]
        options.sort(key=lambda item: (ranking[item["concept_id"]][0], item["target_id"]))
        selected = {}
        used = set()
        for target in options:
            concept = target["concept_id"]
            if concept in used:
                continue
            if len(used) == 2:
                break
            used.add(concept)
            _, rationale, url, section = ranking[concept]
            dims = [item["id"] for item in target["components"]]
            selected[target["target_id"]] = dims
            details.append({"case_id": case_id, "target_id": target["target_id"], "component_ids": dims,
                            "clinical_importance": rationale, "applicability": f"{target['subject_label']} / {target['scope']} / {target['period']}",
                            "sufficiency": "；".join(item["definition"] for item in target["components"]),
                            "partial_rule": PARTIAL, "reference_url": url, "reference_section": section, "review_status": STATUS})
        groups[case_id] = selected
    data = {"schema": KEY_QUESTION_SCHEMA, "version": "case-key-candidates-v1", "targets_sha256": targets_sha,
            "review_status": STATUS, "selection_basis": "frozen_case_applicability_and_source_ranking_without_arm_outputs",
            "cases": groups, "entries": details}
    validate_key_questions(data, frozen, targets_sha)
    validate_frozen_catalog(data, case_ids)
    return data


def validate_frozen_catalog(spec: dict, case_ids: set[str]) -> None:
    if set(spec["cases"]) != case_ids or spec.get("review_status") != STATUS or not spec.get("version"):
        raise ValueError("须为全部计划病例冻结待医护审核的关键问题候选。")
    actual = {}
    metadata = ("clinical_importance", "applicability", "sufficiency", "partial_rule", "reference_url", "reference_section")
    for row in spec["entries"]:
        identity = row["case_id"], row["target_id"]
        if (identity in actual or row["review_status"] != STATUS
                or any(not isinstance(row.get(key), str) or not row[key].strip() for key in metadata)):
            raise ValueError("关键问题须有唯一引用、临床依据和审核状态。")
        actual[identity] = row["component_ids"]
    if actual != {(case, target): dims for case, group in spec["cases"].items() for target, dims in group.items()}:
        raise ValueError("关键问题评分引用与医护审核表不一致。")


def freeze_catalog(targets_file: Path, output: Path, case_ids: set[str]) -> str:
    targets, sha = read_frozen(targets_file)
    data = candidate(targets, sha, case_ids)
    if output.is_file():
        if read_frozen(output)[0] != data:
            raise ValueError("关键问题目录已冻结。请保留原文件并使用新路径。")
    else:
        write_json(output, data)
    _csv(output.with_name("key_question_clinical_review.csv"), [
        {**row, "component_ids": "|".join(row["component_ids"]), "reviewer": "", "decision": "", "notes": ""}
        for row in data["entries"]
    ], (*data["entries"][0], "reviewer", "decision", "notes"))
    return digest_file(output)
