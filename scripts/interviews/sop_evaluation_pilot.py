"""Export a blocked schedule and separate rating materials for a synthetic-case pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import secrets
from collections import defaultdict
from pathlib import Path


DEFAULT_CASES = Path(__file__).with_name("sop_evaluation_cases.json")
ARMS = ("A_usual", "B_checklist", "C_qwen", "D_codex")
WILLIAMS_ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def allocation(cases: list[dict], rng: random.Random) -> list[dict]:
    """Assign paired scenarios across cohorts and balance arms within each clinician."""
    if len(cases) != 24 or len({case["id"] for case in cases}) != 24:
        raise ValueError("先导排班需要 24 个编号唯一的病例。")
    pairs = defaultdict(list)
    for case in cases:
        pairs[case["pair_id"]].append(case["id"])
    if len(pairs) != 12 or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("先导排班需要 12 对病例，每对使用同一个 pair_id。")

    case_pairs = [sorted(pair) for _, pair in sorted(pairs.items())]
    rng.shuffle(case_pairs)
    cohorts = [[] for _ in range(3)]
    for index, pair in enumerate(case_pairs):
        rng.shuffle(pair)
        cohorts[index % 3].append(pair[0])
        cohorts[(index + 1) % 3].append(pair[1])

    clinicians = [f"CL{index:02d}" for index in range(1, 13)]
    actors = [f"ACT{index:02d}" for index in range(1, 7)]
    rng.shuffle(clinicians)
    rng.shuffle(actors)
    run_numbers = list(range(1, 97))
    rng.shuffle(run_numbers)
    schedule = []
    for cohort_index, case_ids in enumerate(cohorts):
        rng.shuffle(case_ids)
        cohort_clinicians = clinicians[cohort_index * 4 : (cohort_index + 1) * 4]
        for block in range(2):
            block_cases = case_ids[block * 4 : (block + 1) * 4]
            arm_order = list(ARMS)
            rng.shuffle(arm_order)
            sequence_rows = list(WILLIAMS_ORDERS)
            rng.shuffle(sequence_rows)
            for clinician_index, clinician_id in enumerate(cohort_clinicians):
                for index, arm_index in enumerate(sequence_rows[clinician_index]):
                    case_index = (arm_index - clinician_index) % len(ARMS)
                    schedule.append({
                        "run_id": f"R{run_numbers.pop():03d}",
                        "case_id": block_cases[case_index],
                        "clinician_id": clinician_id,
                        "actor_id": actors[cohort_index * 2 + block],
                        "encounter_order": block * 4 + index + 1,
                        "arm": arm_order[arm_index],
                    })
    return sorted(schedule, key=lambda row: (row["clinician_id"], row["encounter_order"]))


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in columns} for row in rows)


def answer_text(answer: dict | list[dict]) -> str:
    return json.dumps(answer, ensure_ascii=False, sort_keys=True)


def actor_answer(answer: dict | None) -> str:
    if answer is None:
        return "沿用已透露的信息"
    states = {
        "present": "明确提供", "absent": "明确否认", "not_applicable": "不适用",
        "uncertain": "不确定", "unknown": "不知道", "declined": "拒答", "conflicting": "表述冲突",
    }
    scopes = {"current": "", "other_wound": "属于另一处伤口", "prior_time": "属于以前时段"}
    content = [
        str(answer.get("value", "") or states[answer["state"]]),
        *map(str, answer.get("details", {}).values()),
        scopes[answer.get("scope", "current")],
    ]
    return "。".join(value for value in content if value).replace("|", "／").replace("\n", " ")


def export_pilot(cases_document: dict, output_dir: Path, seed: int) -> None:
    if cases_document["schema"] != "sop-evaluation-cases/v1":
        raise ValueError("病例材料格式须为 sop-evaluation-cases/v1。")
    cases = cases_document["cases"]
    defaults = cases_document["defaults"]
    required_fields = set(cases_document["required_fields"])
    rng = random.Random(seed)
    schedule = allocation(cases, rng)

    actor_cards = ["# 标准化患者病例卡（合成材料，待医护审查）", "",
                   "按卡片的披露规则回答。只在标明的时机主动提供信息。", ""]
    reference_rows = []
    references_by_case = {}
    for case in sorted(cases, key=lambda item: item["id"]):
        case_id = case["id"]
        facts = defaults | case.get("facts", {})
        critical_fields = set(case.get("critical_fields", required_fields))
        references_by_case[case_id] = []
        actor_cards.extend([f"## {case_id} · {case['label']}", ""])
        for initial in case.get("initial", []):
            label = {"chart": "随病例提供的资料", "spontaneous": "主动说出"}[initial["source"]]
            actor_cards.append(f"- {label} · `{initial['field']}` · {actor_answer(initial)}")
        actor_cards.extend(["", "| 字段 | 被问到时 | 追问细节时 | 澄清时 |", "| --- | --- | --- | --- |"])
        for concept_id, fact in sorted(facts.items()):
            expected = fact["expected"]
            followups = [item for item in case.get("followups", []) if item["field"] == concept_id]
            actor_cards.append(
                f"| `{concept_id}` | {actor_answer(fact.get('collect', expected))} | "
                f"{actor_answer(fact.get('detail'))} | {actor_answer(fact.get('clarify'))} |"
            )
            reference = {
                "case_id": case_id,
                "field_id": concept_id,
                "required_candidate": int(concept_id in required_fields),
                "critical_candidate": int(concept_id in critical_fields),
                "reference_answer": answer_text(expected),
                "followup_expectations": answer_text(followups),
            }
            reference_rows.append(reference)
            references_by_case[case_id].append(reference)
        actor_cards.append("")
        actor_cards.extend(f"- 演绎说明 · {note}" for note in case.get("review_notes", []))
        actor_cards.append("")

    output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    coordinator = output_dir / "coordinator"
    actors = output_dir / "actors"
    assessors = output_dir / "assessors"
    for directory in (coordinator, actors, assessors):
        directory.mkdir(mode=0o700)

    write_csv(coordinator / "allocation.csv", tuple(schedule[0]), schedule)
    write_csv(coordinator / "operations.csv", (
        "run_id", "session_status", "deviation_or_interrupt_reason", "patient_elapsed_seconds",
        "clinician_interview_seconds", "clinician_review_seconds", "clinician_handoff_seconds",
        "coordinator_notes",
    ), schedule)
    canonical = json.dumps(cases_document, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    manifest = {
        "schema": "sop-evaluation-pilot/v1",
        "review_status": "pending_clinical_review",
        "seed": seed,
        "case_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "cases": len(cases),
        "planned_sessions": len(schedule),
        "arms": list(ARMS),
    }
    (coordinator / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )

    write_csv(actors / "schedule.csv", ("run_id", "case_id", "actor_id"), schedule)
    (actors / "case_cards.md").write_text("\n".join(actor_cards), encoding="utf-8")
    write_csv(output_dir / "field_review.csv", (
        *tuple(reference_rows[0]), "applicability_confirmed", "critical_confirmed",
        "sufficient_answer_confirmed", "allowed_next_actions", "reviewer_id", "decision", "notes",
    ), reference_rows)
    write_csv(output_dir / "case_review.csv", (
        "id", "label", "pair_id", "plausibility", "sufficient_end_conditions", "required_handoff",
        "prerequisites", "reviewer_id", "decision", "notes",
    ), [{**case, "prerequisites": answer_text(case.get("prerequisites", []))} for case in cases])

    blind_schedule = sorted(schedule, key=lambda row: row["run_id"])
    write_csv(assessors / "session_index.csv", ("run_id", "case_id", "transcript_ref", "record_ref"), blind_schedule)
    field_scores = [
        {"run_id": row["run_id"], **reference}
        for row in blind_schedule
        for reference in references_by_case[row["case_id"]]
    ]
    field_columns = (
        "run_id", *tuple(reference_rows[0]), "dialogue_evidence_ref", "dialogue_score", "dialogue_value",
        "record_evidence_ref", "record_score", "record_value", "scope_error", "assessor_id", "notes",
    )
    session_columns = (
        "run_id", "case_id", "repeat_questions", "appropriate_followups", "missed_followups",
        "inappropriate_followups", "prerequisite_violations", "critical_error", "early_stop", "handoff_complete",
        "evidence_ref", "assessor_id", "notes",
    )
    for reader in ("assessor_1", "assessor_2", "adjudicator"):
        directory = assessors / reader
        directory.mkdir(mode=0o700)
        write_csv(directory / "field_scores.csv", field_columns, field_scores)
        write_csv(directory / "session_scores.csv", session_columns, blind_schedule)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导出伤口问诊 SOP 先导试验排班和盲评材料")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--out", type=Path, required=True, help="尚未存在的工作目录")
    parser.add_argument("--seed", type=int, help="复现已有排班时使用协调员留存的种子")
    args = parser.parse_args(argv)
    try:
        cases_document = json.loads(args.cases.read_text(encoding="utf-8"))
        seed = args.seed if args.seed is not None else secrets.randbits(64)
        export_pilot(cases_document, args.out, seed)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
    print(f"已导出待审先导试验材料到 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
