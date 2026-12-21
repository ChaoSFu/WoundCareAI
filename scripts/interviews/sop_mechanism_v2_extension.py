"""Read-only admission and provenance for expanding the accepted integrated pilot."""

from __future__ import annotations

import ast
import hashlib
import subprocess
from math import isclose
from pathlib import Path

from scripts.interviews.offline_sop_pipeline import digest_file
from scripts.interviews.sop_core_study import _digest
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_mechanism_expression_study import verified_checkpoint
from scripts.interviews.sop_mechanism_v2 import PILOT, ROOT, _reuse_openings
from scripts.interviews.sop_mechanism_v2_coverage import ATTRIBUTE_UNION_PROTOCOL
from scripts.interviews.sop_mechanism_v2_policy import ARMS, INTEGRATED_REVISION
from scripts.interviews.sop_mechanism_v2_repeat_probe import load_pilot

PILOT_COMMIT = "3c898de6e7faf70790c59897936f0a3dd0af7749"
CORE_FILES = (
    "sop_core_dialogue.py", "sop_core_executable.py", "sop_core_study.py",
    "sop_dialogue_runtime.py", "sop_mechanism_v2_policy.py", "sop_mechanism_v2_progress.py",
    "sop_mechanism_v2_coverage.py", "sop_mechanism_v2_wire.py", "offline_sop_pipeline.py",
    "sop_independent_scoring.py", "sop_mechanism_v2_ledger.py",
    "sop_executable_interview.py", "sop_state_tracker.py", "sop_clinical_fact_ledger.py",
    "sop_clinical_field_catalog.py", "sop_clinical_record_methods.py",
)
CORE_NODES = {
    "sop_mechanism_v2.py": {"Calls", "_setup", "_build_scene", "finish_interview_scene", "_evaluate_scene",
                            "ROLES", "ATTRIBUTE_RECOVERY_LIMIT", "RECOVERABLE_COVERAGE_REFERENCES"},
    "sop_mechanism_v2_review.py": {"review_question_behavior"},
}


def _selected_ast(data: bytes, names: set[str]) -> str:
    selected = {}
    for node in ast.parse(data).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names:
            selected[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    selected[target.id] = ast.dump(node)
    if set(selected) != names:
        raise ValueError("核心代码指纹定义不完整。")
    return _digest(selected)


def verify_core(provenance: dict) -> dict:
    if provenance["git_commit"] != PILOT_COMMIT or provenance["working_tree_dirty"] is not False:
        raise ValueError("原试跑须来自已验收的干净集成版提交。")
    result = {}
    for name in (*CORE_FILES, *CORE_NODES):
        path = f"scripts/interviews/{name}"
        try:
            archived = subprocess.check_output(["git", "show", f"{PILOT_COMMIT}:{path}"], cwd=ROOT, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("无法读取已验收的核心代码提交。请保留 Git 历史。") from exc
        sha = hashlib.sha256(archived).hexdigest()
        if provenance["code_sha256"].get(name) != sha:
            raise ValueError(f"原试跑代码校验不符 · {name}")
        current = (ROOT / path).read_bytes()
        if name in CORE_NODES:
            expected, actual = (_selected_ast(data, CORE_NODES[name]) for data in (archived, current))
        else:
            expected, actual = sha, hashlib.sha256(current).hexdigest()
        if expected != actual:
            raise ValueError(f"核心机制不同 · {name}。不得混合试跑和新病例。")
        result[name] = actual
    return result


def pilot_bundle(directory: Path, targets: dict, targets_sha: str, setup: dict | None = None) -> dict:
    plan, report_sha, rows = load_pilot(directory)
    plan_sha = digest_file(directory / "experiment_plan.json")
    if (plan["setup"]["mechanism_revision"] != INTEGRATED_REVISION or plan["targets_sha256"] != targets_sha
            or plan["coverage_protocol"] != ATTRIBUTE_UNION_PROTOCOL or not plan.get("validated_integrated_repairs")
            or setup is not None and plan["setup"] != setup
            or {scene["case_id"] for scene in plan["scenes"]} != set(PILOT) or len(plan["scenes"]) != len(PILOT)
            or plan["arms"] != list(ARMS) or len(rows) != len(PILOT) * len(ARMS)):
        raise ValueError("原四病例试跑的方案、定点验收来源或病例组别不一致。")
    expected = {(case, arm, 1) for case in PILOT for arm in ARMS}
    if {(row["case_id"], row["arm"], row["repeat"]) for row, _, _ in rows} != expected:
        raise ValueError("原试跑场次重复、错配或缺失。")
    ledger_stamp, ledger, ledger_sha = verified_checkpoint(directory / "reference_fact_ledger.json")
    if (ledger_stamp != {"plan_sha256": plan_sha, "targets_sha256": targets_sha} or set(ledger) != set(PILOT)):
        raise ValueError("原试跑参照事实账本来源不一致。")
    frozen_openings = _reuse_openings(directory, plan["setup"], targets_sha, plan["scenes"])
    scenes = {}
    for row, record, source_sha in rows:
        case, arm, repeat = (row[key] for key in ("case_id", "arm", "repeat"))
        target = targets["cases"][case]
        stamp, evaluation, eval_sha = verified_checkpoint(directory / "evaluation" / f"{row['scene_key']}.json")
        coverage = evaluation["coverage"]
        first = record["dialogue"]["turns"][0] if record["dialogue"]["turns"] else {}
        opening = frozen_openings[(case, repeat)]["opening"]
        if (stamp != {"source_sha256": source_sha, "plan_sha256": plan_sha, "target_sha256": target["target_sha256"]}
                or _digest(record["reference_facts"]) != target["reference_sha256"]
                or ledger[case] != {"facts": record["reference_facts"], **target}
                or row["status"] != "completed" or coverage["protocol"] != ATTRIBUTE_UNION_PROTOCOL
                or row["cqcr"] is None or not 0 <= row["cqcr"] <= 1 or coverage["cqcr"] != row["cqcr"]
                or coverage["unknown_components"] or coverage["target_count"] != len(target["targets"])
                or not isclose(coverage["coverage_points"] / coverage["target_count"], coverage["cqcr"], rel_tol=0, abs_tol=1e-12)
                or first.get("turn_id") != "T001" or first.get("action") != "opening"
                or any(first.get(key) != value for key, value in opening.items())):
            raise ValueError(f"核心场次或 CQCR 不可复用 · {case} / {arm}")
        scenes[(case, arm, repeat)] = {"row": row, "record": record, "evaluation": evaluation,
                                      "review_sha256": source_sha, "evaluation_sha256": eval_sha}
    return {"plan": plan, "report_sha256": report_sha, "ledger_sha256": ledger_sha, "core_sha256": verify_core(plan["provenance"]),
            "scenes": scenes, "openings": frozen_openings}


def reviewed_overlay(directory: Path, bundle: dict, key_questions_sha: str) -> dict:
    plan, plan_sha = read_frozen(directory / "review_plan.json")
    if (plan["pilot_report_sha256"] != bundle["report_sha256"] or plan["core_sha256"] != bundle["core_sha256"]
            or plan["key_questions_sha256"] != key_questions_sha):
        raise ValueError("辅助复评产物与核心试跑不一致。")
    result = {}
    for key, source in bundle["scenes"].items():
        scene = source["row"]["scene_key"]
        stamp, values, sha = verified_checkpoint(directory / "scenes" / f"{scene}.json")
        if (stamp != {"plan_sha256": plan_sha, "review_sha256": source["review_sha256"],
                     "evaluation_sha256": source["evaluation_sha256"]}
                or values["record"]["dialogue"] != source["record"]["dialogue"]
                or values["record"]["reference_facts"] != source["record"]["reference_facts"]
                or values["evaluation"]["coverage"] != source["evaluation"]["coverage"]):
            raise ValueError(f"辅助复评改动了核心结果 · {scene}")
        result[key] = {**source, **values, "auxiliary_sha256": sha}
    return result
