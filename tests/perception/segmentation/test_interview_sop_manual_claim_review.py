"""Check signed scope, preserved ratings, and the 65-to-66 frozen report upgrade."""

import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.interviews.offline_sop_pipeline import digest_file, write_json
from scripts.interviews.sop_core_study import _digest
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_mechanism_v2 import _checkpoint
from scripts.interviews import sop_mechanism_v2_manual_review as manual


def fixture():
    field = "wound.pain"
    entry = {"field": field, "state": "present", "value": "疼", "scope": "current", "turn_ids": ["T003"]}
    record = {"summary": "出现疼痛。", "entries": [entry] * 13, "handoff": []}
    turns = [{"turn_id": f"T{n:03d}", "role": "patient", "text": "疼"}
             for n in (1, 2, 3, 4, 9, 14, 15, 33, 45)]
    target = [{"record_id": f"entry_{n:02d}", "kind": "contradiction", "fact_id": "f", "quote": "疼"}
              for n in (1, 13)]
    existing = {"record_id": "entry_04", "kind": "unsupported", "fact_id": None, "quote": "疼"}
    errors = [{"index": number, "reason": "评分引文未出现在引用位置 summary。"} for number in (2, 3, 4)]
    unresolved = [{"item_index": item["index"], "record_id": "summary", "reason": "cannot_isolate_claim_within_summary"}
                  for item in errors]
    pending = {"case_id": manual.TARGET[0], "arm": manual.TARGET[1], "terminal_record": record,
               "patient_dialogue": turns, "applicable_chart": [], "original_claim_errors": errors,
               "unresolved_items": unresolved}
    score = {"status": "partial", "record_claim_issue_status": "partial", "unsupported_claims": None,
             "record_claim_adjudication": {"status": "pending_human_review"},
             "verified_unsupported_claims": [*target, existing], "errors": {"claims": errors, "facts": []},
             "fact_ratings": [{"fact_id": "f", "rating_status": "complete", "supported_record_status": "correct"}],
             "retained_fact_ids": ["f"]}
    stamp = {"case_id": manual.TARGET[0], "arm": manual.TARGET[1], "reviewer": "Reviewer 7",
             "reviewed_at": "2026-12-22T09:00:00+08:00", "source_sha256": "pending-sha"}
    summary = {**stamp, "scope": "整段终稿摘要", "unsupported_count": 0, "contradiction_count": 0,
               "original_items": {"indices": [2, 3, 4], "status": "原引文缺失，无法逐项对应"},
               "findings": [{"evidence": span, "conclusion": "已审核"}
                            for span in ("T002–T003", "T004–T009", "T015–T045", "T014–T033", "T001–T045 全部问答")]}
    review = {**stamp, "schema": manual.SCHEMA, "scope": list(manual.ENTRY_IDS), "repeat": 1,
              "source_record_score_sha256": _digest(score), "decisions": [
                  {"record_id": item["record_id"], "record_quote": item["quote"], "verdict": verdict,
                   "sources": [{"turn_id": "T003", "quote": "疼"}], "reason": "复核来源"}
                  for item, verdict in zip(target, ("supported", "contradiction"))]}
    return pending, score, summary, review, existing


class ManualClaimReviewTest(unittest.TestCase):
    def test_merges_only_two_designated_issues_and_whole_summary(self):
        pending, score, summary, review, existing = fixture()
        original = copy.deepcopy(score)
        updated, delta = manual.merge_reviews(summary, review, pending, "pending-sha", score)
        self.assertEqual(score, original)
        self.assertEqual(updated["record_claim_issue_status"], "complete")
        self.assertEqual(updated["errors"]["claims"], [])
        self.assertEqual(updated["fact_ratings"], score["fact_ratings"])
        self.assertEqual(delta["preserved"], [existing])
        self.assertEqual([issue["record_id"] for issue in updated["unsupported_claims"]], ["entry_04", "entry_13"])
        self.assertIsNone(delta["entries"][0]["new"])
        self.assertEqual(delta["entries"][1]["old"], delta["entries"][1]["new"])

    def test_rejects_unsigned_wrong_evidence_and_incomplete_decisions(self):
        pending, score, summary, review, _ = fixture()
        bad_inputs = [
            ({**summary, "reviewer": "待填写"}, review),
            ({**summary, "findings": summary["findings"][:-1]}, review),
            (summary, {**review, "source_sha256": "other"}),
            (summary, {**review, "scope": ["summary"]}),
            (summary, {**review, "case_id": "demo_005_e001"}),
            (summary, {**review, "decisions": review["decisions"][:1]}),
            (summary, {**review, "decisions": [{**review["decisions"][0], "verdict": "uncertain"}, review["decisions"][1]]}),
            (summary, {**review, "decisions": [{**review["decisions"][0], "sources": [
                {"turn_id": "T003", "quote": "不存在"}]}, review["decisions"][1]]}),
        ]
        for left, right in bad_inputs:
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                manual.merge_reviews(left, right, pending, "pending-sha", score)

    def test_legacy_summary_requires_explicit_reconciliation_and_preserves_existing_entry_signoff(self):
        pending, score, summary, review, existing = fixture()
        issue = {"record_id": "summary", "kind": "contradiction", "quote": "出现疼痛", "fact_id": "old"}
        score["verified_unsupported_claims"].append(issue)
        review["source_record_score_sha256"] = _digest(score)
        with self.assertRaisesRegex(ValueError, "旧有效判定"):
            manual.merge_reviews(summary, review, pending, "pending-sha", score)
        with TemporaryDirectory() as folder:
            entries = Path(folder) / "entries.json"
            write_json(entries, review)
            entry_sha = digest_file(entries)
            manual.prepare(entries, pending, "pending-sha", score)
            self.assertEqual(digest_file(entries), entry_sha)
            reconciliation, _ = read_frozen(manual._reconciliation_path(entries))
            self.assertEqual(reconciliation["decisions"][0]["old_issue"], issue)
            self.assertEqual(reconciliation["summary"], pending["terminal_record"]["summary"])
        reconciliation.update(reviewer=review["reviewer"], reviewed_at=review["reviewed_at"])
        decision = reconciliation["decisions"][0]
        decision.update(verdict="supported", reason="逐项核对摘要", sources=[{"turn_id": "T003", "quote": "疼"}])
        updated, delta = manual.merge_reviews(summary, review, pending, "pending-sha", score, reconciliation)
        self.assertEqual(delta["summary"]["contradiction"], 0)
        self.assertIn(existing, updated["verified_unsupported_claims"])
        self.assertNotIn(issue, updated["verified_unsupported_claims"])
        self.assertEqual(updated["fact_ratings"], score["fact_ratings"])
        decision["verdict"] = "contradiction"
        updated, delta = manual.merge_reviews(summary, review, pending, "pending-sha", score, reconciliation)
        self.assertIn(issue, updated["verified_unsupported_claims"])
        self.assertEqual(delta["summary"]["contradiction"], 1)
        decision["old_issue"] = {**issue, "quote": "另一句"}
        with self.assertRaisesRegex(ValueError, "引文已变化"):
            manual.merge_reviews(summary, review, pending, "pending-sha", score, reconciliation)

    def test_handoff_from_v1_to_v2_verifies_all_scenes_and_preserves_na(self):
        pending, score, summary, review, _ = fixture()
        issue = {"record_id": "summary", "kind": "contradiction", "quote": "出现疼痛", "fact_id": "old"}
        score["verified_unsupported_claims"].append(issue)
        review["source_record_score_sha256"] = _digest(score)
        evidence = {"turns": pending["patient_dialogue"]}
        dialogue_sha = _digest(evidence)
        scene_items, archived_rows = [], []
        for index in range(66):
            target = index == 6
            case, arm, repeat = manual.TARGET if target else (f"fixture_{index}", "M1", 1)
            cap = int(index >= 4)
            row = {"case_id": case, "arm": arm, "repeat": repeat, "scene_key": str(index),
                   "cqcr": 0.5, "eligible_facts": 1, "capture_rate": cap, "correct_capture": cap,
                   "record_rate": cap, "correct_record": cap, "evidence_retention": 1 if cap else None}
            scored = score if target else {**score, "record_claim_issue_status": "complete", "unsupported_claims": [],
                                            "record_claim_adjudication": {"status": "complete"},
                                            "fact_ratings": [{"fact_id": "f", "rating_status": "complete",
                                                              "supported_record_status": "correct" if cap else "missing"}],
                                            "retained_fact_ids": ["f"] if cap else []}
            record = {"capture": {"fact_ratings": [{"fact_id": "f", "rating_status": "complete",
                                                    "dialogue": {"status": "correct" if cap else "missing"}}]},
                      "record_score": scored, "doctor_record": pending["terminal_record"], "dialogue": evidence}
            item = {"row": row, "record": record, "dialogue_sha256": dialogue_sha,
                    "target": {"targets": []}, "evaluation": {"coverage": {"cqcr": 0.5}}}
            scene_items.append(item)
            archived_rows.append({**row, "end_to_end_retention": cap, "retention_numerator": cap,
                                  "evaluation_status": {"unsupported_record": "pending_human_review" if target else "valid"}})
        identity = {"schema": manual.V1_SCHEMA, "source_report_sha256": "frozen", "repair_report_sha256": "repaired"}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            base = root / "data/processed/interviews/sop_evaluation"
            v1, v2 = base / "v1", base / "v2"
            write_json(v1 / "finalization_plan.json", identity)
            evidence_path = v1 / "private/pending_claim_review.json"
            write_json(evidence_path, pending)
            _, audit_sha = _checkpoint(v1 / "private/demo_006_M0_claim_review.json",
                {"finalization_plan_sha256": _digest(identity), "record_score_sha256": _digest(score)},
                lambda: {"calls": [], "status": "pending_human_review", "score": score,
                         "items": pending["unresolved_items"], "manual_evidence": {key: pending[key] for key in
                             ("terminal_record", "patient_dialogue", "applicable_chart", "original_claim_errors")}})
            write_json(v1 / "report.json", {"runs": archived_rows, "plan": {"evaluation_finalization": {
                "scoped_review_sha256": audit_sha, "status": "pending_human_review",
                "case_id": manual.TARGET[0], "arm": manual.TARGET[1], "repeat": manual.TARGET[2]}}})
            old_report_sha = digest_file(v1 / "report.json")
            entries, signed_summary = base / "entries.json", v1 / "private/summary.json"
            args = ["manual_review", "--project-root", str(root), "--source", str(base / "full"),
                    "--repair", str(base / "repair"), "--final-v1", str(v1), "--comparison-dir", str(root / "sop"),
                    "--key-questions", str(base / "keys.json"), "--entries", str(entries)]
            with (patch.object(manual, "load_bundle", return_value=({}, {}, scene_items,
                                {"source_report_sha256": "frozen"})),
                  patch.object(manual, "load_repaired", return_value=(scene_items, {"repair_report_sha256": "repaired"})),
                  patch.object(manual, "write_report", return_value={"cohort_analysis": {
                      "overall": {"unsupported_record": {"valid": 66}}, "core_evaluation": {"completed_scenes": 66}}}) as writer):
                with patch("sys.argv", [*args, "prepare"]):
                    manual.main()
                template, _ = read_frozen(entries)
                evidence, _ = read_frozen(base / "entries-evidence.json")
                self.assertEqual([item["record_id"] for item in evidence["record_entries"]], ["entry_01", "entry_13"])
                self.assertEqual(template["source_sha256"], digest_file(evidence_path))
                write_json(entries, {**template, "reviewer": review["reviewer"], "reviewed_at": review["reviewed_at"],
                                     "decisions": review["decisions"]})
                reconciliation_path = manual._reconciliation_path(entries)
                reconciliation, _ = read_frozen(reconciliation_path)
                reconciliation.update(reviewer=review["reviewer"], reviewed_at=review["reviewed_at"])
                reconciliation["decisions"][0].update(verdict="supported", reason="已核对患者原话",
                    sources=[{"turn_id": "T003", "quote": "疼"}])
                write_json(reconciliation_path, reconciliation)
                write_json(signed_summary, {**summary, "source_sha256": template["source_sha256"]})
                with patch("sys.argv", [*args, "import", "--summary", str(signed_summary), "--out", str(v2)]):
                    manual.main()
            acceptance, _ = read_frozen(v2 / "acceptance.json")
            self.assertEqual(acceptance["scenes_verified"], 66)
            self.assertEqual(acceptance["record_claim_review"]["complete_before"], 65)
            self.assertEqual(acceptance["record_claim_review"]["complete_after"], 66)
            self.assertEqual(acceptance["record_claim_review"]["added_cost"]["calls"], 0)
            self.assertEqual(acceptance["record_claim_review"]["summary_reconciliation"], [
                {"number": 1, "old": "contradiction", "new": "supported"}])
            _, rows, checkpoints, _ = writer.call_args.args
            self.assertEqual(sum(row["evidence_retention"] is None for row in rows), 4)
            self.assertTrue(all(row["cqcr"] == 0.5 for row in rows))
            self.assertNotIn(issue, checkpoints["6"]["record_score"]["verified_unsupported_claims"])
            self.assertEqual(checkpoints["6"]["record_score"]["fact_ratings"], score["fact_ratings"])
            self.assertEqual(digest_file(v1 / "report.json"), old_report_sha)
