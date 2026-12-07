"""Track candidate observations, their evidence, and human review decisions.

Annotation files remain immutable inputs. Review decisions live in a separate,
versioned file and are bound to the annotation, evidence and catalog hashes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


_LOCK = threading.RLock()
_BATCH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_DEMO_RE = re.compile(r"^demo_\d{3}$")
_SOURCES = {"patient_report", "caregiver_report", "clinician_observation", "clinician_statement", "unknown"}
_ASSERTIONS = {"present", "absent", "uncertain", "unknown", "declined", "not_applicable"}
_FIELDS = ("concept_id", "observation", "source_type", "assertion_status", "effective_time", "value", "unit")


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _source_revisions(
    sources: list[dict[str, Any]], catalog_revision: str, stored_revision: object,
) -> tuple[str, bool]:
    # Match the original canonical object hash. Incremental hashing also lets
    # us verify a previously reviewed prefix without re-encoding its evidence.
    digest = hashlib.sha256(b'{"catalog_revision":' + _canonical_json(catalog_revision) + b',"sources":[')
    matches_prefix = False
    for index, source in enumerate(sources):
        if index:
            digest.update(b",")
        digest.update(_canonical_json(source))
        if stored_revision and not matches_prefix:
            prefix = digest.copy()
            prefix.update(b"]}")
            matches_prefix = prefix.hexdigest() == stored_revision
    digest.update(b"]}")
    return digest.hexdigest(), matches_prefix


def _root(project_root: Path, batch_id: str) -> Path:
    if not isinstance(batch_id, str) or not _BATCH_RE.fullmatch(batch_id):
        raise ValueError("批次编号格式无效。")
    base = Path(project_root).resolve()
    path = (base / "data" / "processed" / "interviews" / batch_id).resolve()
    if base not in path.parents:
        raise ValueError("观察复核路径无效。")
    return path


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取观察复核数据：{path.name}") from exc


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        Path(temporary).replace(path)
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextmanager
def _review_lock(root: Path) -> Iterator[None]:
    # POSIX flock also protects updates when separate Web workers/CLI processes
    # operate on this batch. The project servers and macOS both support it.
    import fcntl

    directory = root / "review"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with _LOCK:
        fd = os.open(directory / ".observation_reviews.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


def load_concept_catalog(project_root: Path | None = None) -> dict[str, Any]:
    configured = Path(project_root) / "configs" / "interview_concepts.json" if project_root else None
    path = configured if configured and configured.is_file() else Path(__file__).resolve().parents[3] / "configs" / "interview_concepts.json"
    payload = _read(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("concepts"), list):
        raise ValueError("概念目录格式无效。")
    index: dict[str, dict[str, Any]] = {}
    for item in payload["concepts"]:
        if not isinstance(item, dict) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]{0,127}", str(item.get("concept_id") or "")):
            raise ValueError("概念目录中存在无效 ID。")
        if item["concept_id"] in index:
            raise ValueError("概念目录中存在重复 ID。")
        index[item["concept_id"]] = item
    return {**payload, "revision": _digest(payload)}


def load_concept_registry(project_root: Path | None = None) -> dict[str, Any]:
    """Return the versioned catalog for session definition snapshots."""
    return load_concept_catalog(project_root)


def stable_observation_id(demo_id: str, position: int, item: dict[str, Any]) -> str:
    source = {key: value for key, value in item.items() if key not in {"observation_id", "review"}}
    return "obs_" + _digest({"demo_id": demo_id, "position": position, "source": source})[:24]


def _collect(project_root: Path, batch_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], bool]:
    root = _root(project_root, batch_id)
    manifest = root / "corpus_manifest.csv"
    if not manifest.is_file():
        raise ValueError("批次清单不存在。")
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    catalog = load_concept_catalog(project_root)
    sources: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    extraction_complete = bool(rows)
    for row in rows:
        demo_id = row.get("demo_id", "")
        if not _DEMO_RE.fullmatch(demo_id):
            raise ValueError("批次样本编号无效。")
        path = root / "annotations" / f"{demo_id}.json"
        if not path.is_file():
            extraction_complete = False
            continue
        extraction_complete = extraction_complete and row.get("annotation_status") == "complete"
        annotation = _read(path)
        if not isinstance(annotation, dict) or not isinstance(annotation.get("items"), list):
            raise ValueError(f"{demo_id} 抽取结果格式无效。")
        evidence_path = root / "redaction" / f"{demo_id}.jsonl"
        try:
            evidence_text = evidence_path.read_text(encoding="utf-8")
            segments = [json.loads(line) for line in evidence_text.splitlines() if line.strip()]
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"{demo_id} 缺少有效的脱敏证据。") from exc
        source_index = {segment.get("segment_id"): segment.get("deidentified_text", "") for segment in segments}
        encounter_index = {segment.get("segment_id"): segment.get("encounter_id", f"{demo_id}_e001")
                           for segment in segments}
        sources.append({"demo_id": demo_id, "annotation": annotation, "evidence": evidence_text,
                        "authorization_status": row.get("authorization_status"), "redaction_status": row.get("redaction_status"),
                        "transcript_status": row.get("transcript_status")})
        for position, source in enumerate(annotation["items"]):
            if not isinstance(source, dict):
                raise ValueError(f"{demo_id} 存在无效观察条目。")
            item = {**source, "demo_id": demo_id}
            item["observation_id"] = stable_observation_id(demo_id, position, source)
            item.setdefault("source_type", "unknown")
            # Legacy extraction did not encode polarity. Missing metadata is
            # not evidence that the patient explicitly said "I don't know".
            item.setdefault("assertion_status", None)
            item.setdefault("effective_time", None)
            item.setdefault("value", None)
            item.setdefault("unit", None)
            refs = item.get("evidence")
            item["evidence_valid"] = bool(refs) and isinstance(refs, list) and all(
                isinstance(ref, dict) and ref.get("demo_id") == demo_id
                and isinstance(ref.get("quote"), str) and bool(ref["quote"].strip())
                and ref["quote"] in source_index.get(ref.get("segment_id"), "")
                and item.get("encounter_id", f"{demo_id}_e001") == encounter_index.get(ref.get("segment_id"))
                for ref in refs
            )
            item["source_approved"] = all(row.get(key) == "approved" for key in ("authorization_status", "transcript_status", "redaction_status"))
            observations.append(item)
    return observations, sources, catalog, extraction_complete


def observation_eligible_for_sop(item: dict[str, Any], *, include_pending: bool = False) -> bool:
    if not item["evidence_valid"] or not item["source_approved"]:
        return False
    decision = item["review"]["decision"]
    if include_pending:
        return decision in {"pending", "approve", "edit"}
    return item["concept_registered"] and decision in {"approve", "edit"}


def get_observations(project_root: Path, batch_id: str) -> dict[str, Any]:
    observations, sources, catalog, extraction_complete = _collect(project_root, batch_id)
    path = _root(project_root, batch_id) / "review" / "observation_reviews.json"
    stored = _read(path) if path.is_file() else {}
    if not isinstance(stored, dict):
        raise ValueError("观察审核文件格式无效。")
    stored_revision = stored.get("source_revision")
    source_revision, matches_prefix = _source_revisions(sources, catalog["revision"], stored_revision)
    stale = bool(stored) and stored_revision != source_revision and not matches_prefix
    reviews = stored.get("reviews", {}) if not stale else {}
    if not isinstance(reviews, dict):
        raise ValueError("观察审核内容格式无效。")
    concepts = {item["concept_id"]: item for item in catalog["concepts"]}
    for item in observations:
        review = reviews.get(item["observation_id"], {})
        item["original_observation"] = {key: item.get(key) for key in _FIELDS}
        if review.get("decision") in {"approve", "edit", "reject"}:
            item.update({key: value for key, value in review.get("edited", {}).items() if key in _FIELDS})
        item["review"] = {"decision": "pending", **{key: review[key] for key in ("decision", "reason", "reviewer", "reviewed_at") if key in review}}
        item["concept_registered"] = isinstance(item.get("concept_id"), str) and item["concept_id"] in concepts
    total = len(observations)
    accepted = sum(item["review"]["decision"] in {"approve", "edit"} for item in observations)
    rejected = sum(item["review"]["decision"] == "reject" for item in observations)
    pending = total - accepted - rejected
    valid = all(observation_eligible_for_sop(item)
                for item in observations if item["review"]["decision"] in {"approve", "edit"})
    return {
        "batch_id": batch_id, "revision": int(stored.get("revision", 0)), "source_revision": source_revision,
        "stale_reviews": stale, "items": observations, "concepts": catalog["concepts"],
        "catalog_id": catalog["catalog_id"], "catalog_version": catalog["version"], "catalog_revision": catalog["revision"],
        "summary": {"total": total, "pending": pending, "accepted": accepted, "rejected": rejected,
                    "unregistered": sum(not item["concept_registered"] for item in observations)},
        "extraction_complete": extraction_complete,
        "ready_for_sop": bool(extraction_complete and total and accepted and pending == 0 and valid),
        "ready_for_candidate_sop": extraction_complete and any(
            observation_eligible_for_sop(item, include_pending=True) for item in observations
        ),
        "history": stored.get("history", []),
    }


def _validate_edited(item: dict[str, Any], concepts: dict[str, dict[str, Any]]) -> None:
    concept = concepts.get(item.get("concept_id")) if isinstance(item.get("concept_id"), str) else None
    if not concept:
        raise ValueError("纳入观察前请映射到已登记概念，或将该观察排除。")
    if not isinstance(item.get("observation"), str) or not item["observation"].strip() or len(item["observation"]) > 4000:
        raise ValueError("观察描述不能为空且不能超过 4000 字。")
    if not isinstance(item.get("source_type"), str) or item["source_type"] not in _SOURCES or (item.get("assertion_status") is not None and item.get("assertion_status") not in concept["allowed_states"]):
        raise ValueError("观察来源或状态不符合概念定义。")
    value = item.get("value")
    value_type = concept.get("value_type")
    if value is not None and ((value_type == "string" and not isinstance(value, str)) or
                              (value_type == "boolean" and not isinstance(value, bool))):
        raise ValueError("观察值类型与概念定义不一致。")
    if len(json.dumps(value, ensure_ascii=False)) > 4000:
        raise ValueError("观察值过长。")
    if item.get("unit") not in (None, "") and item["unit"] not in concept.get("units", []):
        raise ValueError("观察单位不在概念允许范围内。")
    if item.get("effective_time") is not None and (not isinstance(item["effective_time"], str) or len(item["effective_time"]) > 500):
        raise ValueError("观察时间请保留为不超过 500 字的原话描述。")


def save_observation_reviews(
    project_root: Path, batch_id: str, items: object, reviewer: str, expected_revision: int | None = None,
    expected_source_revision: str | None = None,
) -> dict[str, Any]:
    if not isinstance(items, list) or not items or len(items) > 5000:
        raise ValueError("请提交需要审核的观察条目。")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("观察审核人不能为空。")
    root = _root(project_root, batch_id)
    with _review_lock(root):
        state = get_observations(project_root, batch_id)
        if expected_revision is not None and (isinstance(expected_revision, bool) or expected_revision != state["revision"]):
            raise ValueError("观察审核已被其他页面更新，请刷新后重试。")
        if expected_source_revision is not None and expected_source_revision != state["source_revision"]:
            raise ValueError("观察来源或概念定义已经变化，请刷新后重新复核。")
        path = root / "review" / "observation_reviews.json"
        previous = _read(path) if path.is_file() else {}
        reviews = dict(previous.get("reviews", {})) if not state["stale_reviews"] else {}
        history = list(previous.get("history", []))
        index = {item["observation_id"]: item for item in state["items"]}
        concepts = {item["concept_id"]: item for item in state["concepts"]}
        seen = set()
        now = _now()
        for payload in items:
            if not isinstance(payload, dict):
                raise ValueError("观察审核条目格式无效。")
            observation_id = payload.get("observation_id")
            if not isinstance(observation_id, str) or observation_id not in index or observation_id in seen:
                raise ValueError("观察编号未知或重复，请刷新后重试。")
            seen.add(observation_id)
            decision = payload.get("decision")
            reason = str(payload.get("reason") or "").strip()
            if decision not in {"approve", "edit", "reject"}:
                raise ValueError("观察审核请选择接受、修订或排除。")
            if len(reason) > 4000 or (decision in {"edit", "reject"} and not reason):
                raise ValueError("修订或排除观察时必须填写原因，长度不超过 4000 字。")
            current = index[observation_id]
            edited = {key: payload.get(key, current.get(key)) for key in _FIELDS}
            if edited["assertion_status"] == "":
                edited["assertion_status"] = None
            changed = any(edited[key] != current.get(key) for key in _FIELDS)
            if changed and decision != "edit":
                raise ValueError("修改了观察内容，请选择修订并填写原因。")
            if decision in {"approve", "edit"}:
                if not current["evidence_valid"] or not current["source_approved"]:
                    raise ValueError("观察缺少有效的已审核脱敏证据，不能纳入。")
                _validate_edited(edited, concepts)
            replacement = {"decision": decision, "reason": reason, "reviewer": reviewer.strip(), "reviewed_at": now,
                           "edited": edited}
            history.append({"observation_id": observation_id, "decision": decision, "reason": reason,
                            "reviewer": reviewer.strip(), "reviewed_at": now, "previous": reviews.get(observation_id),
                            "updated": replacement, "source_revision": state["source_revision"]})
            reviews[observation_id] = replacement
        _write(path, {"schema_version": "1.0.0", "revision": state["revision"] + 1,
                      "source_revision": state["source_revision"], "reviews": reviews, "history": history})
        return get_observations(project_root, batch_id)


def accepted_observations(project_root: Path, batch_id: str) -> dict[str, Any]:
    state = get_observations(project_root, batch_id)
    if not state["ready_for_sop"]:
        summary = state["summary"]
        raise ValueError(f"请先完成结构化观察复核并纳入至少一条：待审核 {summary['pending']}，已纳入 {summary['accepted']}。")
    return {**state, "items": [item for item in state["items"] if item["review"]["decision"] in {"approve", "edit"}]}
