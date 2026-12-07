"""Local retrieval of reviewed professional knowledge for SOP drafting."""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


KNOWLEDGE_BASE_ENV = "WOUNDCARE_SOP_KNOWLEDGE_BASE"
KNOWLEDGE_BASE_PATH = Path("data/knowledge/interview_sop.json")
MAX_SOURCE_BYTES = 4 * 1024 * 1024
MAX_CHUNK_CHARS = 1600
MAX_MATCHES = 8
_ID = re.compile(r"[A-Za-z][A-Za-z0-9_.:-]{0,127}")
_LATIN = re.compile(r"[a-z0-9][a-z0-9_.:-]{2,}")
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_PUBLIC_FIELDS = ("chunk_id", "title", "source_version", "locator", "reviewer", "reviewed_at", "source_url")


def _required_text(chunk: dict[str, Any], field: str, max_length: int) -> str:
    value = chunk.get(field)
    if not isinstance(value, str) or not value.strip() or len(value) > max_length:
        raise ValueError(f"知识库资料的 {field} 缺失或超长。")
    return value.strip()


def _normalize_chunk(chunk: dict[str, Any], chunk_id: str) -> dict[str, Any]:
    cleaned = {
        "chunk_id": chunk_id,
        "title": _required_text(chunk, "title", 240),
        "source_version": _required_text(chunk, "source_version", 120),
        "locator": _required_text(chunk, "locator", 300),
        "text": _required_text(chunk, "text", MAX_CHUNK_CHARS),
        "reviewer": _required_text(chunk, "reviewer", 120),
        "reviewed_at": _required_text(chunk, "reviewed_at", 64),
    }
    try:
        datetime.fromisoformat(cleaned["reviewed_at"])
    except ValueError as exc:
        raise ValueError("知识库资料的 reviewed_at 必须为 ISO 日期或时间。") from exc
    tags = chunk.get("concept_ids", [])
    if not isinstance(tags, list) or len(tags) > 30 or any(
        not isinstance(tag, str) or not _ID.fullmatch(tag) for tag in tags
    ):
        raise ValueError("知识库资料的 concept_ids 必须是有效的概念 ID 数组。")
    cleaned["concept_ids"] = sorted(set(tags))
    if chunk.get("source_url") is not None:
        source_url = _required_text(chunk, "source_url", 1800)
        try:
            parsed = urlsplit(source_url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None:
                raise ValueError
        except ValueError as exc:
            raise ValueError("知识库资料的 source_url 必须是无凭据的 HTTP(S) 地址。") from exc
        cleaned["source_url"] = source_url
    return cleaned


def knowledge_base_path(project_root: Path) -> Path:
    configured = os.environ.get(KNOWLEDGE_BASE_ENV, "").strip()
    return project_root / (Path(configured).expanduser() if configured else KNOWLEDGE_BASE_PATH)


def read_knowledge_document(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_SOURCE_BYTES + 1)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError("无法读取本地专业知识库。") from exc
    if len(raw) > MAX_SOURCE_BYTES:
        raise ValueError("本地专业知识库超过 4 MiB。")
    try:
        payload = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("本地专业知识库必须是有效的 UTF-8 JSON。") from exc
    return payload, reviewed_knowledge_snapshot(payload)


def reviewed_knowledge_snapshot(payload: Any) -> dict[str, Any]:
    if (
        not isinstance(payload, dict) or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != 1 or not isinstance(payload.get("chunks"), list)
    ):
        raise ValueError("知识库格式应为 schema_version=1 与 chunks 数组。")
    approved = []
    seen = set()
    for chunk in payload["chunks"]:
        if not isinstance(chunk, dict):
            raise ValueError("知识库的每个片段必须是一个对象。")
        chunk_id = _required_text(chunk, "chunk_id", 128)
        if not _ID.fullmatch(chunk_id) or chunk_id in seen:
            raise ValueError("知识库片段 ID 无效或重复。")
        seen.add(chunk_id)
        status = chunk.get("review_status")
        if status not in ("approved", "pending", "rejected"):
            raise ValueError("知识库片段的 review_status 必须为 approved、pending 或 rejected。")
        if status == "approved":
            approved.append(_normalize_chunk(chunk, chunk_id))
    if not approved:
        return {"revision": None, "chunks": []}
    approved.sort(key=lambda chunk: chunk["chunk_id"])
    serialized = json.dumps(approved, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {"revision": hashlib.sha256(serialized.encode("utf-8")).hexdigest(), "chunks": approved}


def load_knowledge_base(project_root: Path) -> dict[str, Any]:
    """Load the same optional corpus for Web workers and the offline CLI."""
    try:
        _, snapshot = read_knowledge_document(knowledge_base_path(project_root))
    except FileNotFoundError as exc:
        if os.environ.get(KNOWLEDGE_BASE_ENV, "").strip():
            raise ValueError(f"{KNOWLEDGE_BASE_ENV} 指向的知识库文件不存在。") from exc
        return {"revision": None, "chunks": []}
    return snapshot


def merge_pending_knowledge(current: dict[str, Any], incoming: dict[str, Any]) -> int:
    """Add new source candidates while keeping reviewed entries intact."""
    existing = {chunk["chunk_id"].strip() for chunk in current["chunks"]}
    additions = [
        {**chunk, "review_status": "pending", "reviewer": "", "reviewed_at": ""}
        for chunk in incoming["chunks"] if chunk["chunk_id"].strip() not in existing
    ]
    if not additions:
        return 0
    # Preserve the source index and resolve IDs when different packs use
    # overlapping numbers for different source documents.
    current_records = current.get("source_index", [])
    incoming_records = incoming.get("source_index", [])
    for index in (current_records, incoming_records):
        if not isinstance(index, list) or any(
            not isinstance(record, dict) or type(record.get("source_id")) not in (int, str)
            for record in index
        ):
            raise ValueError("知识库来源索引格式无效。")
    records = list(current_records)
    used_ids = {record["source_id"] for record in records}
    next_id = max((value for value in used_ids if type(value) is int), default=0) + 1
    source_ids = {}
    for record in incoming_records:
        source_id = record["source_id"]
        key = ("title", "source_version", "archive_member")
        same = next((item for item in records if all(item.get(name) == record.get(name) for name in key)), None)
        if same:
            source_ids[source_id] = same["source_id"]
            continue
        if source_id in used_ids:
            destination_id = next_id
        else:
            destination_id = source_id
        records.append({**record, "source_id": destination_id})
        used_ids.add(destination_id)
        if type(destination_id) is int:
            next_id = max(next_id, destination_id + 1)
        source_ids[source_id] = destination_id
    for chunk in additions:
        if chunk.get("source_id") in source_ids:
            chunk["source_id"] = source_ids[chunk["source_id"]]
    if records:
        current["source_index"] = records
    current["chunks"].extend(additions)
    return len(additions)


def knowledge_rebuild_reason(project_root: Path, candidate: dict[str, Any]) -> str:
    """Compare the approved-content revision, including first-time configuration."""
    try:
        current = load_knowledge_base(project_root)
    except ValueError as exc:
        return str(exc)
    retrieval = candidate.get("knowledge_retrieval", {})
    if not isinstance(retrieval, dict):
        return "草案记录的知识库来源无效。"
    if retrieval.get("revision") != current["revision"]:
        return "专业知识库的已审核版本已变化。"
    return ""


def _terms(value: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    terms = set(_LATIN.findall(normalized))
    for run in _HAN.findall(normalized):
        terms.update(run[index:index + 2] for index in range(len(run) - 1))
    return terms


def retrieve_knowledge(
    corpus: dict[str, Any], concept_ids: set[str], concepts: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Rank by relevance and prioritize coverage across the observed concepts."""
    queries = {
        concept["concept_id"]: _terms(
            f'{concept["concept_id"]} {concept.get("label") or ""}'
        )
        for concept in concepts if concept["concept_id"] in concept_ids
    }
    ranked = []
    for chunk in corpus["chunks"]:
        tags = set(chunk["concept_ids"])
        matched = concept_ids & tags
        if tags:
            score = 100 * len(matched)
        else:
            document = _terms(f'{chunk["title"]} {chunk["text"]}')
            scores = {concept_id: len(terms & document) for concept_id, terms in queries.items()}
            # Require two independent term matches so generic words such as 伤口
            # cannot select every untagged document.
            matched = {concept_id for concept_id, score in scores.items() if score >= 2}
            score = sum(scores[concept_id] for concept_id in matched)
        if matched:
            ranked.append((score, {**chunk, "matched_concept_ids": sorted(matched)}))
    ranked.sort(key=lambda entry: (-entry[0], entry[1]["chunk_id"]))
    covered: set[str] = set()
    selected = []
    supplemental = []
    for _, chunk in ranked:
        matched = chunk["matched_concept_ids"]
        if not covered.issuperset(matched):
            selected.append(chunk)
            covered.update(matched)
            if len(selected) == MAX_MATCHES:
                return selected
        elif len(supplemental) < MAX_MATCHES:
            supplemental.append(chunk)
    return selected + supplemental[:MAX_MATCHES - len(selected)]


def validate_knowledge_evidence(
    citations: object, retrieved: list[dict[str, Any]], node_concepts: set[str]
) -> list[dict[str, str]]:
    """Keep exact excerpts from relevant retrieved chunks and server-owned metadata."""
    if not isinstance(citations, list):
        return []
    allowed = {
        chunk["chunk_id"]: chunk for chunk in retrieved
        if node_concepts.intersection(chunk["matched_concept_ids"])
    }
    validated = []
    seen = set()
    for citation in citations:
        if not isinstance(citation, dict):
            continue
        chunk_id = citation.get("chunk_id")
        quote = citation.get("quote")
        if not isinstance(chunk_id, str) or not isinstance(quote, str) or not quote.strip():
            continue
        chunk = allowed.get(chunk_id)
        identity = (chunk_id, quote)
        if chunk is None or quote not in chunk["text"] or identity in seen:
            continue
        seen.add(identity)
        validated.append({"quote": quote, **{key: chunk[key] for key in _PUBLIC_FIELDS if key in chunk}})
        if len(validated) >= MAX_MATCHES:
            break
    return validated
