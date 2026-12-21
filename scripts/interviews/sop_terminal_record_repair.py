"""Bounded, evidence-only recovery of a record after an encounter has ended."""

from __future__ import annotations

from copy import deepcopy
from time import monotonic

from scripts.interviews.offline_sop_pipeline import LLMOutputError, PipelineError, local_chat
from scripts.interviews.sop_dialogue_runtime import (
    CHART_KEYS, DOCTOR_RECORD_RECOVERY, SCOPES, STATES, TEMPORAL_STATES, InvalidModelOutput,
    _dialogue, _messages, _record_flags, _utterance, _validate_doctor, _validate_patient_turn_ids,
)

MAX_RECOVERIES = 3
ROOT_KEYS = {"summary", "entries", "handoff"}
ENTRY_KEYS = {"field", "state", "value", "scope", "turn_ids"}
HANDOFF_KEYS = {"field", "note", "turn_ids"}
GROUNDING = """
entries 的 value 必须是引用里连续逐字出现的患者原话或适用病历的 value，保留必要的否定、时段及对象限定。
不要用医生问题的措辞补全患者没有说过的细节。字段、状态、范围和时段须由引用及上下文支持。
无法确认的事项列为待核实，不写推测。摘要由程序依据合格条目汇编，summary 请填写空字符串。
""".strip()
PATCH = """
只修复 validation_errors 中列出的条目。返回 {"repairs":[{"section":"entries 或 handoff",
"index":从1开始的条目编号,"replacement":完整的合规条目或null}]}，每个需要修复的条目恰好返回一次。
若没有支持该临床事实的证据，replacement 填 null，该项会作为待核实处理。不得新增或修改未列出的条目。
""".strip()


def auxiliary_model_call(setup, seed, role, calls, messages, transport=None, increase_budget=False, *,
                         transport_chat=None, recovery=True):
    """Record the same local provider parameters with an opt-in private transport trace."""
    service = "doctor" if role == "record" else "judge"
    tokens = setup["max_tokens"][role]
    if increase_budget:
        tokens += min(tokens, 2400)
    trace = transport if transport is not None else {}
    entry = {"role": role, "usage": None, "status": "failed", "recovery": recovery, "private_transport": trace}
    calls.append(entry)
    started = monotonic()
    try:
        def observe(data):
            trace.update(data)

        response = (transport_chat or local_chat)(
            setup["endpoints"][service], setup["models"][service], messages, setup["timeout_seconds"], tokens,
            seed=seed, temperature=setup.get("sampling", {}).get("temperature", 0.1),
            usage_observer=lambda usage: entry.update(usage=usage if isinstance(usage, dict) else None),
            request_observer=observe, response_content_observer=lambda raw: trace.update(raw_assistant_text=raw),
        )
        entry["status"] = "returned"
        return response
    finally:
        entry["elapsed_seconds"] = round(monotonic() - started, 3)


def _unwrap(response):
    if isinstance(response, dict) and set(response) == {"record"} and isinstance(response["record"], dict):
        return response["record"], ["unwrap_record_object"]
    return response, []


def _diagnose(record, fields, turns, chart):
    errors = []
    if not isinstance(record, dict) or set(record) != ROOT_KEYS:
        return [{"code": "doctor_record_shape", "path": "record", "current": record,
                 "required": "仅包含 summary、entries 和 handoff 的对象"}]
    for section in ("entries", "handoff"):
        if not isinstance(record[section], list):
            errors.append({"code": "doctor_record_shape", "path": section, "current": record[section],
                           "required": "数组"})
    if not isinstance(record["summary"], str) or len(record["summary"]) > 4000:
        errors.append({"code": "doctor_record_shape", "path": "summary", "current": record["summary"],
                       "required": "不超过4000字的字符串"})
    if errors:
        return errors

    def add(section, index, key, requirement, code="doctor_record_entry_shape"):
        row = record[section][index - 1]
        errors.append({"code": code, "section": section, "index": index, "field": row.get("field")
                       if isinstance(row, dict) else None, "path": key,
                       "current": row.get(key) if key and isinstance(row, dict) else row, "required": requirement})

    for section, required in (("entries", ENTRY_KEYS), ("handoff", HANDOFF_KEYS)):
        for index, row in enumerate(record[section], 1):
            actual = set(row) if isinstance(row, dict) else set()
            if section == "entries":
                actual -= {"temporal_status"}
            if actual != required:
                add(section, index, None, "条目须包含 " + "、".join(sorted(required)))
                continue
            if not isinstance(row["field"], str) or row["field"] not in fields:
                add(section, index, "field", "使用 fields 中的字段编号", "record_field_unknown")
            if not _validate_patient_turn_ids(row["turn_ids"]):
                add(section, index, "turn_ids", "有效话轮或病历编号组成的数组")
            if section == "handoff":
                if not _utterance(row["note"], 1500):
                    add(section, index, "note", "待核实说明", "doctor_handoff_shape")
                continue
            for key, allowed in (("state", STATES), ("scope", SCOPES), ("temporal_status", TEMPORAL_STATES)):
                value = row.get(key, "unspecified")
                if not isinstance(value, str) or value not in allowed:
                    add(section, index, key, "允许值 " + "、".join(sorted(allowed)),
                        "doctor_record_temporal_shape" if key == "temporal_status" else "doctor_record_entry_shape")
            if not _utterance(row["value"], 1500):
                add(section, index, "value", "最多1500字的非空逐字引文")
    if errors:
        return errors

    # Keep the existing structural, uncertainty, and bare-denial checks.
    _validate_doctor({"action": "finish", "text": "本次采集已结束。", "record": record})
    for flag in _record_flags(record, fields, turns, chart):
        section = "handoff" if flag["code"].startswith("handoff") else "entries"
        add(section, flag["entry"], "turn_ids", "须有同字段适用病历或真实患者证据，不能用未知答复支持否认",
            flag["code"])
    patients = {turn["turn_id"]: turn["text"] for turn in turns if turn["role"] == "patient"}
    chart_by_id = {item["chart_id"]: item for item in chart}
    for index, row in enumerate(record["entries"], 1):
        if not any(
            (cited in patients and row["value"].strip() in patients[cited]) or
            (cited in chart_by_id and all(row.get(key, "unspecified") == chart_by_id[cited].get(key, "unspecified")
                                         for key in ("field", "value", "state", "scope", "temporal_status")))
            for cited in row["turn_ids"]
        ):
            add("entries", index, "value", "引用内的患者逐字原话，或值、状态、范围和时段一致的适用病历",
                "record_value_not_grounded")
    return errors


def _apply_patch(record, response, keys, fields):
    if not isinstance(response, dict) or set(response) != {"repairs"} or not isinstance(response["repairs"], list):
        raise InvalidModelOutput("record_repair_patch_shape")
    changes = {}
    for item in response["repairs"]:
        if (not isinstance(item, dict) or set(item) != {"section", "index", "replacement"}
                or not isinstance(item["section"], str) or type(item["index"]) is not int):
            raise InvalidModelOutput("record_repair_patch_index")
        key = item["section"], item["index"]
        if key not in keys or key in changes:
            raise InvalidModelOutput("record_repair_patch_index")
        changes[key] = item["replacement"]
    if changes.keys() != keys:
        raise InvalidModelOutput("record_repair_patch_incomplete")
    result = {"summary": record["summary"], "entries": [], "handoff": []}
    pending = []
    for section in ("entries", "handoff"):
        for index, original in enumerate(record[section], 1):
            replacement = changes.get((section, index), original)
            if replacement is not None:
                result[section].append(replacement)
            elif (section, index) in changes:
                field = original.get("field") if isinstance(original, dict) else None
                if section == "entries" and isinstance(field, str) and field in fields:
                    pending.append({"field": field, "note": "证据待核实。", "turn_ids": []})
            else:
                result[section].append(original)
    result["handoff"].extend(pending)
    return result


def recover_terminal_record(dialogue, fields, doctor_chat, *, attempts=None, traced_chat=None):
    """Keep a private audit. Optional traced_chat returns transport via a mutable mapping."""
    turns = dialogue["turns"]
    chart = [item for item in dialogue.get("initial_chart", []) if item.get("applicable_to_current_visit") is True]
    payload = {"fields": fields, "dialogue": _dialogue(turns)}
    if chart:
        payload["initial_chart"] = [{key: item[key] for key in CHART_KEYS if key in item} for item in chart]
    attempts = attempts if attempts is not None else []
    candidate, errors = None, []
    increase_budget = False
    for number in range(MAX_RECOVERIES + 1):
        requested = {**payload}
        system = DOCTOR_RECORD_RECOVERY
        if traced_chat is not None or number:
            system += f"\n\n{GROUNDING}"
        keys = {(row["section"], row["index"]) for row in errors if "section" in row}
        patch = bool(keys) and all("section" in row for row in errors)
        if errors:
            requested.update(previous_record=candidate, validation_errors=errors)
        if patch:
            system += f"\n\n{PATCH}"
        attempt = {"number": number, "mode": "indexed_repair" if patch else "generate", "transport": {}}
        attempts.append(attempt)
        messages = _messages(system, requested)
        try:
            response = (traced_chat(messages, attempt["transport"], increase_budget) if traced_chat is not None
                        else doctor_chat(messages))
        except LLMOutputError as exc:
            attempt["error"] = {"code": "record_response_unparseable", "detail": str(exc)}
            increase_budget |= attempt["transport"].get("finish_reason") == "length"
            continue
        except (PipelineError, OSError) as exc:
            attempt["error"] = {"code": type(exc).__name__, "detail": str(exc)}
            raise
        attempt["parsed_response"] = deepcopy(response)
        try:
            if patch:
                candidate = _apply_patch(candidate, response, keys, fields)
            else:
                candidate, attempt["structural_repairs"] = _unwrap(response)
        except InvalidModelOutput as exc:
            attempt["error"] = {"code": str(exc), "required": "恰好返回指定索引，使用完整替换条目或 null"}
            errors = [*errors, {**attempt["error"], "section": min(keys)[0], "index": min(keys)[1]}]
            continue
        errors = _diagnose(candidate, fields, turns, chart)
        attempt["validation_errors"] = errors
        if not errors:
            # Keep unbound prose out of the generated chart. Factual text comes from checked entries.
            summary = "\n".join(f"{fields[row['field']]}：{row['value']}" for row in candidate["entries"])[:4000]
            handoff = [{**item, "note": "该项信息待核实。"} for item in candidate["handoff"]]
            return {**candidate, "summary": summary, "handoff": handoff}, []
    code = errors[0]["code"] if errors else attempts[-1]["error"]["code"]
    raise InvalidModelOutput(code)
