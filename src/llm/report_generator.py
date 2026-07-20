"""Clinical wound analysis generation through an OpenAI-compatible LLM API."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any

_TISSUE_COLOR_LABELS = {
    "black": "黑色坏死/焦痂提示区",
    "red": "红色修复/肉芽提示区",
    "yellow": "黄色腐肉/渗出风险提示区",
    "other": "其他/不确定区",
}


class ModelOutputParseError(ValueError):
    """Raised when the LLM response cannot be converted to the report schema."""


def generate_wound_analysis(context: dict[str, Any], llm_config: dict[str, Any]) -> dict[str, Any]:
    """Generate a wound analysis summary from structured longitudinal context.

    The function uses an OpenAI-compatible chat completion endpoint when
    configured. If the model is unavailable, it returns a deterministic local
    summary so the UI flow remains usable.
    """

    runtime = _runtime_config(llm_config)
    if not runtime["base_url"] or not runtime["model"]:
        return _fallback_analysis(context, "LLM service is not configured.")

    try:
        text = _call_chat_completion(context, runtime)
        try:
            analysis = _parse_model_json(text)
        except ModelOutputParseError as exc:
            fallback = _fallback_analysis(context, f"LLM output could not be parsed: {exc}")
            fallback["raw_text"] = _sanitize_unstructured_model_text(text)
            return fallback
        return {
            "status": "llm",
            "provider": runtime["provider"],
            "model": runtime["model"],
            "generated_at": _now(),
            "analysis": analysis,
            "raw_text": text,
            "disclaimer": _disclaimer(),
        }
    except Exception as exc:  # noqa: BLE001 - the UI needs a graceful fallback.
        return _fallback_analysis(context, f"LLM service failed: {exc}")


def build_wound_analysis_request_preview(
    context: dict[str, Any],
    llm_config: dict[str, Any],
) -> dict[str, Any]:
    """Return a safe preview of the prompt and runtime used for wound analysis."""

    runtime = _runtime_config(llm_config)
    compact_context = _compact_analysis_context(context)
    return {
        "provider": runtime["provider"],
        "base_url": runtime["base_url"],
        "model": runtime["model"],
        "temperature": runtime["temperature"],
        "max_tokens": runtime["max_tokens"],
        "timeout_seconds": runtime["timeout_seconds"],
        "disable_thinking": runtime["disable_thinking"],
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _system_prompt()},
            {"role": "user", "content": _analysis_prompt_from_compact_context(compact_context)},
        ],
        "context_preview": compact_context,
        "output_schema": {
            "summary": "string",
            "trend": "string",
            "risk_flags": ["string"],
            "care_suggestions": ["string"],
            "follow_up_focus": ["string"],
        },
    }


def _runtime_config(config: dict[str, Any]) -> dict[str, Any]:
    api_key_env = str(config.get("api_key_env") or "WOUNDCARE_LLM_API_KEY")
    base_url_env = str(config.get("base_url_env") or "WOUNDCARE_LLM_BASE_URL")
    model_env = str(config.get("model_name_env") or "WOUNDCARE_LLM_MODEL")
    return {
        "provider": str(config.get("provider") or "qwen"),
        "base_url": (os.environ.get(base_url_env) or str(config.get("base_url") or "")).rstrip("/"),
        "api_key": os.environ.get(api_key_env) or str(config.get("api_key") or ""),
        "model": os.environ.get(model_env) or str(config.get("model_name") or ""),
        "temperature": float(config.get("temperature", 0.2)),
        "max_tokens": int(config.get("max_tokens", 1200)),
        "timeout_seconds": float(config.get("timeout_seconds", 60)),
        "disable_thinking": _env_bool("WOUNDCARE_LLM_DISABLE_THINKING", config.get("disable_thinking", True)),
    }


def _system_prompt() -> str:
    return (
        "你是伤口照护团队的临床资料整理助手。"
        "只能根据提供的结构化数据生成辅助分析，不能替代医生诊断。"
        "输出必须是一个合法 JSON 对象，不要输出 Markdown、解释、推理过程、"
        "thinking process、分析步骤、<think> 内容或 JSON 之外的任何文字。"
        "回答的第一个字符必须是 {，最后一个字符必须是 }。"
    )


def _call_chat_completion(context: dict[str, Any], runtime: dict[str, Any]) -> str:
    endpoint = f"{runtime['base_url']}/chat/completions"
    payload = {
        "model": runtime["model"],
        "temperature": runtime["temperature"],
        "max_tokens": runtime["max_tokens"],
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": _system_prompt(),
            },
            {
                "role": "user",
                "content": _analysis_prompt(context),
            },
        ],
    }
    if runtime.get("disable_thinking"):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if runtime["api_key"]:
        headers["Authorization"] = f"Bearer {runtime['api_key']}"
    request = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=runtime["timeout_seconds"]) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"{exc.code} {exc.reason}: {detail}") from exc
    message = body["choices"][0].get("message", {})
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(str(part.get("text") or "") if isinstance(part, dict) else str(part) for part in content)
    if content is None:
        content = body["choices"][0].get("text")
    text = str(content or "").strip()
    if not text or text.lower() in {"none", "null"}:
        raise RuntimeError("model returned empty content; check Qwen thinking mode and JSON output settings")
    return text


def _analysis_prompt(context: dict[str, Any]) -> str:
    return _analysis_prompt_from_compact_context(_compact_analysis_context(context))


def _compact_analysis_context(context: dict[str, Any]) -> dict[str, Any]:
    timeline = [_compact_timeline_item(item) for item in context.get("timeline", [])]
    latest = timeline[-1] if timeline else None
    return {
        "patient_id": context.get("patient_id"),
        "wound_id": context.get("wound_id"),
        "timeline": timeline,
        "latest": latest,
        "measurement_count": context.get("measurement_count", 0),
        "image_count": context.get("image_count", 0),
        "tissue_color_count": sum(1 for item in timeline if item.get("tissue_color_summary")),
    }


def _compact_timeline_item(item: dict[str, Any]) -> dict[str, Any]:
    compact = {
        "image_id": item.get("image_id"),
        "patient_id": item.get("patient_id"),
        "wound_id": item.get("wound_id"),
        "visit_id": item.get("visit_id"),
        "visit_date": item.get("visit_date"),
        "visit_sequence": item.get("visit_sequence"),
        "has_refined_mask": bool(item.get("has_refined_mask")),
        "has_calibration": bool(item.get("has_calibration")),
        "has_measurement": bool(item.get("has_measurement")),
        "measurement": item.get("measurement"),
    }
    tissue_color = _compact_tissue_color_analysis(item.get("tissue_color_analysis"))
    if tissue_color:
        compact["tissue_color_summary"] = tissue_color
    return compact


def _compact_tissue_color_analysis(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    regions = value.get("regions")
    if not isinstance(regions, dict):
        return None

    compact_regions: dict[str, dict[str, Any]] = {}
    for key in ("black", "red", "yellow", "other"):
        region = regions.get(key)
        if not isinstance(region, dict):
            continue
        compact_regions[key] = {
            "label": _TISSUE_COLOR_LABELS.get(key, str(region.get("label") or key)),
            "area_cm2": _round_number(region.get("area_cm2"), 4),
            "ratio": _round_number(region.get("ratio"), 4),
            "percent": _round_number(_safe_float(region.get("ratio")) * 100, 1),
        }

    if not compact_regions:
        return None
    return {
        "method": value.get("method"),
        "wound_area_cm2": _round_number(value.get("wound_area_cm2"), 4),
        "regions": compact_regions,
        "clinical_note": (
            "RYB 创面床颜色分区仅作为图像辅助量化：红色偏修复/肉芽，"
            "黄色偏腐肉/渗出或感染风险，黑色偏坏死/焦痂；需结合临床复核。"
        ),
    }


def _analysis_prompt_from_compact_context(compact_context: dict[str, Any]) -> str:
    return (
        "请根据下面的伤口随访结构化数据，生成中文辅助分析。"
        "重点关注：1) 当前伤口状态；2) 面积、长宽的变化趋势；"
        "3) 如果提供 tissue_color_summary，请必须纳入摘要、风险提示和随访关注点，并按 RYB 创面床颜色分类法解释："
        "红色通常提示血供较好、活性组织/健康肉芽或新生上皮，偏修复增生；"
        "黄色多提示失活组织、纤维蛋白性腐肉、较多渗出物或脓性分泌物，需关注炎症、细菌负荷或感染风险；"
        "黑色多提示坏死组织或干性焦痂，需结合血供评估后判断是否清创。"
        "请结合各颜色面积和比例变化进行辅助描述，单次随访时说明这是当前比例而非趋势；"
        "4) 可能需要临床人员复核的风险信号；5) 下一次随访应关注什么。"
        "如果数据不足，请明确说明不足，不要编造。\n\n"
        "输出要求非常重要：直接输出 JSON 对象，不要输出任何思考过程、解释文字、"
        "Markdown 代码块或前后缀。字段为："
        "summary, trend, risk_flags, care_suggestions, follow_up_focus。"
        "risk_flags、care_suggestions、follow_up_focus 必须是字符串数组。\n\n"
        "JSON 示例结构："
        "{\"summary\":\"...\",\"trend\":\"...\",\"risk_flags\":[\"...\"],"
        "\"care_suggestions\":[\"...\"],\"follow_up_focus\":[\"...\"]}\n\n"
        f"数据：{json.dumps(compact_context, ensure_ascii=False)}"
    )


def _parse_model_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    for candidate in _json_candidates(cleaned):
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return _normalize_analysis(payload)
    raise ModelOutputParseError(_sanitize_unstructured_model_text(cleaned))


def _json_candidates(text: str) -> list[str]:
    """Return likely JSON objects from a model response, longest first."""

    candidates: list[str] = []
    stripped = text.strip()
    if stripped:
        candidates.append(_strip_markdown_fence(stripped))

    for match in re.finditer(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL):
        candidates.append(match.group(1).strip())

    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            _, end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        candidates.append(text[index:index + end])

    unique: dict[str, None] = {}
    for candidate in candidates:
        candidate = candidate.strip()
        if candidate:
            unique[candidate] = None
    return sorted(unique, key=len, reverse=True)


def _strip_markdown_fence(text: str) -> str:
    if not text.startswith("```"):
        return text
    cleaned = text.strip("`").strip()
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].strip()
    return cleaned


def _sanitize_unstructured_model_text(text: str) -> str:
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "").strip()
    if not cleaned or cleaned.lower() in {"none", "null", "undefined", "nan"}:
        return "模型未返回可展示摘要。"
    if re.search(r"thinking process|analyze user input|mental refinement", cleaned, flags=re.IGNORECASE):
        return "模型返回了推理过程而非结构化 JSON，已阻止展示原始推理文本。请重新生成分析。"
    if len(cleaned) > 500:
        return f"{cleaned[:500].rstrip()}..."
    return cleaned or "模型未返回可展示摘要。"


def _fallback_analysis(context: dict[str, Any], reason: str) -> dict[str, Any]:
    timeline = [item for item in context.get("timeline", []) if item.get("measurement")]
    latest = timeline[-1] if timeline else context.get("latest") or {}
    first = timeline[0] if timeline else {}
    latest_m = latest.get("measurement") or {}
    first_m = first.get("measurement") or {}
    summary = "当前数据已完成基础整理，可用于临床人员复核。"
    trend = "可量化随访点不足，暂不能可靠判断变化趋势。"
    risk_flags: list[str] = []
    if latest_m:
        summary = (
            f"最新随访（{latest.get('visit_date') or latest.get('visit_id') or '未记录日期'}）"
            f"伤口面积约 {_format_number(latest_m.get('area_cm2'))} cm²，"
            f"最大长度约 {_format_number(latest_m.get('max_length_cm'))} cm，"
            f"最大宽度约 {_format_number(latest_m.get('max_width_cm'))} cm。"
        )
    if latest_m and first_m and len(timeline) >= 2:
        area_change = _percent_change(first_m.get("area_cm2"), latest_m.get("area_cm2"))
        if area_change is not None:
            trend = f"从首个可测量随访到最新随访，面积变化约 {area_change:+.1f}%。"
            if area_change > 10:
                risk_flags.append("面积较首个测量点增大，建议复核拍摄、标定、mask 和临床情况。")
            elif area_change < -10:
                risk_flags.append("面积较首个测量点下降，提示可能存在改善趋势，但仍需结合创面外观。")
    if not latest_m:
        risk_flags.append("最新图片尚无定量结果，建议先完成标定和测量。")
    tissue_summary = _compact_tissue_color_analysis(latest.get("tissue_color_analysis"))
    if tissue_summary:
        color_sentence = _tissue_color_sentence(tissue_summary)
        summary = f"{summary}{color_sentence}"
        risk_flags.extend(_tissue_color_risk_flags(tissue_summary))
    if not risk_flags:
        risk_flags.append("未从现有结构化数据中发现明确恶化信号。")
    return {
        "status": "fallback",
        "provider": "local",
        "model": "",
        "generated_at": _now(),
        "analysis": _normalize_analysis({
            "summary": summary,
            "trend": trend,
            "risk_flags": risk_flags,
            "care_suggestions": [
                "复核最新图片的标定点、mask 边界和测量结果。",
                "结合 RYB 颜色分区复核创面床组织状态，尤其关注黄色腐肉/渗出和黑色坏死/焦痂区域。",
                "结合渗出、感染征象、疼痛和敷料情况补充临床记录。",
            ],
            "follow_up_focus": [
                "保持同一拍摄距离和标尺位置，减少时序比较误差。",
                "记录黑、红、黄区域比例变化，观察红色修复组织是否增加、黄色或黑色风险区是否下降。",
                "优先比较同一患者、同一伤口、相邻随访的面积和长宽变化。",
            ],
        }),
        "raw_text": "",
        "warning": reason,
        "disclaimer": _disclaimer(),
    }


def _normalize_analysis(payload: dict[str, Any]) -> dict[str, Any]:
    def text_value(value: Any, fallback: str = "") -> str:
        if value is None:
            return fallback
        text = str(value).strip()
        if not text or text.lower() in {"none", "null", "undefined", "nan"}:
            return fallback
        return text

    def list_value(key: str) -> list[str]:
        value = payload.get(key, [])
        if isinstance(value, list):
            return [text for item in value if (text := text_value(item))]
        if text := text_value(value):
            return [text]
        return []

    return {
        "summary": text_value(payload.get("summary"), "暂无摘要。"),
        "trend": text_value(payload.get("trend"), "暂无趋势判断。"),
        "risk_flags": list_value("risk_flags"),
        "care_suggestions": list_value("care_suggestions"),
        "follow_up_focus": list_value("follow_up_focus"),
    }


def _env_bool(name: str, default: Any = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        raw = default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() not in {"0", "false", "no", "off", ""}


def _percent_change(first: Any, latest: Any) -> float | None:
    try:
        first_value = float(first)
        latest_value = float(latest)
    except (TypeError, ValueError):
        return None
    if first_value == 0:
        return None
    return (latest_value - first_value) / first_value * 100


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _round_number(value: Any, digits: int) -> float | None:
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _format_number(value: Any) -> str:
    numeric = _round_number(value, 4)
    if numeric is None:
        return "-"
    return f"{numeric:g}"


def _tissue_color_sentence(summary: dict[str, Any]) -> str:
    regions = summary.get("regions") if isinstance(summary.get("regions"), dict) else {}
    red = regions.get("red", {})
    yellow = regions.get("yellow", {})
    black = regions.get("black", {})
    return (
        " 颜色分区显示："
        f"红色约 {red.get('percent', 0)}%，"
        f"黄色约 {yellow.get('percent', 0)}%，"
        f"黑色约 {black.get('percent', 0)}%。"
    )


def _tissue_color_risk_flags(summary: dict[str, Any]) -> list[str]:
    regions = summary.get("regions") if isinstance(summary.get("regions"), dict) else {}
    flags: list[str] = []
    yellow_percent = _safe_float((regions.get("yellow") or {}).get("percent"))
    black_percent = _safe_float((regions.get("black") or {}).get("percent"))
    if yellow_percent >= 15:
        flags.append("黄色区域占比较高，需复核是否存在腐肉、渗出增加或感染相关风险。")
    if black_percent >= 5:
        flags.append("黑色区域可见，需结合血供评估坏死组织或焦痂情况。")
    return flags


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _disclaimer() -> str:
    return "本结果为 AI 辅助整理，不构成诊断或治疗医嘱，需由临床人员结合现场情况复核。"
