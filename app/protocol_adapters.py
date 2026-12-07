from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable

CacheTokensResolver = Callable[[int], Awaitable[int | None]]


def normalize_proxy_path(path: str) -> str:
    """Strip leading slashes and duplicate 'v1/' prefixes (e.g. '/v1/v1/messages' -> 'messages')."""
    clean = path.lstrip("/")
    while clean.startswith("v1/"):
        clean = clean[3:]
    if clean == "v1":
        return ""
    return clean


def classify_inference_route(subpath: str) -> str:
    """Classify API subpath into chat, completions, responses, responses_compact, messages, count_tokens, or other."""
    norm = normalize_proxy_path(subpath).rstrip("/")
    if norm == "chat/completions":
        return "chat"
    if norm == "completions":
        return "completions"
    if norm == "responses":
        return "responses"
    if norm == "responses/compact":
        return "responses_compact"
    if norm == "messages":
        return "messages"
    if norm == "messages/count_tokens":
        return "count_tokens"
    return "other"


def is_inference_access_path(path: str) -> bool:
    """Return True if path represents an inference generation request (excluding count_tokens/models)."""
    return classify_inference_route(path) in ("chat", "completions", "responses", "responses_compact", "messages")


def _extract_cached_from_usage(u: dict[str, Any]) -> int | None:
    for detail_key in ("prompt_tokens_details", "input_tokens_details"):
        details = u.get(detail_key)
        if isinstance(details, dict):
            for k in ("cached_tokens", "prompt_cache_hit_tokens"):
                val = details.get(k)
                if isinstance(val, int):
                    return val
    for k in ("cached_tokens", "num_cached_tokens", "prompt_cache_hit_tokens", "cache_read_input_tokens"):
        val = u.get(k)
        if isinstance(val, int):
            return val
    return None


def _extract_timings_usage_fallback(timings: Any) -> tuple[int | None, int | None, int | None]:
    """Extract (prompt_total, completion_tokens, cached_tokens) from llama.cpp timings."""
    if not isinstance(timings, dict):
        return None, None, None
    cache_n = timings.get("cache_n")
    prompt_n = timings.get("prompt_n")
    pred_n = timings.get("predicted_n")
    cached = int(cache_n) if isinstance(cache_n, int) else None
    prompt_total = (
        int(cache_n or 0) + int(prompt_n or 0)
        if (isinstance(cache_n, int) or isinstance(prompt_n, int))
        else None
    )
    comp = int(pred_n) if isinstance(pred_n, int) else None
    return prompt_total, comp, cached


def _accumulate_usage_event(obj: dict[str, Any], acc: dict[str, Any]) -> None:
    """Accumulate OpenAI Chat, OpenAI Responses, Anthropic Messages usage, and llama timings."""
    event_type = str(obj.get("type", "") or "")
    u_direct = obj.get("usage") if isinstance(obj.get("usage"), dict) else None
    msg_obj = obj.get("message") if isinstance(obj.get("message"), dict) else None
    u_msg = msg_obj.get("usage") if (msg_obj and isinstance(msg_obj.get("usage"), dict)) else None
    resp_obj = obj.get("response") if isinstance(obj.get("response"), dict) else None
    u_resp = resp_obj.get("usage") if (resp_obj and isinstance(resp_obj.get("usage"), dict)) else None

    for u in (u_direct, u_msg, u_resp):
        if not isinstance(u, dict):
            continue
        is_anthropic = (
            event_type in ("message_start", "message_delta")
            or u_msg is u
            or obj.get("type") == "message"
            or "cache_read_input_tokens" in u
            or "cache_creation_input_tokens" in u
        )
        if not is_anthropic:
            if isinstance(u.get("prompt_tokens"), int):
                acc["prompt_tokens"] = max(acc["prompt_tokens"] or 0, u["prompt_tokens"])
            if isinstance(u.get("completion_tokens"), int):
                acc["completion_tokens"] = max(acc["completion_tokens"] or 0, u["completion_tokens"])

        cached = _extract_cached_from_usage(u)
        if isinstance(cached, int):
            if acc["cached_tokens"] is None:
                acc["cached_tokens"] = cached
            else:
                acc["cached_tokens"] = max(acc["cached_tokens"], cached)

        for dkey in ("completion_tokens_details", "output_tokens_details"):
            det = u.get(dkey)
            if isinstance(det, dict) and isinstance(det.get("reasoning_tokens"), int):
                rt = int(det["reasoning_tokens"])
                acc["reasoning_tokens"] = rt if acc["reasoning_tokens"] is None else max(acc["reasoning_tokens"], rt)

        in_tok = u.get("input_tokens")
        out_tok = u.get("output_tokens")
        if is_anthropic:
            if isinstance(u.get("prompt_tokens"), int) and u["prompt_tokens"] > 0:
                acc["anth_prompt_total"] = max(acc["anth_prompt_total"] or 0, u["prompt_tokens"])
            if isinstance(u.get("cache_read_input_tokens"), int):
                acc["anth_cache_read"] = max(acc["anth_cache_read"] or 0, u["cache_read_input_tokens"])
            if isinstance(u.get("cache_creation_input_tokens"), int):
                acc["anth_cache_create"] = max(acc["anth_cache_create"] or 0, u["cache_creation_input_tokens"])
            if isinstance(in_tok, int):
                # When cache_read_input_tokens > 0 arrives in the same event (e.g. message_delta),
                # in_tok is uncached input and overrides an earlier total from message_start.
                if isinstance(u.get("cache_read_input_tokens"), int) and u["cache_read_input_tokens"] > 0:
                    acc["anth_input"] = in_tok
                    acc["anth_input_is_uncached"] = True
                elif not acc["anth_input_is_uncached"]:
                    acc["anth_input"] = max(acc["anth_input"] or 0, in_tok)
            if isinstance(out_tok, int):
                acc["anth_output"] = max(acc["anth_output"] or 0, out_tok)
        else:
            if isinstance(in_tok, int):
                acc["prompt_tokens"] = max(acc["prompt_tokens"] or 0, in_tok)
            if isinstance(out_tok, int):
                acc["completion_tokens"] = max(acc["completion_tokens"] or 0, out_tok)

    t = obj.get("timings")
    if isinstance(t, dict):
        cache_n = t.get("cache_n")
        prompt_n = t.get("prompt_n")
        if (acc["cached_tokens"] is None or acc["cached_tokens"] == 0) and isinstance(cache_n, int):
            acc["cached_tokens"] = max(acc["cached_tokens"] or 0, cache_n)
        if acc["prompt_tokens"] is None and (isinstance(cache_n, int) or isinstance(prompt_n, int)):
            acc["prompt_tokens"] = int(cache_n or 0) + int(prompt_n or 0)
        if acc["completion_tokens"] is None and isinstance(t.get("predicted_n"), int):
            acc["completion_tokens"] = t["predicted_n"]
        pred_tps = t.get("predicted_per_second")
        if acc["output_tps"] is None and isinstance(pred_tps, (int, float)) and pred_tps > 0:
            acc["output_tps"] = float(pred_tps)
        prompt_tps = t.get("prompt_per_second")
        if acc["prompt_tps"] is None and isinstance(prompt_tps, (int, float)) and prompt_tps > 0:
            acc["prompt_tps"] = float(prompt_tps)


def _new_metrics_acc() -> dict[str, Any]:
    return {
        "prompt_tokens": None,
        "completion_tokens": None,
        "cached_tokens": None,
        "reasoning_tokens": None,
        "output_tps": None,
        "prompt_tps": None,
        "anth_input": None,
        "anth_input_is_uncached": False,
        "anth_prompt_total": None,
        "anth_cache_read": None,
        "anth_cache_create": None,
        "anth_output": None,
    }


def _finalize_accumulated_metrics(acc: dict[str, Any]) -> dict[str, int | float | None]:
    prompt_tokens = acc["prompt_tokens"]
    completion_tokens = acc["completion_tokens"]
    cached_tokens = acc["cached_tokens"]

    if prompt_tokens is None and (
        acc["anth_input"] is not None
        or acc["anth_prompt_total"] is not None
        or acc["anth_cache_read"] is not None
        or acc["anth_cache_create"] is not None
    ):
        anth_sum = int(acc["anth_input"] or 0) + int(acc["anth_cache_read"] or 0) + int(acc["anth_cache_create"] or 0)
        anth_total = acc["anth_prompt_total"]
        if isinstance(anth_total, int) and anth_total >= int(acc["anth_input"] or 0) + int(acc["anth_cache_read"] or 0):
            prompt_tokens = max(anth_total, anth_sum) if not acc["anth_input_is_uncached"] else anth_total
        else:
            prompt_tokens = anth_sum
    if completion_tokens is None and acc["anth_output"] is not None:
        completion_tokens = acc["anth_output"]
    if (cached_tokens is None or cached_tokens == 0) and isinstance(acc["anth_cache_read"], int):
        cached_tokens = acc["anth_cache_read"]

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "reasoning_tokens": acc["reasoning_tokens"],
        "output_tps": acc["output_tps"],
        "prompt_tps": acc["prompt_tps"],
    }


def _extract_embedded_json_objects(text: str, key_name: str) -> list[dict[str, Any]]:
    """Extract balanced JSON object values for '"<key_name>": {...}' even from truncated SSE lines."""
    needle = f'"{key_name}"'
    results: list[dict[str, Any]] = []
    pos = 0
    n = len(text)
    while pos < n:
        idx = text.find(needle, pos)
        if idx < 0:
            break
        cursor = idx + len(needle)
        while cursor < n and text[cursor].isspace():
            cursor += 1
        if cursor >= n or text[cursor] != ":":
            pos = idx + len(needle)
            continue
        cursor += 1
        while cursor < n and text[cursor].isspace():
            cursor += 1
        if cursor >= n or text[cursor] != "{":
            pos = cursor
            continue
        depth = 0
        in_str = False
        esc = False
        end_idx = -1
        for i in range(cursor, n):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end_idx = i + 1
                        break
        if end_idx > cursor:
            try:
                parsed = json.loads(text[cursor:end_idx])
                if isinstance(parsed, dict):
                    results.append(parsed)
            except Exception:
                pass
            pos = end_idx
        else:
            break
    return results


def _accumulate_embedded_usage_from_text(text: str, acc: dict[str, Any], *, anth_hint: bool = False) -> None:
    if '"usage"' in text:
        is_anth = anth_hint or ('"message_start"' in text) or ('"message_delta"' in text) or ('"cache_read_input_tokens"' in text) or ('"cache_creation_input_tokens"' in text)
        for sub in _extract_embedded_json_objects(text, "usage"):
            wrapper: dict[str, Any] = {"usage": sub}
            if is_anth and "type" not in wrapper:
                wrapper["type"] = "message_delta"
            _accumulate_usage_event(wrapper, acc)
    if '"timings"' in text:
        for sub in _extract_embedded_json_objects(text, "timings"):
            _accumulate_usage_event({"timings": sub}, acc)


def _is_token_progress_sse_line(raw_line: bytes) -> bool:
    """Return True for SSE data lines that carry actual generated tokens/tool deltas (excluding echo/usage/done)."""
    stripped = raw_line.strip()
    if not stripped.startswith(b"data:"):
        return False
    payload = stripped[5:].strip()
    if not payload or payload == b"[DONE]":
        return False
    # OpenAI Responses streaming deltas & tool lifecycle items
    if b'.delta"' in payload or b'"response.output_item.added"' in payload or b'"response.output_item.done"' in payload:
        return True
    # Anthropic Messages streaming content blocks
    if b'"content_block_delta"' in payload or b'"content_block_start"' in payload:
        return True
    # OpenAI Chat / Completions streaming choices carrying real output
    if b'"choices"' in payload and b'"choices":[]' not in payload and b'"choices": []' not in payload:
        if any(k in payload for k in (b'"content"', b'"reasoning"', b'"tool_calls"', b'"text"', b'"function_call"')):
            return True
    return False


class StreamMetricsAccumulator:
    """Incrementally extracts token/cache/speed metrics & pure decode span from SSE streams regardless of line size."""

    _MAX_LINE_BYTES = 4 * 1024 * 1024
    _TRUNCATED_KEEP_BYTES = 64 * 1024

    def __init__(self) -> None:
        self._acc = _new_metrics_acc()
        self._line_buf = bytearray()
        self._line_truncated = False
        self._line_anth_hint = False
        self.first_output_at: float | None = None
        self.last_output_at: float | None = None

    def _process_line(self, raw_line: bytes, *, truncated: bool, anth_hint: bool, now: float | None = None) -> None:
        if not truncated and _is_token_progress_sse_line(raw_line):
            ts = now if now is not None else time.monotonic()
            if self.first_output_at is None:
                self.first_output_at = ts
            self.last_output_at = ts
        if b'"usage"' not in raw_line and b'"timings"' not in raw_line:
            return
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not truncated and line.startswith("data:"):
            payload = line[5:].strip()
            if payload and payload != "[DONE]":
                try:
                    obj = json.loads(payload)
                    if isinstance(obj, dict):
                        _accumulate_usage_event(obj, self._acc)
                        return
                except Exception:
                    pass
        _accumulate_embedded_usage_from_text(line, self._acc, anth_hint=anth_hint)

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        now = time.monotonic()
        start = 0
        chunk_len = len(chunk)
        while start < chunk_len:
            nl = chunk.find(b"\n", start)
            if nl < 0:
                rem = chunk[start:]
                if not self._line_anth_hint and (b'"message_start"' in rem or b'"message_delta"' in rem):
                    self._line_anth_hint = True
                self._line_buf.extend(rem)
                if len(self._line_buf) > self._MAX_LINE_BYTES:
                    del self._line_buf[: len(self._line_buf) - self._TRUNCATED_KEEP_BYTES]
                    self._line_truncated = True
                break
            seg = chunk[start:nl]
            if self._line_buf:
                self._line_buf.extend(seg)
                line_bytes = bytes(self._line_buf)
                self._line_buf.clear()
                was_trunc = self._line_truncated
                had_anth = self._line_anth_hint
                self._line_truncated = False
                self._line_anth_hint = False
                self._process_line(line_bytes, truncated=was_trunc, anth_hint=had_anth, now=now)
            else:
                self._process_line(seg, truncated=False, anth_hint=False, now=now)
            start = nl + 1

    def finish(self) -> dict[str, int | float | None]:
        if self._line_buf:
            line_bytes = bytes(self._line_buf)
            self._line_buf.clear()
            was_trunc = self._line_truncated
            had_anth = self._line_anth_hint
            self._line_truncated = False
            self._line_anth_hint = False
            self._process_line(line_bytes, truncated=was_trunc, anth_hint=had_anth)
        return _finalize_accumulated_metrics(self._acc)


def extract_multi_protocol_metrics(head_text: str, tail_text: str = "") -> dict[str, int | float | None]:
    """Extract tokens, cache hits, and generation speeds across OpenAI Chat, Responses, and Anthropic SSE/JSON."""
    acc = _new_metrics_acc()

    combined = tail_text if (not head_text or head_text == tail_text) else f"{head_text}\n{tail_text}"
    stripped_single = (head_text or tail_text).lstrip() if (not tail_text or head_text == tail_text) else head_text.lstrip()
    if stripped_single.startswith("{") and (not tail_text or head_text == tail_text or "data:" not in combined[:512]):
        try:
            obj = json.loads(stripped_single)
            if isinstance(obj, dict):
                _accumulate_usage_event(obj, acc)
                return _finalize_accumulated_metrics(acc)
        except Exception:
            pass

    for line in combined.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except Exception:
            continue
        if isinstance(obj, dict):
            _accumulate_usage_event(obj, acc)

    res = _finalize_accumulated_metrics(acc)
    if res["prompt_tokens"] is None and res["completion_tokens"] is None and ('"usage"' in combined or '"timings"' in combined):
        _accumulate_embedded_usage_from_text(combined, acc)
        res = _finalize_accumulated_metrics(acc)
    return res


def _estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    return max(1, int(math.ceil(ascii_chars / 3.8 + non_ascii * 1.1)))


def _clamp_max_tokens_by_context(val: int, max_context_size: int | None) -> int:
    if isinstance(max_context_size, int) and max_context_size > 0 and val >= max_context_size:
        return max(1024, max_context_size // 2)
    return val


DEFAULT_SAFE_MAX_OUTPUT_TOKENS = 32768


def _default_safe_max_output_tokens(max_context_size: int | None) -> int:
    return _clamp_max_tokens_by_context(DEFAULT_SAFE_MAX_OUTPUT_TOKENS, max_context_size)


def _extract_document_text(blk: dict[str, Any]) -> str:
    """Extract readable text from an Anthropic document block when possible."""
    src = blk.get("source")
    if not isinstance(src, dict):
        return str(blk.get("text") or "")
    stype = str(src.get("type") or "")
    if stype == "text":
        return str(src.get("data") or src.get("text") or "")
    if stype == "content":
        return _stringify_content_blocks(src.get("content"))
    if stype == "base64":
        media = str(src.get("media_type") or "").lower()
        data = str(src.get("data") or "")
        if data and (media.startswith("text/") or media in ("application/json", "application/xml")):
            try:
                return base64.b64decode(data).decode("utf-8", errors="replace")
            except Exception:
                return ""
        title = str(blk.get("title") or "").strip()
        return f"[document: {title or media or 'binary'}]"
    if stype == "url" and src.get("url"):
        return f"[document url: {src['url']}]"
    return ""


def _stringify_content_blocks(blocks: Any) -> str:
    if isinstance(blocks, str):
        return blocks
    if not isinstance(blocks, list):
        return "" if blocks is None else json.dumps(blocks, ensure_ascii=False)
    parts: list[str] = []
    for item in blocks:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            btype = item.get("type", "")
            if btype in ("text", "input_text", "output_text"):
                parts.append(str(item.get("text", "")))
            elif btype == "thinking":
                parts.append(str(item.get("thinking", "")))
            elif btype == "document":
                doc_txt = _extract_document_text(item)
                if doc_txt:
                    parts.append(doc_txt)
            elif btype == "image":
                parts.append("[image]")
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
    return "\n".join(p for p in parts if p)


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return _stringify_content_blocks(content)
    return ""


def _normalize_chat_system_and_developer_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge leading system/developer prompts into a single leading system message and map later ones to user."""
    if not messages:
        return messages
    instruction_roles = {"system", "developer"}
    leading = 0
    while leading < len(messages) and str(messages[leading].get("role") or "").lower() in instruction_roles:
        leading += 1

    out: list[dict[str, Any]] = []
    if leading == 1:
        m0 = dict(messages[0])
        if str(m0.get("role") or "").lower() == "developer":
            m0["role"] = "system"
        out.append(m0)
    elif leading > 1:
        merged_texts = []
        for m in messages[:leading]:
            txt = _message_content_to_text(m.get("content")).strip()
            if txt:
                merged_texts.append(txt)
        if merged_texts:
            out.append({"role": "system", "content": "\n\n".join(merged_texts)})

    for m in messages[leading:]:
        mc = dict(m)
        if str(mc.get("role") or "").lower() in instruction_roles:
            mc["role"] = "user"
        out.append(mc)
    return out


def _normalize_chat_tool_pairing(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure every assistant tool_calls message is immediately followed by its answered role=tool replies."""
    replies: dict[str, dict[str, Any]] = {}
    for m in messages:
        if m.get("role") == "tool" and m.get("tool_call_id"):
            replies[str(m["tool_call_id"])] = m

    out: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "tool":
            if not m.get("tool_call_id"):
                out.append(m)
            continue
        tcs = m.get("tool_calls")
        if role == "assistant" and isinstance(tcs, list) and tcs:
            kept: list[dict[str, Any]] = []
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                tc_id = str(tc.get("id") or "")
                if tc_id and tc_id in replies:
                    kept.append(tc)
            if not kept:
                content_txt = _message_content_to_text(m.get("content")).strip()
                if not content_txt:
                    continue
                mc = dict(m)
                mc.pop("tool_calls", None)
                out.append(mc)
                continue
            mc = dict(m)
            mc["tool_calls"] = kept
            out.append(mc)
            for tc in kept:
                reply = replies[str(tc["id"])]
                out.append(reply)
            extra_imgs: list[dict[str, Any]] = []
            for tc in kept:
                reply = replies[str(tc["id"])]
                imgs = reply.pop("_media_parts", None)
                if isinstance(imgs, list) and imgs:
                    extra_imgs.extend(imgs)
            if extra_imgs:
                out.append({"role": "user", "content": extra_imgs})
        else:
            out.append(m)
    return out


def _normalize_reasoning_effort_for_qwen(effort: str) -> str:
    low = effort.strip().lower()
    if low == "medium":
        return "high"
    if low == "minimal":
        return "low"
    if low in ("off", "none"):
        return "none"
    if low == "max":
        return "xhigh"
    if low in ("low", "high", "xhigh"):
        return low
    return effort


def _format_reasoning_effort_label(raw_effort: str) -> str:
    raw = raw_effort.strip().lower()
    if not raw:
        return ""
    mapped = _normalize_reasoning_effort_for_qwen(raw).strip().lower()
    if mapped != raw:
        return f"{raw}→{mapped}"
    return raw


def _format_thinking_budget_label(budget: int) -> str:
    if budget <= 0:
        return "on"
    if budget >= 1024:
        if budget % 1024 == 0:
            return f"{budget // 1024}k"
        return f"{budget / 1024:.1f}k"
    return str(budget)


def extract_request_reasoning_effort(req_obj: dict[str, Any], *, route: str = "other") -> str:
    """Extract normalized reasoning/thinking depth label across Chat, Responses, and Anthropic Messages."""
    if not isinstance(req_obj, dict):
        return ""
    if route == "responses":
        r = req_obj.get("reasoning")
        if isinstance(r, dict) and r.get("effort"):
            return _format_reasoning_effort_label(str(r["effort"]))
        raw_eff = req_obj.get("reasoning_effort")
        if isinstance(raw_eff, str) and raw_eff.strip():
            return _format_reasoning_effort_label(raw_eff)
        return ""

    if route == "messages":
        th = req_obj.get("thinking")
        if isinstance(th, dict):
            ttype = str(th.get("type") or "").strip().lower()
            if ttype == "disabled":
                return "off"
            if ttype == "enabled":
                budget = th.get("budget_tokens")
                return _format_thinking_budget_label(budget) if isinstance(budget, int) else "on"
            if ttype == "adaptive":
                return "adaptive"
        out_cfg = req_obj.get("output_config")
        if isinstance(out_cfg, dict) and out_cfg.get("effort"):
            return str(out_cfg["effort"]).strip().lower()
        return ""

    raw_eff = req_obj.get("reasoning_effort")
    if isinstance(raw_eff, str) and raw_eff.strip():
        return _format_reasoning_effort_label(raw_eff)
    r = req_obj.get("reasoning")
    if isinstance(r, dict) and r.get("effort"):
        return _format_reasoning_effort_label(str(r["effort"]))
    ctk = req_obj.get("chat_template_kwargs")
    if isinstance(ctk, dict) and "enable_thinking" in ctk:
        return "on" if ctk["enable_thinking"] else "off"
    return ""


_REASONING_EFFORT_BYTES_RE = re.compile(rb'"(?:reasoning_effort|effort)"\s*:\s*"([A-Za-z0-9_-]{1,20})"')
_ENABLE_THINKING_BYTES_RE = re.compile(rb'"enable_thinking"\s*:\s*(true|false)')


def extract_fast_reasoning_effort_bytes(body: bytes) -> str:
    """Lightweight regex extraction of reasoning effort for large fast-path payloads."""
    if not body:
        return ""
    m = _REASONING_EFFORT_BYTES_RE.search(body)
    if m:
        return _format_reasoning_effort_label(m.group(1).decode("utf-8", errors="ignore"))
    m2 = _ENABLE_THINKING_BYTES_RE.search(body)
    if m2:
        return "on" if m2.group(1) == b"true" else "off"
    return ""


RESPONSES_ECHO_BYPASS_THRESHOLD_BYTES = 16 * 1024


def should_bypass_responses_echo_obj(obj: dict[str, Any]) -> bool:
    """Return True when parsed /v1/responses dict carries >=16KB tools/instructions that vllm-rs echoes 3x."""
    if not isinstance(obj, dict) or obj.get("previous_response_id"):
        return False
    echo_bytes = 0
    inst = obj.get("instructions")
    if isinstance(inst, str) and inst:
        echo_bytes += len(inst.encode("utf-8", errors="ignore"))
    tools = obj.get("tools")
    if isinstance(tools, list) and tools:
        echo_bytes += len(json.dumps(tools, ensure_ascii=False, separators=(",", ":")).encode("utf-8", errors="ignore"))
    if echo_bytes < RESPONSES_ECHO_BYPASS_THRESHOLD_BYTES and isinstance(obj.get("input"), list):
        for item in obj["input"]:
            if isinstance(item, dict) and item.get("type") == "additional_tools" and isinstance(item.get("tools"), list):
                echo_bytes += len(
                    json.dumps(item["tools"], ensure_ascii=False, separators=(",", ":")).encode("utf-8", errors="ignore")
                )
                if echo_bytes >= RESPONSES_ECHO_BYPASS_THRESHOLD_BYTES:
                    break
    return echo_bytes >= RESPONSES_ECHO_BYPASS_THRESHOLD_BYTES


def should_bypass_responses_echo_via_chat(raw_body: bytes) -> bool:
    """Return True when /v1/responses carries >=16KB tools/instructions that vllm-rs echoes 3x over SSE."""
    if not raw_body or len(raw_body) < RESPONSES_ECHO_BYPASS_THRESHOLD_BYTES:
        return False
    if b'"tools"' not in raw_body and b'"instructions"' not in raw_body and b'"additional_tools"' not in raw_body:
        return False
    try:
        obj = json.loads(raw_body)
    except Exception:
        return False
    return should_bypass_responses_echo_obj(obj) if isinstance(obj, dict) else False


_LLAMA_UNSUPPORTED_CHAT_KEYS = (
    "service_tier",
    "store",
    "metadata",
    "prompt_cache_key",
    "prompt_cache_retention",
    "safety_identifier",
    "prediction",
    "web_search_options",
    "audio",
    "modalities",
)


def _needs_chat_message_tool_or_reasoning_fix(msgs: list[Any]) -> bool:
    declared_call_ids: set[str] = set()
    replied_call_ids: set[str] = set()
    for m in msgs:
        if not isinstance(m, dict):
            return True
        role = m.get("role")
        cval = m.get("content")
        if isinstance(cval, list):
            for p in cval:
                if isinstance(p, dict) and str(p.get("type") or "") not in ("text", "image_url", "video_url", "audio_url", "image", "video", "audio"):
                    return True
        if role == "function":
            return True
        if role == "assistant":
            if isinstance(m.get("function_call"), dict) and not m.get("tool_calls"):
                return True
            if isinstance(m.get("reasoning"), str) and not m.get("reasoning_content"):
                return True
            tcs = m.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                for tc in tcs:
                    if not isinstance(tc, dict):
                        return True
                    tc_id = str(tc.get("id") or "")
                    if tc_id:
                        declared_call_ids.add(tc_id)
                    fn = tc.get("function")
                    if not isinstance(fn, dict):
                        return True
                    args = fn.get("arguments")
                    if isinstance(args, dict) or args is None or args == "":
                        return True
                    if isinstance(args, str):
                        try:
                            json.loads(args)
                        except Exception:
                            return True
        elif role == "tool":
            cid = str(m.get("tool_call_id") or "")
            if cid:
                replied_call_ids.add(cid)
    return declared_call_ids != replied_call_ids


def _normalize_chat_content_parts_for_qwen(content: Any) -> tuple[Any, bool]:
    """Convert non-Chat content part types (input_text/output_text/refusal/input_image/document) safely."""
    if not isinstance(content, list):
        return content, False
    out_parts: list[Any] = []
    mutated = False
    for part in content:
        if isinstance(part, str):
            out_parts.append({"type": "text", "text": part})
            mutated = True
            continue
        if not isinstance(part, dict):
            continue
        ptype = str(part.get("type") or "").strip().lower()
        if ptype in ("text", "image_url", "video_url", "audio_url", "image", "video", "audio"):
            out_parts.append(part)
        elif ptype in ("input_text", "output_text", "summary_text", "reasoning_text"):
            out_parts.append({"type": "text", "text": str(part.get("text") or "")})
            mutated = True
        elif ptype == "refusal":
            out_parts.append({"type": "text", "text": str(part.get("refusal") or part.get("text") or "")})
            mutated = True
        elif ptype == "input_image":
            img_u = part.get("image_url")
            if isinstance(img_u, str) and img_u:
                out_parts.append({"type": "image_url", "image_url": {"url": img_u}})
            elif isinstance(img_u, dict) and img_u.get("url"):
                out_parts.append({"type": "image_url", "image_url": img_u})
            mutated = True
        elif ptype in ("document", "file", "input_file"):
            dtxt = _extract_document_text(part) or str(part.get("filename") or "")
            if dtxt:
                out_parts.append({"type": "text", "text": dtxt})
            mutated = True
        else:
            out_parts.append({"type": "text", "text": json.dumps(part, ensure_ascii=False)})
            mutated = True
    return out_parts if mutated else content, mutated


def _repair_chat_messages_history(msgs: list[Any]) -> list[dict[str, Any]]:
    repaired: list[dict[str, Any]] = []
    need_pairing = False
    legacy_fn_call_ids: dict[str, str] = {}
    for m in msgs:
        if not isinstance(m, dict):
            continue
        mc = dict(m)
        if isinstance(mc.get("content"), list):
            norm_c, c_mut = _normalize_chat_content_parts_for_qwen(mc["content"])
            if c_mut:
                mc["content"] = norm_c
        role = mc.get("role")
        if role == "function":
            fn_name = str(mc.pop("name", "") or "fn")
            mc["role"] = "tool"
            mc["tool_call_id"] = str(mc.get("tool_call_id") or legacy_fn_call_ids.get(fn_name) or f"call_legacy_{fn_name}")
            if mc.get("content") is None:
                mc["content"] = ""
            need_pairing = True
            repaired.append(mc)
            continue
        if role == "assistant":
            if isinstance(mc.get("reasoning"), str) and not mc.get("reasoning_content"):
                mc["reasoning_content"] = mc["reasoning"]
            legacy_fc = mc.get("function_call")
            if isinstance(legacy_fc, dict) and not mc.get("tool_calls"):
                mc.pop("function_call", None)
                fname = str(legacy_fc.get("name") or "")
                call_id = f"call_legacy_{len(legacy_fn_call_ids)}_{fname or 'fn'}"
                if fname:
                    legacy_fn_call_ids[fname] = call_id
                mc["tool_calls"] = [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": fname, "arguments": legacy_fc.get("arguments") or "{}"},
                    }
                ]
            tcs = mc.get("tool_calls")
            if isinstance(tcs, list):
                valid_tcs: list[dict[str, Any]] = []
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    tc_copy = dict(tc)
                    fn = tc_copy.get("function")
                    if not isinstance(fn, dict):
                        continue
                    fn_copy = dict(fn)
                    raw_args = fn_copy.get("arguments")
                    if isinstance(raw_args, dict):
                        fn_copy["arguments"] = json.dumps(raw_args, ensure_ascii=False)
                    elif raw_args is None or raw_args == "":
                        fn_copy["arguments"] = "{}"
                    elif isinstance(raw_args, str):
                        try:
                            json.loads(raw_args)
                        except Exception:
                            need_pairing = True
                            continue
                    else:
                        fn_copy["arguments"] = json.dumps(raw_args, ensure_ascii=False)
                    tc_copy["function"] = fn_copy
                    valid_tcs.append(tc_copy)
                if valid_tcs:
                    mc["tool_calls"] = valid_tcs
                else:
                    mc.pop("tool_calls", None)
                    need_pairing = True
            if mc.get("tool_calls"):
                need_pairing = True
        elif role == "tool":
            need_pairing = True
        repaired.append(mc)
    if need_pairing:
        repaired = _normalize_chat_tool_pairing(repaired)
    return repaired


def _reconcile_qwen_thinking_fields(
    out: dict[str, Any],
    *,
    engine: str | None = None,
    explicit_raw_effort: str = "",
) -> bool:
    """Ensure reasoning_effort and chat_template_kwargs.enable_thinking never conflict in Qwen4 Jinja."""
    mutated = False
    raw_eff = explicit_raw_effort
    if not raw_eff and isinstance(out.get("reasoning_effort"), str):
        raw_eff = out["reasoning_effort"]
    if not raw_eff and isinstance(out.get("reasoning"), dict) and out["reasoning"].get("effort"):
        raw_eff = str(out["reasoning"]["effort"])

    norm_eff = ""
    if raw_eff.strip():
        norm_eff = _normalize_reasoning_effort_for_qwen(raw_eff).strip().lower()
        if norm_eff not in ("none", "low", "high", "xhigh"):
            norm_eff = "high"
        if isinstance(out.get("reasoning_effort"), str) and out["reasoning_effort"] != norm_eff:
            out["reasoning_effort"] = norm_eff
            mutated = True

    ctk = out.get("chat_template_kwargs")
    ctk_copy = dict(ctk) if isinstance(ctk, dict) else None
    et = (
        ctk_copy.get("enable_thinking")
        if (ctk_copy is not None and isinstance(ctk_copy.get("enable_thinking"), bool))
        else None
    )
    disable_thinking = (
        (et is False)
        or (et is None and norm_eff == "none")
        or (et is True and norm_eff == "none" and raw_eff.strip().lower() in ("none", "off"))
    )
    if disable_thinking:
        new_ctk = dict(ctk_copy or {})
        if new_ctk.get("enable_thinking") is not False:
            new_ctk["enable_thinking"] = False
            out["chat_template_kwargs"] = new_ctk
            mutated = True
        if engine == "llama_cpp_gguf":
            if "reasoning_effort" in out:
                out.pop("reasoning_effort", None)
                mutated = True
        elif "reasoning_effort" in out and out["reasoning_effort"] != "none":
            out["reasoning_effort"] = "none"
            mutated = True
    elif et is True:
        if norm_eff == "none":
            out["reasoning_effort"] = "low"
            mutated = True
    elif engine == "llama_cpp_gguf" and norm_eff in ("low", "high", "xhigh"):
        new_ctk = dict(ctk_copy or {})
        new_ctk["enable_thinking"] = True
        out["chat_template_kwargs"] = new_ctk
        mutated = True
    return mutated


def normalize_chat_request_for_upstream(
    req_obj: dict[str, Any],
    *,
    engine: str | None = None,
    max_context_size: int | None = None,
) -> tuple[dict[str, Any], bool]:
    """Normalize OpenAI /v1/chat/completions payload for llama.cpp / vLLM compatibility."""
    out = dict(req_obj)
    mutated = False

    msgs = out.get("messages")
    if isinstance(msgs, list) and msgs:
        working_msgs: list[Any] = msgs
        if _needs_chat_message_tool_or_reasoning_fix(working_msgs):
            working_msgs = _repair_chat_messages_history(working_msgs)
            out["messages"] = working_msgs
            mutated = True

        if engine == "llama_cpp_gguf" and working_msgs:
            has_dev = any(isinstance(m, dict) and str(m.get("role") or "").lower() == "developer" for m in working_msgs)
            sys_indices = [
                i for i, m in enumerate(working_msgs)
                if isinstance(m, dict) and str(m.get("role") or "").lower() in ("system", "developer")
            ]
            needs_sys_norm = has_dev or len(sys_indices) > 1 or (len(sys_indices) == 1 and sys_indices[0] != 0)
            if needs_sys_norm:
                out["messages"] = _normalize_chat_system_and_developer_messages(
                    [m for m in working_msgs if isinstance(m, dict)]
                )
                mutated = True

    if engine == "llama_cpp_gguf":
        if isinstance(out.get("max_completion_tokens"), int) and not isinstance(out.get("max_tokens"), int):
            out["max_tokens"] = out["max_completion_tokens"]
            mutated = True
        for k in _LLAMA_UNSUPPORTED_CHAT_KEYS:
            if k in out:
                out.pop(k, None)
                mutated = True

    if isinstance(out.get("max_tokens"), int):
        clamped = _clamp_max_tokens_by_context(out["max_tokens"], max_context_size)
        if clamped != out["max_tokens"]:
            out["max_tokens"] = clamped
            mutated = True
    if isinstance(out.get("max_completion_tokens"), int):
        clamped = _clamp_max_tokens_by_context(out["max_completion_tokens"], max_context_size)
        if clamped != out["max_completion_tokens"]:
            out["max_completion_tokens"] = clamped
            mutated = True

    if _reconcile_qwen_thinking_fields(out, engine=engine):
        mutated = True

    return out, mutated


def normalize_completions_request_for_upstream(
    req_obj: dict[str, Any],
    *,
    engine: str | None = None,
    max_context_size: int | None = None,
) -> tuple[dict[str, Any], bool]:
    """Normalize legacy OpenAI /v1/completions payload for vLLM / llama.cpp compatibility."""
    out = dict(req_obj)
    mutated = False
    raw_mt = out.get("max_tokens")
    if isinstance(raw_mt, int) and raw_mt > 0:
        clamped = _clamp_max_tokens_by_context(raw_mt, max_context_size)
        if clamped != raw_mt:
            out["max_tokens"] = clamped
            mutated = True
    else:
        out["max_tokens"] = min(4096, _default_safe_max_output_tokens(max_context_size))
        mutated = True
    if engine == "llama_cpp_gguf":
        for k in _LLAMA_UNSUPPORTED_CHAT_KEYS:
            if k in out:
                out.pop(k, None)
                mutated = True
    return out, mutated


def estimate_anthropic_input_tokens(req_obj: dict[str, Any]) -> int:
    """Estimate input_tokens locally for /v1/messages/count_tokens fallback or offline mode."""
    total = 0
    sys_val = req_obj.get("system")
    if sys_val:
        total += _estimate_text_tokens(_stringify_content_blocks(sys_val)) + 4
    messages = req_obj.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            total += 4
            content = msg.get("content")
            if isinstance(content, str):
                total += _estimate_text_tokens(content)
            elif isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict):
                        total += _estimate_text_tokens(str(blk))
                        continue
                    btype = blk.get("type", "")
                    if btype in ("text", "thinking"):
                        total += _estimate_text_tokens(str(blk.get("text") or blk.get("thinking") or ""))
                    elif btype == "document":
                        total += _estimate_text_tokens(_extract_document_text(blk))
                    elif btype == "image":
                        total += 768
                    elif btype == "tool_use":
                        total += _estimate_text_tokens(str(blk.get("name", ""))) + _estimate_text_tokens(
                            json.dumps(blk.get("input", {}), ensure_ascii=False)
                        ) + 8
                    elif btype == "tool_result":
                        total += _estimate_text_tokens(_stringify_content_blocks(blk.get("content"))) + 8
                    else:
                        total += _estimate_text_tokens(json.dumps(blk, ensure_ascii=False))
    tools = req_obj.get("tools")
    if isinstance(tools, list) and tools:
        total += _estimate_text_tokens(json.dumps(tools, ensure_ascii=False)) + 12
    return max(1, total)


_ANTHROPIC_BUILTIN_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "bash": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to run."},
            "restart": {"type": "boolean"},
        },
    },
    "str_replace_based_edit_tool": {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "path": {"type": "string"},
            "file_text": {"type": "string"},
            "old_str": {"type": "string"},
            "new_str": {"type": "string"},
            "view_range": {"type": "array", "items": {"type": "integer"}},
        },
        "required": ["command", "path"],
    },
    "str_replace_editor": {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "path": {"type": "string"},
            "file_text": {"type": "string"},
            "old_str": {"type": "string"},
            "new_str": {"type": "string"},
        },
        "required": ["command", "path"],
    },
}


def _is_anthropic_server_tool(tool: dict[str, Any]) -> bool:
    ttype = str(tool.get("type") or "").strip().lower()
    return ttype.startswith(("web_search", "code_execution", "mcp"))


def _ensure_anthropic_tool_schema(tool: dict[str, Any]) -> dict[str, Any] | None:
    if _is_anthropic_server_tool(tool):
        return None
    name = str(tool.get("name") or "").strip()
    if not name:
        return None
    ttype = str(tool.get("type") or "").strip().lower()
    schema = tool.get("input_schema")
    if isinstance(schema, dict):
        eff_schema = schema
    elif ttype.startswith("bash") or name == "bash":
        eff_schema = copy.deepcopy(_ANTHROPIC_BUILTIN_TOOL_SCHEMAS["bash"])
    elif "edit" in ttype or "editor" in name:
        eff_schema = copy.deepcopy(_ANTHROPIC_BUILTIN_TOOL_SCHEMAS["str_replace_based_edit_tool"])
    else:
        eff_schema = {"type": "object", "properties": {}}
    clean: dict[str, Any] = {"name": name, "input_schema": eff_schema}
    if tool.get("description"):
        clean["description"] = str(tool["description"])
    if isinstance(tool.get("cache_control"), dict):
        clean["cache_control"] = tool["cache_control"]
    return clean


_ANTHROPIC_ADAPTIVE_EFFORT_BUDGETS: dict[str, int] = {
    "low": 2048,
    "minimal": 2048,
    "medium": 8192,
    "high": 16384,
    "xhigh": 32768,
    "max": 32768,
}
_ANTHROPIC_STRIP_TOP_KEYS = ("output_config", "context_management", "betas", "service_tier")


def _normalize_anthropic_cache_control_block(blk: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    cc = blk.get("cache_control")
    if isinstance(cc, dict) and cc != {"type": "ephemeral"}:
        bc = dict(blk)
        bc["cache_control"] = {"type": "ephemeral"}
        return bc, True
    return blk, False


def _clean_anthropic_message_blocks(blocks: list[Any]) -> tuple[list[Any], bool]:
    cleaned: list[Any] = []
    mutated = False
    for blk in blocks:
        if not isinstance(blk, dict):
            cleaned.append(blk)
            continue
        btype = str(blk.get("type") or "").strip().lower()
        if btype == "redacted_thinking":
            mutated = True
            continue
        if btype == "text" and not str(blk.get("text") or ""):
            mutated = True
            continue
        norm_blk, blk_mut = _normalize_anthropic_cache_control_block(blk)
        if blk_mut:
            mutated = True
        cleaned.append(norm_blk)
    if mutated and not cleaned and blocks:
        cleaned = [{"type": "text", "text": "..."}]
    return cleaned, mutated


def normalize_anthropic_request_for_upstream(
    req_obj: dict[str, Any], *, max_context_size: int | None = None
) -> tuple[dict[str, Any], bool]:
    """Normalize Anthropic /v1/messages payload before forwarding natively (e.g. vllm-rs)."""
    out = dict(req_obj)
    mutated = False

    out_cfg = out.get("output_config")
    cfg_effort = (
        str(out_cfg.get("effort") or "").strip().lower()
        if isinstance(out_cfg, dict) and out_cfg.get("effort")
        else ""
    )

    thinking = out.get("thinking")
    if isinstance(thinking, dict):
        t_copy = dict(thinking)
        t_type = str(t_copy.get("type") or "").lower()
        if t_type == "adaptive":
            budget = _ANTHROPIC_ADAPTIVE_EFFORT_BUDGETS.get(cfg_effort, 16384)
            t_copy = {"type": "enabled", "budget_tokens": budget}
            t_type = "enabled"
            out["thinking"] = t_copy
            mutated = True

        if t_type == "enabled":
            raw_budget = t_copy.get("budget_tokens")
            budget = max(1024, int(raw_budget) if isinstance(raw_budget, int) else 1024)
            cur_max = out.get("max_tokens")
            target_max = int(cur_max) if isinstance(cur_max, int) and cur_max > 0 else budget + 1024
            if isinstance(max_context_size, int) and max_context_size > 0 and target_max >= max_context_size:
                target_max = max(1280, max_context_size // 2)
            if target_max <= budget:
                bumped_max = budget + 1024
                if isinstance(max_context_size, int) and max_context_size > 0 and bumped_max >= max_context_size:
                    target_max = max(1280, max_context_size // 2)
                    budget = max(1024, target_max - 256)
                else:
                    target_max = bumped_max
            if t_copy.get("budget_tokens") != budget:
                t_copy["budget_tokens"] = budget
                out["thinking"] = t_copy
                mutated = True
            if out.get("max_tokens") != target_max:
                out["max_tokens"] = target_max
                mutated = True
    elif isinstance(out.get("max_tokens"), int) and out["max_tokens"] > 0:
        clamped = _clamp_max_tokens_by_context(out["max_tokens"], max_context_size)
        if clamped != out["max_tokens"]:
            out["max_tokens"] = clamped
            mutated = True
    else:
        out["max_tokens"] = _default_safe_max_output_tokens(max_context_size)
        mutated = True

    for skey in _ANTHROPIC_STRIP_TOP_KEYS:
        if skey in out:
            out.pop(skey, None)
            mutated = True

    sys_val = out.get("system")
    if isinstance(sys_val, list):
        clean_sys, sys_mut = _clean_anthropic_message_blocks(sys_val)
        if sys_mut:
            out["system"] = clean_sys
            mutated = True

    msgs = out.get("messages")
    if isinstance(msgs, list):
        new_msgs: list[Any] | None = None
        for idx, m in enumerate(msgs):
            if isinstance(m, dict) and isinstance(m.get("content"), list):
                clean_c, c_mut = _clean_anthropic_message_blocks(m["content"])
                if c_mut:
                    if new_msgs is None:
                        new_msgs = list(msgs[:idx])
                    mc = dict(m)
                    mc["content"] = clean_c
                    new_msgs.append(mc)
                    mutated = True
                    continue
            if new_msgs is not None:
                new_msgs.append(m)
        if new_msgs is not None:
            out["messages"] = new_msgs

    tools = out.get("tools")
    if isinstance(tools, list):
        clean_tools: list[dict[str, Any]] = []
        declared_names: set[str] = set()
        for raw_t in tools:
            if not isinstance(raw_t, dict):
                mutated = True
                continue
            fixed_t = _ensure_anthropic_tool_schema(raw_t)
            if fixed_t is None:
                mutated = True
                continue
            if fixed_t != raw_t:
                mutated = True
            fixed_t, cc_mut = _normalize_anthropic_cache_control_block(fixed_t)
            if cc_mut:
                mutated = True
            clean_tools.append(fixed_t)
            declared_names.add(str(fixed_t["name"]))
        if len(clean_tools) != len(tools):
            mutated = True
        if clean_tools:
            out["tools"] = clean_tools
            tc = out.get("tool_choice")
            if isinstance(tc, dict) and tc.get("type") == "tool" and tc.get("name") not in declared_names:
                out.pop("tool_choice", None)
                mutated = True
        else:
            out.pop("tools", None)
            if "tool_choice" in out:
                out.pop("tool_choice", None)
            mutated = True

    return out, mutated


def _anthropic_block_to_openai_part(blk: dict[str, Any]) -> dict[str, Any] | None:
    btype = blk.get("type", "")
    if btype == "text":
        return {"type": "text", "text": str(blk.get("text", ""))}
    if btype == "document":
        doc_txt = _extract_document_text(blk)
        if doc_txt:
            return {"type": "text", "text": doc_txt}
        return None
    if btype == "image":
        src = blk.get("source")
        if isinstance(src, dict):
            stype = src.get("type")
            if stype == "base64":
                media = str(src.get("media_type") or "image/png")
                data = str(src.get("data") or "")
                return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}
            if stype == "url" and src.get("url"):
                return {"type": "image_url", "image_url": {"url": str(src["url"])}}
    return None


def _split_tool_result_content(content: Any) -> tuple[str, list[dict[str, Any]]]:
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        return ("" if content is None else json.dumps(content, ensure_ascii=False)), []
    texts: list[str] = []
    images: list[dict[str, Any]] = []
    for blk in content:
        if isinstance(blk, str):
            if blk:
                texts.append(blk)
            continue
        if not isinstance(blk, dict):
            continue
        btype = str(blk.get("type") or "")
        if btype in ("text", "input_text", "output_text"):
            txt = str(blk.get("text", ""))
            if txt:
                texts.append(txt)
        elif btype == "image":
            part = _anthropic_block_to_openai_part(blk)
            if part is not None:
                texts.append("[Tool output image attached below]")
                images.append(part)
        elif btype == "document":
            dtxt = _extract_document_text(blk)
            if dtxt:
                texts.append(dtxt)
        else:
            texts.append(json.dumps(blk, ensure_ascii=False))
    return "\n".join(texts), images


def anthropic_to_chat_request(
    req_obj: dict[str, Any],
    target_model: str,
    *,
    inject_stream_usage: bool = True,
    max_context_size: int | None = None,
) -> dict[str, Any]:
    """Translate Anthropic /v1/messages payload to OpenAI /v1/chat/completions payload."""
    chat_messages: list[dict[str, Any]] = []

    sys_val = req_obj.get("system")
    if sys_val:
        sys_txt = _stringify_content_blocks(sys_val)
        if sys_txt:
            chat_messages.append({"role": "system", "content": sys_txt})

    for msg in req_obj.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str):
            chat_messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            chat_messages.append({"role": role, "content": _stringify_content_blocks(content)})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    text_parts.append(str(blk))
                    continue
                btype = blk.get("type", "")
                if btype == "text":
                    text_parts.append(str(blk.get("text", "")))
                elif btype == "thinking":
                    t = str(blk.get("thinking", ""))
                    if t:
                        thinking_parts.append(t)
                elif btype == "redacted_thinking":
                    continue
                elif btype == "tool_use":
                    tc_id = str(blk.get("id") or f"call_{secrets.token_hex(6)}")
                    name = str(blk.get("name") or "")
                    args = blk.get("input", {})
                    if args is None:
                        args_str = "{}"
                    elif isinstance(args, str):
                        args_str = args or "{}"
                    else:
                        args_str = json.dumps(args, ensure_ascii=False)
                    tool_calls.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {"name": name, "arguments": args_str},
                        }
                    )
            out_msg: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) if text_parts else None}
            if thinking_parts:
                out_msg["reasoning_content"] = "\n".join(thinking_parts)
            if tool_calls:
                out_msg["tool_calls"] = tool_calls
            elif out_msg["content"] is None:
                out_msg["content"] = ""
            chat_messages.append(out_msg)
        else:
            tool_msgs: list[dict[str, Any]] = []
            user_parts: list[dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    user_parts.append({"type": "text", "text": str(blk)})
                    continue
                btype = blk.get("type", "")
                if btype == "tool_result":
                    tc_id = str(blk.get("tool_use_id") or "")
                    tr_text, tr_images = _split_tool_result_content(blk.get("content"))
                    tmsg: dict[str, Any] = {"role": "tool", "tool_call_id": tc_id, "content": tr_text}
                    if tr_images:
                        tmsg["_media_parts"] = tr_images
                    tool_msgs.append(tmsg)
                else:
                    part = _anthropic_block_to_openai_part(blk)
                    if part is not None:
                        user_parts.append(part)
            chat_messages.extend(tool_msgs)
            if user_parts:
                if all(p["type"] == "text" for p in user_parts):
                    txt = "\n".join(p["text"] for p in user_parts if p.get("text"))
                    if txt or not tool_msgs:
                        chat_messages.append({"role": role, "content": txt})
                else:
                    chat_messages.append({"role": role, "content": user_parts})
            elif not tool_msgs:
                chat_messages.append({"role": role, "content": ""})

    chat_messages = _normalize_chat_tool_pairing(chat_messages)
    chat_messages = _normalize_chat_system_and_developer_messages(chat_messages)

    out: dict[str, Any] = {
        "model": target_model or str(req_obj.get("model") or ""),
        "messages": chat_messages,
    }
    if isinstance(req_obj.get("max_tokens"), int) and req_obj["max_tokens"] > 0:
        out["max_tokens"] = _clamp_max_tokens_by_context(req_obj["max_tokens"], max_context_size)
    else:
        out["max_tokens"] = _default_safe_max_output_tokens(max_context_size)
    if isinstance(req_obj.get("temperature"), (int, float)):
        out["temperature"] = req_obj["temperature"]
    if isinstance(req_obj.get("top_p"), (int, float)):
        out["top_p"] = req_obj["top_p"]
    if isinstance(req_obj.get("stop_sequences"), list) and req_obj["stop_sequences"]:
        out["stop"] = req_obj["stop_sequences"]

    thinking_cfg = req_obj.get("thinking")
    out_cfg = req_obj.get("output_config")
    cfg_effort = (
        str(out_cfg.get("effort") or "").strip().lower()
        if isinstance(out_cfg, dict) and out_cfg.get("effort")
        else ""
    )
    if isinstance(thinking_cfg, dict):
        t_type = str(thinking_cfg.get("type") or "").lower()
        if t_type == "disabled":
            out["chat_template_kwargs"] = {"enable_thinking": False}
        elif t_type in ("enabled", "adaptive"):
            out["chat_template_kwargs"] = {"enable_thinking": True}
            if cfg_effort:
                out["reasoning_effort"] = _normalize_reasoning_effort_for_qwen(cfg_effort)
            elif t_type == "adaptive":
                out["reasoning_effort"] = "high"
    _reconcile_qwen_thinking_fields(out, engine="llama_cpp_gguf", explicit_raw_effort=cfg_effort)

    tools = req_obj.get("tools")
    declared_tool_names: set[str] = set()
    if isinstance(tools, list) and tools:
        oa_tools = []
        for raw_t in tools:
            if not isinstance(raw_t, dict):
                continue
            fixed_t = _ensure_anthropic_tool_schema(raw_t)
            if fixed_t is None:
                continue
            tname = str(fixed_t["name"])
            declared_tool_names.add(tname)
            fn_obj: dict[str, Any] = {
                "name": tname,
                "parameters": fixed_t.get("input_schema") if isinstance(fixed_t.get("input_schema"), dict) else {"type": "object", "properties": {}},
            }
            if fixed_t.get("description"):
                fn_obj["description"] = str(fixed_t["description"])
            oa_tools.append({"type": "function", "function": fn_obj})
        if oa_tools:
            out["tools"] = oa_tools

    tc = req_obj.get("tool_choice")
    if isinstance(tc, dict) and declared_tool_names:
        tc_type = str(tc.get("type") or "")
        if tc_type == "auto":
            out["tool_choice"] = "auto"
        elif tc_type == "any":
            out["tool_choice"] = "required"
        elif tc_type == "none":
            out["tool_choice"] = "none"
        elif tc_type == "tool" and tc.get("name") and str(tc["name"]) in declared_tool_names:
            out["tool_choice"] = {"type": "function", "function": {"name": str(tc["name"])}}

    stream = bool(req_obj.get("stream", False))
    out["stream"] = stream
    if stream and inject_stream_usage:
        out["stream_options"] = {"include_usage": True}
    return out


def _thinking_signature(text: str) -> str:
    return hashlib.md5(text.encode("utf-8", errors="replace")).hexdigest()


def _map_finish_reason_to_anthropic(reason: str | None, *, has_tool_use: bool = False) -> str:
    if reason in ("tool_calls", "function_call"):
        return "tool_use"
    if reason == "length":
        return "max_tokens"
    if has_tool_use:
        return "tool_use"
    return "end_turn"


_TOOL_CALL_OPEN = "<tool_call>"
_TOOL_CALL_CLOSE = "</tool_call>"
_QWEN4_XML_CALL_RE = re.compile(
    r"<tool_call>\s*<function=(?P<name>[^>\r\n]+)>\r?\n?(?P<body>.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_QWEN4_XML_ARG_RE = re.compile(
    r"<parameter=(?P<key>[^>\r\n]+)>\r?\n?(?P<value>.*?)(?:\r?\n)?</parameter>",
    re.DOTALL,
)
_QWEN_JSON_CALL_RE = re.compile(
    r"<tool_call>\s*(?P<json_body>\{.*?\})\s*</tool_call>",
    re.DOTALL,
)
_ANY_COMPLETE_TOOL_CALL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


def _schema_type(schema: Any) -> str | None:
    """Infer JSON-Schema primitive/container type for Qwen4 XML parameter decoding."""
    if not isinstance(schema, dict):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(item).lower() for item in direct if item != "null"), "null")
    for union_key in ("anyOf", "oneOf"):
        choices = schema.get(union_key)
        if isinstance(choices, list):
            types = [_schema_type(choice) for choice in choices]
            return next((item for item in types if item and item != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if isinstance(schema.get("enum"), list):
        values = [item for item in schema["enum"] if item is not None]
        if not values:
            return "null"
        if all(isinstance(item, str) for item in values):
            return "string"
        if all(isinstance(item, bool) for item in values):
            return "boolean"
        if all(isinstance(item, int) and not isinstance(item, bool) for item in values):
            return "integer"
        if all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in values):
            return "number"
    return None


def _decode_param_value(raw: str, schema: Any = None, *, has_tool_schema: bool = False) -> Any:
    """Decode Qwen4 XML parameter value following qwen4_detector.py semantics."""
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        value = json.loads(raw)
    except Exception:
        return raw
    if kind == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return raw
    if kind == "number":
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else raw
    if kind == "boolean":
        return value if isinstance(value, bool) else raw
    if kind == "object":
        return value if isinstance(value, dict) else raw
    if kind == "array":
        return value if isinstance(value, list) else raw
    if kind == "null":
        return None if value is None else raw
    if has_tool_schema and schema is not None:
        return value
    return value


def extract_tool_parameter_schemas(req_obj: Any) -> dict[str, dict[str, Any]]:
    """Collect declared tool parameter property maps from Chat/Responses/Anthropic request dicts."""
    schemas: dict[str, dict[str, Any]] = {}
    if not isinstance(req_obj, dict):
        return schemas

    def _add_tool(entry: Any) -> None:
        if not isinstance(entry, dict):
            return
        ttype = str(entry.get("type") or "").strip()
        if ttype == "custom":
            cname = str(entry.get("name") or "").strip()
            if cname:
                schemas[cname] = {"input": {"type": "string"}}
            return
        if ttype == "tool_search":
            schemas.setdefault("tool_search", {"query": {"type": "string"}, "limit": {"type": "integer"}})
            return
        if ttype == "namespace":
            ns_name = str(entry.get("name") or "").strip()
            children = entry.get("tools") if isinstance(entry.get("tools"), list) else entry.get("children")
            if isinstance(children, list):
                for ch in children:
                    if not isinstance(ch, dict):
                        continue
                    _add_tool(ch)
                    cname = str(ch.get("name") or "").strip()
                    if ns_name and cname:
                        flat = flatten_namespace_tool_name(ns_name, cname)
                        if str(ch.get("type") or "").strip() == "custom":
                            schemas[flat] = {"input": {"type": "string"}}
                        else:
                            fn_d = ch.get("function") if isinstance(ch.get("function"), dict) else ch
                            params = fn_d.get("parameters") or fn_d.get("input_schema") or {}
                            props = params.get("properties") if isinstance(params, dict) else {}
                            schemas[flat] = dict(props) if isinstance(props, dict) else {}
            return
        fn = entry.get("function") if isinstance(entry.get("function"), dict) else entry
        name = str(fn.get("name") or "").strip()
        if not name:
            return
        params = fn.get("parameters") or fn.get("input_schema") or entry.get("input_schema") or {}
        props = params.get("properties") if isinstance(params, dict) else {}
        schemas[name] = dict(props) if isinstance(props, dict) else {}

    for t in req_obj.get("tools") or []:
        _add_tool(t)
    inp = req_obj.get("input")
    if isinstance(inp, list):
        for item in inp:
            if isinstance(item, dict) and item.get("type") in ("additional_tools", "tool_search_output"):
                for at in item.get("tools") or []:
                    _add_tool(at)
    return schemas


def _is_declared_recovered_tool(name: str, tool_schemas: dict[str, dict[str, Any]] | None) -> bool:
    if tool_schemas is None:
        return True
    if not tool_schemas:
        return False
    if name in tool_schemas:
        return True
    if "__" in name:
        suffix = name.split("__", 1)[1]
        if suffix in tool_schemas:
            return True
    return False


def _lookup_recovered_props(name: str, tool_schemas: dict[str, dict[str, Any]] | None) -> tuple[bool, dict[str, Any]]:
    if not tool_schemas:
        return False, {}
    if name in tool_schemas:
        return True, tool_schemas[name]
    if "__" in name:
        suffix = name.split("__", 1)[1]
        if suffix in tool_schemas:
            return True, tool_schemas[suffix]
    return False, {}


def _is_inside_markdown_fence(text: str, pos: int) -> bool:
    return text.count("```", 0, max(0, pos)) % 2 == 1


def _find_open_tool_call_outside_fence(text: str, start: int = 0) -> int:
    pos = start
    while True:
        idx = text.find(_TOOL_CALL_OPEN, pos)
        if idx < 0:
            return -1
        if not _is_inside_markdown_fence(text, idx):
            return idx
        pos = idx + len(_TOOL_CALL_OPEN)


def _parse_single_embedded_tool_block(
    block: str,
    tool_schemas: dict[str, dict[str, Any]] | None,
) -> dict[str, str] | None:
    xm = _QWEN4_XML_CALL_RE.fullmatch(block.strip())
    if xm:
        fn_name = xm.group("name").strip()
        if not fn_name or not _is_declared_recovered_tool(fn_name, tool_schemas):
            return None
        has_schema, prop_map = _lookup_recovered_props(fn_name, tool_schemas)
        body = xm.group("body").replace("\r\n", "\n")
        args_dict = {
            am.group("key"): _decode_param_value(
                am.group("value"),
                prop_map.get(am.group("key")),
                has_tool_schema=has_schema,
            )
            for am in _QWEN4_XML_ARG_RE.finditer(body)
        }
        return {"name": fn_name, "arguments": json.dumps(args_dict, ensure_ascii=False)}

    jm = _QWEN_JSON_CALL_RE.fullmatch(block.strip())
    if jm:
        try:
            parsed = json.loads(jm.group("json_body"))
        except Exception:
            return None
        if not isinstance(parsed, dict):
            return None
        fn_name = str(parsed.get("name") or "").strip()
        if not fn_name or not _is_declared_recovered_tool(fn_name, tool_schemas):
            return None
        raw_args = parsed.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                json.loads(raw_args)
                args_str = raw_args
            except Exception:
                args_str = json.dumps({"raw": raw_args}, ensure_ascii=False)
        elif raw_args is None:
            args_str = "{}"
        else:
            args_str = json.dumps(raw_args, ensure_ascii=False)
        return {"name": fn_name, "arguments": args_str}
    return None


def extract_embedded_tool_calls(
    text: str,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Recover Qwen4 XML/JSON <tool_call> blocks emitted inside thinking/text outside code fences."""
    if not text or _TOOL_CALL_OPEN not in text:
        return text, []
    if tool_schemas is not None and not tool_schemas:
        return text, []

    calls: list[dict[str, str]] = []
    out_parts: list[str] = []
    cursor = 0
    for m in _ANY_COMPLETE_TOOL_CALL_RE.finditer(text):
        start, end = m.span()
        if _is_inside_markdown_fence(text, start):
            continue
        parsed = _parse_single_embedded_tool_block(m.group(0), tool_schemas)
        if parsed is None:
            continue
        out_parts.append(text[cursor:start])
        calls.append(parsed)
        cursor = end

    if not calls:
        return text, []
    out_parts.append(text[cursor:])
    cleaned = "".join(out_parts)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, calls


def _partial_tool_open_suffix(text: str) -> int:
    for size in range(min(len(text), len(_TOOL_CALL_OPEN) - 1), 0, -1):
        if _TOOL_CALL_OPEN.startswith(text[-size:]):
            return size
    return 0


class _StreamingEmbeddedToolCallFilter:
    """Incrementally holds back & parses <tool_call>...</tool_call> blocks with zero normal-text lag."""

    def __init__(self, tool_schemas: dict[str, dict[str, Any]] | None = None) -> None:
        self._tool_schemas = tool_schemas
        self._enabled = tool_schemas is None or bool(tool_schemas)
        self._buf = ""

    def feed(self, piece: str) -> tuple[str, list[dict[str, str]]]:
        if not piece:
            return "", []
        if not self._enabled:
            return piece, []

        self._buf += piece
        safe_parts: list[str] = []
        recovered: list[dict[str, str]] = []

        while self._buf:
            open_pos = _find_open_tool_call_outside_fence(self._buf)
            if open_pos < 0:
                partial = _partial_tool_open_suffix(self._buf)
                emit_len = len(self._buf) - partial
                if emit_len > 0:
                    safe_parts.append(self._buf[:emit_len])
                    self._buf = self._buf[emit_len:]
                break

            if open_pos > 0:
                safe_parts.append(self._buf[:open_pos])
                self._buf = self._buf[open_pos:]

            close_pos = self._buf.find(_TOOL_CALL_CLOSE, len(_TOOL_CALL_OPEN))
            if close_pos < 0:
                break

            end_pos = close_pos + len(_TOOL_CALL_CLOSE)
            block = self._buf[:end_pos]
            parsed = _parse_single_embedded_tool_block(block, self._tool_schemas)
            if parsed is not None:
                recovered.append(parsed)
                self._buf = self._buf[end_pos:].lstrip("\r\n")
            else:
                safe_parts.append(block)
                self._buf = self._buf[end_pos:]

        return "".join(safe_parts), recovered

    def flush(self, *, finish_reason: str | None = None) -> tuple[str, list[dict[str, str]], bool]:
        if not self._enabled or not self._buf:
            rem = self._buf
            self._buf = ""
            return rem, [], False

        safe_text, recovered = self.feed("")
        rem = self._buf
        self._buf = ""
        had_truncated = False
        if rem:
            open_pos = _find_open_tool_call_outside_fence(rem)
            if open_pos >= 0 and re.match(r"<tool_call>\s*(?:<function=|\{)", rem[open_pos:]):
                safe_text += rem[:open_pos]
                had_truncated = True
            else:
                safe_text += rem
        return safe_text, recovered, had_truncated


def _resolve_stream_tool_slot(tc: dict[str, Any], slot_ids: dict[int, str]) -> int:
    """Resolve stable 0-based tool call slot even when upstream omits tool_call index."""
    idx_val = tc.get("index")
    if isinstance(idx_val, int) and idx_val >= 0:
        return idx_val
    tc_id = str(tc.get("id") or "")
    if tc_id:
        for slot, existing_id in slot_ids.items():
            if existing_id == tc_id:
                return slot
    if slot_ids:
        last_slot = max(slot_ids)
        prev_id = slot_ids[last_slot]
        if not tc_id or tc_id == prev_id:
            return last_slot
        return last_slot + 1
    return 0


def enrich_openai_json_usage(
    obj: dict[str, Any],
    *,
    inferred_cached_tokens: int | None = None,
) -> bool:
    """Merge llama.cpp timings.cache_n and inferred vLLM cached_tokens into OpenAI JSON usage."""
    if not isinstance(obj, dict):
        return False
    u = obj.get("usage")
    t = obj.get("timings")
    t_pt, t_ct, t_cached = _extract_timings_usage_fallback(t)
    mutated = False

    if not isinstance(u, dict):
        if t_pt is None and t_ct is None and t_cached is None and inferred_cached_tokens is None:
            return False
        u = {}
        if isinstance(t_pt, int):
            u["prompt_tokens"] = t_pt
        if isinstance(t_ct, int):
            u["completion_tokens"] = t_ct
        if isinstance(t_pt, int) and isinstance(t_ct, int):
            u["total_tokens"] = t_pt + t_ct
        obj["usage"] = u
        mutated = True

    pt = u.get("prompt_tokens")
    if not isinstance(pt, int) or pt <= 0:
        if isinstance(u.get("input_tokens"), int) and u["input_tokens"] > 0:
            pt = int(u["input_tokens"])
        elif isinstance(t_pt, int) and t_pt > 0:
            pt = t_pt
            u["prompt_tokens"] = t_pt
            mutated = True

    if not isinstance(pt, int) or pt <= 0:
        return mutated

    existing_cached = _extract_cached_from_usage(u)
    target_cached: int | None = None
    if existing_cached is not None and existing_cached > 0:
        return mutated
    if isinstance(t_cached, int) and t_cached > 0:
        target_cached = max(0, min(pt, t_cached))
    elif isinstance(inferred_cached_tokens, int) and inferred_cached_tokens >= 0:
        target_cached = max(0, min(pt, inferred_cached_tokens))

    if target_cached is None:
        return mutated

    if existing_cached != target_cached or not isinstance(u.get("prompt_tokens_details"), dict):
        det = u.get("prompt_tokens_details")
        if not isinstance(det, dict):
            det = {}
            u["prompt_tokens_details"] = det
        if det.get("cached_tokens") != target_cached:
            det["cached_tokens"] = target_cached
            mutated = True
    return mutated


def recover_openai_chat_json_tool_calls(
    obj: dict[str, Any],
    tool_schemas: dict[str, dict[str, Any]] | None,
) -> bool:
    """Recover embedded Qwen4 XML/JSON <tool_call> blocks inside non-stream Chat JSON choices."""
    if not isinstance(obj, dict) or not tool_schemas:
        return False
    choices = obj.get("choices")
    if not isinstance(choices, list):
        return False
    mutated = False
    for ch in choices:
        if not isinstance(ch, dict):
            continue
        msg = ch.get("message")
        if not isinstance(msg, dict) or msg.get("tool_calls"):
            continue
        recovered: list[dict[str, str]] = []
        content = msg.get("content")
        if isinstance(content, str) and _TOOL_CALL_OPEN in content:
            cleaned_c, c_calls = extract_embedded_tool_calls(content, tool_schemas)
            if c_calls:
                recovered.extend(c_calls)
                msg["content"] = cleaned_c
                mutated = True
        for rkey in ("reasoning_content", "reasoning"):
            rval = msg.get(rkey)
            if isinstance(rval, str) and _TOOL_CALL_OPEN in rval:
                cleaned_r, r_calls = extract_embedded_tool_calls(rval, tool_schemas)
                if r_calls:
                    recovered.extend(r_calls)
                    msg[rkey] = cleaned_r
                    mutated = True
        if recovered:
            msg["tool_calls"] = [
                {
                    "id": f"call_{secrets.token_hex(6)}",
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                }
                for tc in recovered
            ]
            ch["finish_reason"] = "tool_calls"
            mutated = True
    return mutated


async def iter_enrich_openai_sse_usage(
    byte_iter: AsyncIterator[bytes],
    *,
    resolve_cached_tokens: CacheTokensResolver | None = None,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> AsyncIterator[bytes]:
    """Pass through OpenAI Chat/Completions SSE while injecting cached_tokens & recovering embedded tool calls."""
    buf = bytearray()
    use_recovery = bool(tool_schemas)
    r_filter = _StreamingEmbeddedToolCallFilter(tool_schemas) if use_recovery else None
    c_filter = _StreamingEmbeddedToolCallFilter(tool_schemas) if use_recovery else None
    next_tool_idx = 0
    recovered_any_tool = False
    last_chat_id = "chatcmpl-rec"
    last_model = ""

    def _emit_recovered_tool_chunks(calls: list[dict[str, str]]) -> list[bytes]:
        nonlocal next_tool_idx, recovered_any_tool
        out_chunks: list[bytes] = []
        for tc in calls:
            recovered_any_tool = True
            idx = next_tool_idx
            next_tool_idx += 1
            chunk_obj = {
                "id": last_chat_id,
                "object": "chat.completion.chunk",
                "model": last_model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": idx,
                                    "id": f"call_{secrets.token_hex(6)}",
                                    "type": "function",
                                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
            out_chunks.append(f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n".encode("utf-8"))
        return out_chunks

    async def _process_line(raw_line: bytes) -> list[bytes]:
        nonlocal next_tool_idx, last_chat_id, last_model
        has_usage = b'"usage"' in raw_line
        has_timings = b'"timings"' in raw_line
        trimmed = raw_line.strip()
        if not trimmed.startswith(b"data:"):
            return [raw_line]
        payload_bytes = trimmed[5:].strip()
        if payload_bytes == b"[DONE]":
            extra: list[bytes] = []
            if use_recovery and r_filter is not None and c_filter is not None:
                rem_r, rec_r, _ = r_filter.flush()
                rem_c, rec_c, _ = c_filter.flush()
                for txt, key in ((rem_r, "reasoning_content"), (rem_c, "content")):
                    if txt:
                        extra.append(
                            f"data: {json.dumps({'id': last_chat_id, 'object': 'chat.completion.chunk', 'model': last_model, 'choices': [{'index': 0, 'delta': {key: txt}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode("utf-8")
                        )
                if rec_r or rec_c:
                    extra.extend(_emit_recovered_tool_chunks(rec_r + rec_c))
            return extra + [raw_line]
        if not payload_bytes:
            return [raw_line]
        if not use_recovery and not has_usage and not has_timings:
            return [raw_line]

        try:
            obj = json.loads(payload_bytes)
        except Exception:
            return [raw_line]
        if not isinstance(obj, dict):
            return [raw_line]

        if isinstance(obj.get("id"), str) and obj["id"]:
            last_chat_id = obj["id"]
        if isinstance(obj.get("model"), str) and obj["model"]:
            last_model = obj["model"]

        mutated = False
        extra_events: list[bytes] = []
        choices = obj.get("choices")
        if use_recovery and r_filter is not None and c_filter is not None and isinstance(choices, list) and choices:
            ch = choices[0] if isinstance(choices[0], dict) else None
            if isinstance(ch, dict):
                delta = ch.get("delta") if isinstance(ch.get("delta"), dict) else None
                if isinstance(delta, dict):
                    tcs = delta.get("tool_calls")
                    if isinstance(tcs, list) and tcs:
                        for tc in tcs:
                            if isinstance(tc, dict) and isinstance(tc.get("index"), int):
                                next_tool_idx = max(next_tool_idx, int(tc["index"]) + 1)
                    for rkey in ("reasoning_content", "reasoning"):
                        rp = delta.get(rkey)
                        if isinstance(rp, str) and rp:
                            safe_r, rec_r = r_filter.feed(rp)
                            if safe_r != rp:
                                delta[rkey] = safe_r
                                mutated = True
                            if rec_r:
                                extra_events.extend(_emit_recovered_tool_chunks(rec_r))
                            break
                    cp = delta.get("content")
                    if isinstance(cp, str) and cp:
                        safe_c, rec_c = c_filter.feed(cp)
                        if safe_c != cp:
                            delta["content"] = safe_c
                            mutated = True
                        if rec_c:
                            extra_events.extend(_emit_recovered_tool_chunks(rec_c))
                if ch.get("finish_reason") is not None:
                    rem_r, rec_r, _ = r_filter.flush(finish_reason=str(ch["finish_reason"]))
                    rem_c, rec_c, _ = c_filter.flush(finish_reason=str(ch["finish_reason"]))
                    if isinstance(delta, dict):
                        if rem_r:
                            rkey = "reasoning" if ("reasoning" in delta and "reasoning_content" not in delta) else "reasoning_content"
                            delta[rkey] = str(delta.get(rkey) or "") + rem_r
                            mutated = True
                        if rem_c:
                            delta["content"] = str(delta.get("content") or "") + rem_c
                            mutated = True
                    elif rem_r or rem_c:
                        d_new: dict[str, Any] = {}
                        if rem_r:
                            d_new["reasoning_content"] = rem_r
                        if rem_c:
                            d_new["content"] = rem_c
                        ch["delta"] = d_new
                        mutated = True
                    if rec_r or rec_c:
                        extra_events.extend(_emit_recovered_tool_chunks(rec_r + rec_c))
                    if recovered_any_tool and ch.get("finish_reason") in ("stop", "length", None):
                        ch["finish_reason"] = "tool_calls"
                        mutated = True

        u = obj.get("usage")
        t_pt, _t_ct, t_cached = _extract_timings_usage_fallback(obj.get("timings"))
        pt = 0
        if isinstance(u, dict):
            raw_pt = u.get("prompt_tokens") if isinstance(u.get("prompt_tokens"), int) else u.get("input_tokens")
            if isinstance(raw_pt, int):
                pt = raw_pt
        if pt <= 0 and isinstance(t_pt, int):
            pt = t_pt

        existing_cached = _extract_cached_from_usage(u) if isinstance(u, dict) else None
        inferred: int | None = None
        if (
            pt > 0
            and (existing_cached is None or existing_cached == 0)
            and not (isinstance(t_cached, int) and t_cached > 0)
            and resolve_cached_tokens is not None
        ):
            inferred = await resolve_cached_tokens(pt)

        if enrich_openai_json_usage(obj, inferred_cached_tokens=inferred):
            mutated = True

        out_lines: list[bytes] = []
        if mutated:
            out_lines.append(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
        else:
            out_lines.append(raw_line)
        out_lines.extend(extra_events)
        return out_lines

    async for chunk in byte_iter:
        if not chunk:
            continue
        buf.extend(chunk)
        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                break
            line_with_nl = bytes(buf[: nl + 1])
            del buf[: nl + 1]
            for out_b in await _process_line(line_with_nl):
                yield out_b

    if buf:
        for out_b in await _process_line(bytes(buf)):
            yield out_b


def enrich_anthropic_json_usage(
    msg_obj: dict[str, Any],
    *,
    inferred_cached_tokens: int | None = None,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> bool:
    """Add missing thinking signatures, recover embedded <tool_call>, & merge cached_tokens."""
    if not isinstance(msg_obj, dict):
        return False
    mutated = False
    content = msg_obj.get("content")
    if isinstance(content, list):
        has_native_tool = any(isinstance(blk, dict) and blk.get("type") == "tool_use" for blk in content)
        recovered_blocks: list[dict[str, Any]] = []
        new_content: list[Any] = []
        for blk in content:
            if not isinstance(blk, dict):
                new_content.append(blk)
                continue
            btype = blk.get("type")
            if btype == "thinking":
                t_text = str(blk.get("thinking") or "")
                if not has_native_tool and tool_schemas and _TOOL_CALL_OPEN in t_text:
                    cleaned_t, rec_calls = extract_embedded_tool_calls(t_text, tool_schemas)
                    if rec_calls:
                        t_text = cleaned_t
                        blk["thinking"] = t_text
                        mutated = True
                        for rc in rec_calls:
                            try:
                                parsed_in = json.loads(rc["arguments"]) if rc["arguments"] else {}
                                if not isinstance(parsed_in, dict):
                                    parsed_in = {"value": parsed_in}
                            except Exception:
                                parsed_in = {"raw": rc["arguments"]}
                            recovered_blocks.append(
                                {
                                    "type": "tool_use",
                                    "id": f"toolu_{secrets.token_hex(6)}",
                                    "name": rc["name"],
                                    "input": parsed_in,
                                }
                            )
                if t_text and not str(blk.get("signature") or ""):
                    blk["signature"] = _thinking_signature(t_text)
                    mutated = True
                if t_text or str(blk.get("signature") or ""):
                    new_content.append(blk)
                else:
                    mutated = True
                continue
            if btype == "text" and not has_native_tool and tool_schemas:
                txt = str(blk.get("text") or "")
                if _TOOL_CALL_OPEN in txt:
                    cleaned_txt, rec_calls = extract_embedded_tool_calls(txt, tool_schemas)
                    if rec_calls:
                        mutated = True
                        for rc in rec_calls:
                            try:
                                parsed_in = json.loads(rc["arguments"]) if rc["arguments"] else {}
                                if not isinstance(parsed_in, dict):
                                    parsed_in = {"value": parsed_in}
                            except Exception:
                                parsed_in = {"raw": rc["arguments"]}
                            recovered_blocks.append(
                                {
                                    "type": "tool_use",
                                    "id": f"toolu_{secrets.token_hex(6)}",
                                    "name": rc["name"],
                                    "input": parsed_in,
                                }
                            )
                        if cleaned_txt:
                            blk["text"] = cleaned_txt
                            new_content.append(blk)
                        continue
            new_content.append(blk)

        if recovered_blocks:
            new_content.extend(recovered_blocks)
            msg_obj["content"] = new_content
            msg_obj["stop_reason"] = "tool_use"
            mutated = True
        elif mutated:
            msg_obj["content"] = new_content or [{"type": "text", "text": ""}]

    u = msg_obj.get("usage")
    t_pt, t_ct, t_cached = _extract_timings_usage_fallback(msg_obj.get("timings"))
    if not isinstance(u, dict):
        if t_pt is None and t_ct is None and t_cached is None and inferred_cached_tokens is None:
            return mutated
        u = {}
        if isinstance(t_pt, int):
            u["input_tokens"] = t_pt
        if isinstance(t_ct, int):
            u["output_tokens"] = t_ct
        msg_obj["usage"] = u
        mutated = True

    existing_cached = _extract_cached_from_usage(u)
    in_tok = int(u.get("input_tokens") or 0)
    prompt_total = (
        int(u["prompt_tokens"])
        if isinstance(u.get("prompt_tokens"), int) and u["prompt_tokens"] > 0
        else (in_tok + (existing_cached or 0) if existing_cached else (in_tok or (t_pt or 0)))
    )
    if existing_cached is None or existing_cached == 0:
        resolved_c: int | None = None
        if isinstance(t_cached, int) and t_cached > 0:
            resolved_c = max(0, min(prompt_total, t_cached))
        elif prompt_total > 0 and isinstance(inferred_cached_tokens, int) and inferred_cached_tokens >= 0:
            resolved_c = max(0, min(prompt_total, inferred_cached_tokens))
        if resolved_c is not None:
            u["input_tokens"] = max(0, prompt_total - resolved_c)
            u["cache_read_input_tokens"] = resolved_c
            u.setdefault("cache_creation_input_tokens", 0)
            mutated = True
    return mutated


async def iter_enrich_anthropic_sse_usage(
    byte_iter: AsyncIterator[bytes],
    *,
    resolve_cached_tokens: CacheTokensResolver | None = None,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> AsyncIterator[bytes]:
    """Pass through native Anthropic /v1/messages SSE while adding signatures, cache usage, & recovered tools."""
    start_input_tokens = 0
    saw_positive_cache = False
    saw_native_tool = False
    use_recovery = bool(tool_schemas)
    block_kinds: dict[int, str] = {}
    thinking_bufs: dict[int, list[str]] = {}
    thinking_has_sig: dict[int, bool] = {}
    block_filters: dict[int, _StreamingEmbeddedToolCallFilter] = {}
    pending_recovered_tools: list[dict[str, str]] = []
    max_block_idx = -1

    buf = bytearray()

    def _emit_pending_tool_blocks() -> list[bytes]:
        nonlocal max_block_idx, pending_recovered_tools
        if not pending_recovered_tools:
            return []
        evts: list[bytes] = []
        for tc in pending_recovered_tools:
            max_block_idx += 1
            bidx = max_block_idx
            evts.append(
                _sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": bidx,
                        "content_block": {
                            "type": "tool_use",
                            "id": f"toolu_{secrets.token_hex(6)}",
                            "name": tc["name"],
                            "input": {},
                        },
                    },
                )
            )
            evts.append(
                _sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": bidx,
                        "delta": {"type": "input_json_delta", "partial_json": tc["arguments"] or "{}"},
                    },
                )
            )
            evts.append(_sse_event("content_block_stop", {"type": "content_block_stop", "index": bidx}))
        pending_recovered_tools = []
        return evts

    async def _handle_line(raw_line: bytes) -> list[bytes]:
        nonlocal start_input_tokens, saw_positive_cache, saw_native_tool, max_block_idx
        trimmed = raw_line.strip()
        if not trimmed.startswith(b"data:"):
            return [raw_line]
        payload = trimmed[5:].strip()
        if not payload or payload == b"[DONE]":
            return [raw_line]
        if (not use_recovery and b'"text_delta"' in payload) or b'"input_json_delta"' in payload or b'"ping"' in payload:
            return [raw_line]
        try:
            obj = json.loads(payload)
        except Exception:
            return [raw_line]
        if not isinstance(obj, dict):
            return [raw_line]

        etype = str(obj.get("type") or "")
        if etype == "message_start":
            msg = obj.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
                mu = msg["usage"]
                c = _extract_cached_from_usage(mu)
                if isinstance(c, int) and c > 0:
                    saw_positive_cache = True
                if isinstance(mu.get("input_tokens"), int):
                    start_input_tokens = int(mu["input_tokens"]) + (c if isinstance(c, int) and c > 0 else 0)
            return [raw_line]

        if etype == "content_block_start":
            idx = obj.get("index")
            blk = obj.get("content_block")
            if isinstance(idx, int) and isinstance(blk, dict):
                max_block_idx = max(max_block_idx, idx)
                btype = str(blk.get("type") or "")
                block_kinds[idx] = btype
                if btype == "tool_use":
                    saw_native_tool = True
                elif btype == "thinking":
                    init_t = str(blk.get("thinking") or "")
                    thinking_bufs[idx] = [init_t] if init_t else []
                    thinking_has_sig[idx] = bool(blk.get("signature"))
                if use_recovery and btype in ("thinking", "text") and not saw_native_tool:
                    block_filters[idx] = _StreamingEmbeddedToolCallFilter(tool_schemas)
            return [raw_line]

        if etype == "content_block_delta":
            idx = obj.get("index")
            delta = obj.get("delta")
            if isinstance(idx, int) and isinstance(delta, dict):
                dtype = str(delta.get("type") or "")
                if dtype == "thinking_delta" and delta.get("thinking"):
                    piece = str(delta["thinking"])
                    flt = block_filters.get(idx)
                    if flt is not None and not saw_native_tool:
                        safe_p, rec = flt.feed(piece)
                        if rec:
                            pending_recovered_tools.extend(rec)
                        if safe_p:
                            thinking_bufs.setdefault(idx, []).append(safe_p)
                        if safe_p != piece:
                            if not safe_p:
                                return []
                            delta["thinking"] = safe_p
                            return [_sse_event("content_block_delta", obj)]
                    else:
                        thinking_bufs.setdefault(idx, []).append(piece)
                elif dtype == "text_delta" and delta.get("text"):
                    flt = block_filters.get(idx)
                    if flt is not None and not saw_native_tool:
                        piece = str(delta["text"])
                        safe_p, rec = flt.feed(piece)
                        if rec:
                            pending_recovered_tools.extend(rec)
                        if safe_p != piece:
                            if not safe_p:
                                return []
                            delta["text"] = safe_p
                            return [_sse_event("content_block_delta", obj)]
                elif dtype == "signature_delta" and delta.get("signature"):
                    thinking_has_sig[idx] = True
            return [raw_line]

        if etype == "content_block_stop":
            idx = obj.get("index")
            pre_evts: list[bytes] = []
            if isinstance(idx, int):
                flt = block_filters.pop(idx, None)
                if flt is not None:
                    rem, rec, _ = flt.flush()
                    if rec:
                        pending_recovered_tools.extend(rec)
                    if rem:
                        if block_kinds.get(idx) == "thinking":
                            thinking_bufs.setdefault(idx, []).append(rem)
                            pre_evts.append(
                                _sse_event(
                                    "content_block_delta",
                                    {"type": "content_block_delta", "index": idx, "delta": {"type": "thinking_delta", "thinking": rem}},
                                )
                            )
                        else:
                            pre_evts.append(
                                _sse_event(
                                    "content_block_delta",
                                    {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": rem}},
                                )
                            )
            if isinstance(idx, int) and block_kinds.get(idx) == "thinking" and not thinking_has_sig.get(idx):
                full_t = "".join(thinking_bufs.pop(idx, []))
                thinking_has_sig[idx] = True
                sig = _thinking_signature(full_t or "reasoning")
                pre_evts.append(
                    _sse_event(
                        "content_block_delta",
                        {"type": "content_block_delta", "index": idx, "delta": {"type": "signature_delta", "signature": sig}},
                    )
                )
            elif isinstance(idx, int):
                thinking_bufs.pop(idx, None)
            return [*pre_evts, raw_line]

        if etype == "message_delta":
            out_evts: list[bytes] = []
            mutated_delta = False
            if pending_recovered_tools and not saw_native_tool:
                out_evts.extend(_emit_pending_tool_blocks())
                delta_obj = obj.get("delta")
                if isinstance(delta_obj, dict) and delta_obj.get("stop_reason") in ("end_turn", "max_tokens", None):
                    delta_obj["stop_reason"] = "tool_use"
                    mutated_delta = True

            u = obj.get("usage")
            if isinstance(u, dict) and not saw_positive_cache:
                c = _extract_cached_from_usage(u)
                if isinstance(c, int) and c > 0:
                    saw_positive_cache = True
                else:
                    t_pt, _t_ct, t_cached = _extract_timings_usage_fallback(obj.get("timings"))
                    u_in = int(u.get("input_tokens") or 0)
                    total_in = max(start_input_tokens, u_in, t_pt or 0)
                    if total_in > 0:
                        resolved_c: int | None = None
                        if isinstance(t_cached, int) and t_cached > 0:
                            resolved_c = max(0, min(total_in, t_cached))
                        elif resolve_cached_tokens is not None:
                            inferred = await resolve_cached_tokens(total_in)
                            if isinstance(inferred, int) and inferred >= 0:
                                resolved_c = max(0, min(total_in, inferred))
                        if resolved_c is not None:
                            u["input_tokens"] = max(0, total_in - resolved_c)
                            u["cache_read_input_tokens"] = resolved_c
                            u.setdefault("cache_creation_input_tokens", 0)
                            if start_input_tokens > 0 and resolved_c > 0:
                                u["prompt_tokens"] = total_in
                            mutated_delta = True
            if mutated_delta:
                out_evts.append(_sse_event("message_delta", obj))
            else:
                out_evts.append(raw_line)
            return out_evts

        return [raw_line]

    async for chunk in byte_iter:
        if not chunk:
            continue
        buf.extend(chunk)
        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                break
            line_with_nl = bytes(buf[: nl + 1])
            del buf[: nl + 1]
            for out_b in await _handle_line(line_with_nl):
                yield out_b

    if buf:
        for out_b in await _handle_line(bytes(buf)):
            yield out_b


_ANTHROPIC_TOOL_ID_SAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _sanitize_anthropic_tool_id(raw_id: Any) -> str:
    val = _ANTHROPIC_TOOL_ID_SAFE_RE.sub("_", str(raw_id or "").strip()).strip("_")
    return val or f"toolu_{secrets.token_hex(6)}"


def chat_to_anthropic_response(
    chat_obj: dict[str, Any],
    orig_model: str,
    *,
    inferred_cached_tokens: int | None = None,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Translate OpenAI Chat Completions JSON response to Anthropic /v1/messages response."""
    choice = (chat_obj.get("choices") or [{}])[0] if isinstance(chat_obj.get("choices"), list) else {}
    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    finish_reason = choice.get("finish_reason")

    blocks: list[dict[str, Any]] = []
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    tool_calls = [tc for tc in (msg.get("tool_calls") or []) if isinstance(tc, dict)]
    text = msg.get("content")

    recovered_calls: list[dict[str, str]] = []
    if not tool_calls and tool_schemas:
        if isinstance(text, str) and _TOOL_CALL_OPEN in text:
            text, c_calls = extract_embedded_tool_calls(text, tool_schemas)
            recovered_calls.extend(c_calls)
        if isinstance(reasoning, str) and _TOOL_CALL_OPEN in reasoning:
            reasoning, r_calls = extract_embedded_tool_calls(reasoning, tool_schemas)
            recovered_calls.extend(r_calls)

    if isinstance(reasoning, str) and reasoning:
        blocks.append({"type": "thinking", "thinking": reasoning, "signature": _thinking_signature(reasoning)})

    has_any_tools = bool(tool_calls or recovered_calls)
    if (not isinstance(text, str) or not text) and isinstance(reasoning, str) and reasoning.strip() and not has_any_tools:
        text = reasoning
    if isinstance(text, str) and text:
        blocks.append({"type": "text", "text": text})

    for rc in recovered_calls:
        tool_calls.append(
            {
                "id": f"toolu_{secrets.token_hex(6)}",
                "type": "function",
                "function": {"name": rc["name"], "arguments": rc["arguments"]},
            }
        )

    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            raw_args = raw_args.strip() or "{}"
        try:
            parsed_input = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if not isinstance(parsed_input, dict):
                parsed_input = {"value": parsed_input}
        except Exception:
            parsed_input = {"raw": str(raw_args)}
        blocks.append(
            {
                "type": "tool_use",
                "id": _sanitize_anthropic_tool_id(tc.get("id")),
                "name": str(fn.get("name") or ""),
                "input": parsed_input,
            }
        )
    if not blocks:
        blocks.append({"type": "text", "text": ""})

    u = chat_obj.get("usage") if isinstance(chat_obj.get("usage"), dict) else {}
    t_pt, t_ct, t_cached = _extract_timings_usage_fallback(chat_obj.get("timings"))
    prompt_tok = int(u.get("prompt_tokens") or t_pt or 0)
    comp_tok = int(u.get("completion_tokens") or t_ct or 0)
    cached_tok = _extract_cached_from_usage(u)
    if (cached_tok is None or cached_tok == 0) and isinstance(t_cached, int) and t_cached > 0:
        cached_tok = max(0, min(prompt_tok, t_cached))
    if (cached_tok is None or cached_tok == 0) and prompt_tok > 0 and isinstance(inferred_cached_tokens, int):
        cached_tok = max(0, min(prompt_tok, inferred_cached_tokens))

    usage_out: dict[str, int] = {
        "input_tokens": max(0, prompt_tok - (cached_tok or 0)),
        "output_tokens": comp_tok,
    }
    if isinstance(cached_tok, int) and cached_tok >= 0:
        usage_out["cache_read_input_tokens"] = cached_tok
        usage_out["cache_creation_input_tokens"] = 0

    return {
        "id": f"msg_{secrets.token_hex(12)}",
        "type": "message",
        "role": "assistant",
        "model": orig_model or str(chat_obj.get("model") or ""),
        "content": blocks,
        "stop_reason": _map_finish_reason_to_anthropic(finish_reason, has_tool_use=bool(tool_calls)),
        "stop_sequence": None,
        "usage": usage_out,
    }


def _sse_event(event_name: str, data: dict[str, Any]) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


async def _iter_sse_json_events(byte_iter: AsyncIterator[bytes]) -> AsyncIterator[dict[str, Any]]:
    buf = bytearray()
    async for chunk in byte_iter:
        if not chunk:
            continue
        buf.extend(chunk)
        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                break
            line = bytes(buf[:nl]).decode("utf-8", errors="replace").strip()
            del buf[: nl + 1]
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            if isinstance(obj, dict):
                yield obj
    if buf:
        line = bytes(buf).decode("utf-8", errors="replace").strip()
        if line.startswith("data:"):
            payload = line[5:].strip()
            if payload and payload != "[DONE]":
                try:
                    obj = json.loads(payload)
                    if isinstance(obj, dict):
                        yield obj
                except Exception:
                    pass


async def iter_chat_sse_to_anthropic_sse(
    byte_iter: AsyncIterator[bytes],
    orig_model: str,
    *,
    resolve_cached_tokens: CacheTokensResolver | None = None,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> AsyncIterator[bytes]:
    """Stream-convert OpenAI /v1/chat/completions SSE chunks into Anthropic Messages SSE events."""
    msg_id = f"msg_{secrets.token_hex(12)}"
    yield _sse_event(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": orig_model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
    )
    yield _sse_event("ping", {"type": "ping"})

    next_index = 0
    open_block_idx: int | None = None
    open_block_kind: str | None = None
    thinking_buf: list[str] = []
    saw_text = False
    saw_tool_use = False
    current_tool_had_delta = False

    tool_announced: dict[int, bool] = {}
    tool_block_indices: dict[int, int] = {}
    tool_slot_ids: dict[int, str] = {}
    pending_tool_ids: dict[int, str] = {}
    pending_tool_args: dict[int, list[str]] = {}

    finish_reason: str | None = None
    raw_prompt_tokens = 0
    raw_cached_tokens: int | None = None
    final_usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0}
    use_recovery = bool(tool_schemas)
    r_filter = _StreamingEmbeddedToolCallFilter(tool_schemas) if use_recovery else None
    c_filter = _StreamingEmbeddedToolCallFilter(tool_schemas) if use_recovery else None
    recovered_slot_counter = 10000

    def _emit_recovered_anthropic_tools(calls: list[dict[str, str]]) -> list[bytes]:
        nonlocal saw_tool_use, recovered_slot_counter
        evts: list[bytes] = []
        for rc in calls:
            saw_tool_use = True
            slot = recovered_slot_counter
            recovered_slot_counter += 1
            call_id = f"toolu_{secrets.token_hex(6)}"
            pending_tool_args[slot] = [rc["arguments"] or "{}"]
            evts.extend(_announce_tool(slot, call_id, rc["name"]))
        return evts

    def _close_active_block_events() -> list[bytes]:
        nonlocal open_block_idx, open_block_kind, current_tool_had_delta
        if open_block_idx is None:
            return []
        evts: list[bytes] = []
        if open_block_kind == "thinking":
            sig = _thinking_signature("".join(thinking_buf))
            evts.append(
                _sse_event(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": open_block_idx, "delta": {"type": "signature_delta", "signature": sig}},
                )
            )
            thinking_buf.clear()
        elif open_block_kind and open_block_kind.startswith("tool:") and not current_tool_had_delta:
            evts.append(
                _sse_event(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": open_block_idx, "delta": {"type": "input_json_delta", "partial_json": "{}"}},
                )
            )
        evts.append(_sse_event("content_block_stop", {"type": "content_block_stop", "index": open_block_idx}))
        open_block_idx = None
        open_block_kind = None
        current_tool_had_delta = False
        return evts

    def _announce_tool(tc_slot: int, call_id: str, name: str) -> list[bytes]:
        nonlocal next_index, open_block_idx, open_block_kind, current_tool_had_delta
        evts = _close_active_block_events()
        idx = next_index
        next_index += 1
        tool_block_indices[tc_slot] = idx
        tool_announced[tc_slot] = True
        open_block_idx = idx
        open_block_kind = f"tool:{tc_slot}"
        current_tool_had_delta = False
        pending_tool_ids.pop(tc_slot, None)
        evts.append(
            _sse_event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": _sanitize_anthropic_tool_id(call_id),
                        "name": name,
                        "input": {},
                    },
                },
            )
        )
        buffered = pending_tool_args.pop(tc_slot, None)
        if buffered:
            joined = "".join(buffered)
            if joined:
                current_tool_had_delta = True
                evts.append(
                    _sse_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "input_json_delta", "partial_json": joined},
                        },
                    )
                )
        return evts

    async for obj in _iter_sse_json_events(byte_iter):
        if isinstance(obj.get("error"), dict) and not obj.get("choices"):
            for evt in _close_active_block_events():
                yield evt
            err = obj["error"]
            yield _sse_event(
                "error",
                {
                    "type": "error",
                    "error": {
                        "type": str(err.get("type") or err.get("code") or "api_error"),
                        "message": str(err.get("message") or "Upstream stream error"),
                    },
                },
            )
            return
        u = obj.get("usage")
        t_pt, t_ct, t_cached = _extract_timings_usage_fallback(obj.get("timings"))
        if isinstance(u, dict):
            pt = u.get("prompt_tokens")
            ct = u.get("completion_tokens")
            cached = _extract_cached_from_usage(u)
            if isinstance(pt, int) and pt > 0:
                raw_prompt_tokens = max(raw_prompt_tokens, pt)
                final_usage["input_tokens"] = max(0, raw_prompt_tokens - (cached or 0))
            if isinstance(ct, int):
                final_usage["output_tokens"] = max(final_usage["output_tokens"], ct)
            if isinstance(cached, int) and (raw_cached_tokens is None or cached > raw_cached_tokens):
                raw_cached_tokens = cached
        if isinstance(t_pt, int) and t_pt > raw_prompt_tokens:
            raw_prompt_tokens = t_pt
            final_usage["input_tokens"] = max(0, raw_prompt_tokens - (raw_cached_tokens or 0))
        if isinstance(t_ct, int) and t_ct > final_usage["output_tokens"]:
            final_usage["output_tokens"] = t_ct
        if isinstance(t_cached, int) and (raw_cached_tokens is None or (raw_cached_tokens == 0 and t_cached > 0)):
            raw_cached_tokens = max(0, min(raw_prompt_tokens, t_cached)) if raw_prompt_tokens else t_cached

        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        ch = choices[0]
        if not isinstance(ch, dict):
            continue
        if ch.get("finish_reason"):
            finish_reason = str(ch["finish_reason"])
        delta = ch.get("delta")
        if not isinstance(delta, dict):
            continue

        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            safe_r = reasoning
            rec_r: list[dict[str, str]] = []
            if r_filter is not None:
                safe_r, rec_r = r_filter.feed(reasoning)
            if safe_r:
                if open_block_kind != "thinking":
                    for evt in _close_active_block_events():
                        yield evt
                    open_block_idx = next_index
                    next_index += 1
                    open_block_kind = "thinking"
                    yield _sse_event(
                        "content_block_start",
                        {"type": "content_block_start", "index": open_block_idx, "content_block": {"type": "thinking", "thinking": ""}},
                    )
                thinking_buf.append(safe_r)
                yield _sse_event(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": open_block_idx, "delta": {"type": "thinking_delta", "thinking": safe_r}},
                )
            if rec_r:
                for evt in _emit_recovered_anthropic_tools(rec_r):
                    yield evt

        content_piece = delta.get("content")
        if isinstance(content_piece, str) and content_piece:
            safe_c = content_piece
            rec_c: list[dict[str, str]] = []
            if c_filter is not None:
                safe_c, rec_c = c_filter.feed(content_piece)
            if safe_c:
                saw_text = True
                if open_block_kind != "text":
                    for evt in _close_active_block_events():
                        yield evt
                    open_block_idx = next_index
                    next_index += 1
                    open_block_kind = "text"
                    yield _sse_event(
                        "content_block_start",
                        {"type": "content_block_start", "index": open_block_idx, "content_block": {"type": "text", "text": ""}},
                    )
                yield _sse_event(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": open_block_idx, "delta": {"type": "text_delta", "text": safe_c}},
                )
            if rec_c:
                for evt in _emit_recovered_anthropic_tools(rec_c):
                    yield evt

        tcs = delta.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                saw_tool_use = True
                tc_slot = _resolve_stream_tool_slot(tc, tool_slot_ids)
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                tc_id = str(tc.get("id") or "")
                tc_name = str(fn.get("name") or "")
                if tc_slot not in tool_slot_ids:
                    tool_slot_ids[tc_slot] = tc_id or f"toolu_{secrets.token_hex(6)}"
                elif tc_id and not tool_slot_ids[tc_slot]:
                    tool_slot_ids[tc_slot] = tc_id

                if tc_slot not in tool_announced:
                    effective_id = tc_id or tool_slot_ids[tc_slot]
                    if tc_name:
                        for evt in _announce_tool(tc_slot, effective_id, tc_name):
                            yield evt
                    else:
                        for evt in _close_active_block_events():
                            yield evt
                        tool_announced[tc_slot] = False
                        pending_tool_ids[tc_slot] = effective_id
                elif not tool_announced[tc_slot] and tc_name:
                    effective_id = tc_id or pending_tool_ids.get(tc_slot) or tool_slot_ids[tc_slot]
                    for evt in _announce_tool(tc_slot, effective_id, tc_name):
                        yield evt
                elif tool_announced[tc_slot]:
                    idx = tool_block_indices[tc_slot]
                    if open_block_idx != idx:
                        for evt in _close_active_block_events():
                            yield evt
                        open_block_idx = idx
                        open_block_kind = f"tool:{tc_slot}"

                arg_piece = fn.get("arguments")
                if isinstance(arg_piece, str) and arg_piece:
                    if tool_announced.get(tc_slot):
                        current_tool_had_delta = True
                        yield _sse_event(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": tool_block_indices[tc_slot],
                                "delta": {"type": "input_json_delta", "partial_json": arg_piece},
                            },
                        )
                    else:
                        pending_tool_args.setdefault(tc_slot, []).append(arg_piece)

    if r_filter is not None and c_filter is not None:
        rem_r, rec_r, _ = r_filter.flush(finish_reason=finish_reason)
        if rem_r:
            if open_block_kind != "thinking":
                for evt in _close_active_block_events():
                    yield evt
                open_block_idx = next_index
                next_index += 1
                open_block_kind = "thinking"
                yield _sse_event(
                    "content_block_start",
                    {"type": "content_block_start", "index": open_block_idx, "content_block": {"type": "thinking", "thinking": ""}},
                )
            thinking_buf.append(rem_r)
            yield _sse_event(
                "content_block_delta",
                {"type": "content_block_delta", "index": open_block_idx, "delta": {"type": "thinking_delta", "thinking": rem_r}},
            )
        if rec_r:
            for evt in _emit_recovered_anthropic_tools(rec_r):
                yield evt

        rem_c, rec_c, _ = c_filter.flush(finish_reason=finish_reason)
        if rem_c:
            saw_text = True
            if open_block_kind != "text":
                for evt in _close_active_block_events():
                    yield evt
                open_block_idx = next_index
                next_index += 1
                open_block_kind = "text"
                yield _sse_event(
                    "content_block_start",
                    {"type": "content_block_start", "index": open_block_idx, "content_block": {"type": "text", "text": ""}},
                )
            yield _sse_event(
                "content_block_delta",
                {"type": "content_block_delta", "index": open_block_idx, "delta": {"type": "text_delta", "text": rem_c}},
            )
        if rec_c:
            for evt in _emit_recovered_anthropic_tools(rec_c):
                yield evt

    for tc_slot in sorted(pending_tool_ids):
        for evt in _announce_tool(tc_slot, pending_tool_ids[tc_slot], ""):
            yield evt

    for evt in _close_active_block_events():
        yield evt

    if not saw_text and not saw_tool_use and next_index == 0:
        idx = next_index
        next_index += 1
        yield _sse_event("content_block_start", {"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}})
        yield _sse_event("content_block_stop", {"type": "content_block_stop", "index": idx})

    if (raw_cached_tokens is None or raw_cached_tokens == 0) and raw_prompt_tokens > 0 and resolve_cached_tokens is not None:
        inferred = await resolve_cached_tokens(raw_prompt_tokens)
        if isinstance(inferred, int) and inferred >= 0:
            raw_cached_tokens = max(0, min(raw_prompt_tokens, inferred))

    if isinstance(raw_cached_tokens, int) and raw_prompt_tokens > 0:
        bounded_cached = max(0, min(raw_prompt_tokens, raw_cached_tokens))
        final_usage["input_tokens"] = max(0, raw_prompt_tokens - bounded_cached)
        final_usage["cache_read_input_tokens"] = bounded_cached
        final_usage["cache_creation_input_tokens"] = 0

    yield _sse_event(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": _map_finish_reason_to_anthropic(finish_reason, has_tool_use=saw_tool_use), "stop_sequence": None},
            "usage": final_usage,
        },
    )
    yield _sse_event("message_stop", {"type": "message_stop"})


# ---------------------------------------------------------------------------
# OpenAI Responses API <-> vLLM / llama.cpp / Chat Completions Bidirectional Bridge
# ---------------------------------------------------------------------------

_CHAT_TOOL_NAME_MAX_LEN = 64
_RESPONSES_UNSUPPORTED_SERVER_TOOLS = {
    "web_search",
    "web_search_preview",
    "web_search_2025_08_26",
    "file_search",
    "code_interpreter",
    "computer_use_preview",
    "image_generation",
    "mcp",
}
_RESPONSES_UNSUPPORTED_HISTORY_ITEMS = {
    "web_search_call",
    "file_search_call",
    "code_interpreter_call",
    "computer_call",
    "computer_call_output",
    "image_generation_call",
    "mcp_call",
    "mcp_list_tools",
    "mcp_approval_request",
    "mcp_approval_response",
    "local_shell_call",
    "local_shell_call_output",
}
_CUSTOM_TOOL_PARAMETERS_SCHEMA = {
    "type": "object",
    "properties": {
        "input": {
            "type": "string",
            "description": "Raw free-form text input for this tool, passed through verbatim.",
        }
    },
    "required": ["input"],
    "additionalProperties": False,
}
_TOOL_SEARCH_PROXY_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Search query for tools or connectors to load."},
        "limit": {"type": "integer", "description": "Maximum number of tool groups to return."},
    },
    "required": ["query"],
}
_LLAMA_UNSUPPORTED_RESPONSES_KEYS = (
    "service_tier",
    "prompt_cache_retention",
    "include",
    "background",
    "truncation",
)


@dataclass
class ResponsesToolBridgeState:
    """Tracks reversible lowerings applied to an OpenAI /v1/responses request."""

    custom_tools: set[str] = field(default_factory=set)
    function_tools: set[str] = field(default_factory=set)
    has_tool_search: bool = False
    tool_search_proxy_name: str = "tool_search"
    namespace_tools: dict[str, tuple[str, str]] = field(default_factory=dict)
    client_reasoning: dict[str, Any] | None = None
    tool_schemas: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def active(self) -> bool:
        return bool(self.custom_tools or self.has_tool_search or self.namespace_tools)


def flatten_namespace_tool_name(namespace: str, name: str) -> str:
    """Flatten '<namespace>/<name>' into <=64-char Chat/Responses function name safely."""
    full = f"{namespace}__{name}"
    if len(full) <= _CHAT_TOOL_NAME_MAX_LEN:
        return full
    short_hash = hashlib.sha256(full.encode("utf-8")).hexdigest()[:8]
    suffix = f"__{short_hash}"
    budget = _CHAT_TOOL_NAME_MAX_LEN - len(suffix)
    out = []
    used = 0
    for ch in full:
        clen = len(ch.encode("utf-8"))
        if used + clen > budget:
            break
        out.append(ch)
        used += clen
    return "".join(out) + suffix


def _retype_tool_item_id(raw_id: Any, target_type: str) -> str:
    val = str(raw_id or "").strip()
    if target_type == "custom_tool_call":
        want = "ctc_"
    elif target_type == "tool_search_call":
        want = "tsc_"
    elif target_type == "function_call":
        want = "fc_"
    else:
        return val
    if not val:
        return f"{want}{secrets.token_hex(8)}"
    if val.startswith(want):
        return val
    for prefix in ("fc_", "ctc_", "tsc_"):
        if val.startswith(prefix):
            return f"{want}{val[len(prefix):]}"
    if target_type == "function_call" and val.startswith("fc"):
        return val
    short_hash = hashlib.md5(val.encode("utf-8", errors="replace")).hexdigest()[:12]
    return f"{want}{short_hash}" if target_type != "function_call" else ""


def _custom_tool_description(tool: dict[str, Any]) -> str:
    desc = str(tool.get("description") or "").strip()
    fmt = tool.get("format")
    if isinstance(fmt, dict):
        ftype = str(fmt.get("type") or "").strip()
        syntax = str(fmt.get("syntax") or "").strip()
        if ftype and "pass raw text" not in desc.lower():
            note = f"[Free-form text custom tool ({ftype}{f'/{syntax}' if syntax else ''}); pass raw text in 'input'.]"
            desc = f"{desc}\n{note}".strip() if desc else note
    return desc


def _stringify_tool_output_for_upstream(output_val: Any, *, allow_media_list: bool) -> Any:
    if isinstance(output_val, str):
        return output_val
    if output_val is None:
        return ""
    if allow_media_list and isinstance(output_val, list) and output_val:
        if all(
            isinstance(part, dict) and str(part.get("type") or "") in ("input_text", "input_image", "input_file")
            for part in output_val
        ):
            return output_val
    if isinstance(output_val, list):
        texts: list[str] = []
        for part in output_val:
            if isinstance(part, dict) and str(part.get("type") or "") in ("input_text", "text", "output_text"):
                texts.append(str(part.get("text") or ""))
            elif isinstance(part, str):
                texts.append(part)
            else:
                return json.dumps(output_val, ensure_ascii=False)
        return "\n".join(texts)
    return json.dumps(output_val, ensure_ascii=False)


def _extract_agent_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for p in content:
        if isinstance(p, str):
            parts.append(p)
        elif isinstance(p, dict):
            ptype = str(p.get("type") or "")
            if ptype in ("input_text", "text", "output_text"):
                parts.append(str(p.get("text") or ""))
            elif ptype == "encrypted_content":
                parts.append(str(p.get("encrypted_content") or ""))
    return "".join(parts)


def _lower_custom_tool_def(tool: dict[str, Any], bridge: ResponsesToolBridgeState) -> dict[str, Any] | None:
    name = str(tool.get("name") or "").strip()
    if not name:
        return None
    bridge.custom_tools.add(name)
    out: dict[str, Any] = {
        "type": "function",
        "name": name,
        "parameters": copy.deepcopy(_CUSTOM_TOOL_PARAMETERS_SCHEMA),
    }
    desc = _custom_tool_description(tool)
    if desc:
        out["description"] = desc
    return out


def _split_responses_tool_output(output_val: Any) -> tuple[str, list[dict[str, Any]]]:
    """Extract text string plus any input_image/image_url parts from a Responses tool output."""
    if isinstance(output_val, str):
        s_trim = output_val.strip()
        if s_trim.startswith("data:image/") and ";base64," in s_trim:
            return "[Tool output image attached below]", [{"type": "image_url", "image_url": {"url": s_trim}}]
        if s_trim.startswith(("[", "{")):
            try:
                nested = json.loads(s_trim)
                if isinstance(nested, dict) and "content" in nested:
                    nested_txt, nested_imgs = _split_responses_tool_output(nested["content"])
                    if nested_imgs:
                        return nested_txt, nested_imgs
                elif isinstance(nested, list):
                    nested_txt, nested_imgs = _split_responses_tool_output(nested)
                    if nested_imgs:
                        return nested_txt, nested_imgs
            except Exception:
                pass
        return output_val, []
    if output_val is None:
        return "", []
    if not isinstance(output_val, list):
        return json.dumps(output_val, ensure_ascii=False), []

    texts: list[str] = []
    images: list[dict[str, Any]] = []
    for part in output_val:
        if isinstance(part, str):
            if part:
                texts.append(part)
            continue
        if not isinstance(part, dict):
            texts.append(json.dumps(part, ensure_ascii=False))
            continue
        ptype = str(part.get("type") or "")
        if ptype in ("input_text", "text", "output_text"):
            txt = str(part.get("text") or "")
            if txt:
                texts.append(txt)
        elif ptype in ("input_image", "image_url"):
            img_url = part.get("image_url")
            if isinstance(img_url, str) and img_url:
                images.append({"type": "image_url", "image_url": {"url": img_url}})
                texts.append("[Tool output image attached below]")
            elif isinstance(img_url, dict) and img_url.get("url"):
                images.append({"type": "image_url", "image_url": img_url})
                texts.append("[Tool output image attached below]")
        else:
            texts.append(json.dumps(part, ensure_ascii=False))
    return "\n".join(texts), images


def adapt_responses_request_for_upstream(
    req_obj: dict[str, Any],
    *,
    engine: str | None = None,
    flatten_all_namespaces: bool = False,
    max_context_size: int | None = None,
    keep_tool_output_media: bool = False,
) -> tuple[dict[str, Any], ResponsesToolBridgeState, bool]:
    """Lower Codex custom/tool_search/namespace tools & clean private fields for vLLM/llama.cpp."""
    out = dict(req_obj)
    bridge = ResponsesToolBridgeState()
    mutated = False
    if isinstance(out.get("reasoning"), dict) and out["reasoning"]:
        bridge.client_reasoning = dict(out["reasoning"])
        r_effort_raw = out["reasoning"].get("effort")
        if r_effort_raw:
            r_eff_norm = _normalize_reasoning_effort_for_qwen(str(r_effort_raw)).strip().lower()
            if r_eff_norm not in ("none", "low", "high", "xhigh"):
                r_eff_norm = "high"
            if str(r_effort_raw).strip().lower() != r_eff_norm:
                out["reasoning"] = {**out["reasoning"], "effort": r_eff_norm}
                mutated = True

    raw_tools = out.get("tools")
    merged_tools: list[Any] = list(raw_tools) if isinstance(raw_tools, list) else []

    inp = out.get("input")
    if isinstance(inp, list):
        # 1) Lift additional_tools & completed tool_search_output discovered tools,
        #    and discover any historical custom_tool_call/tool_search_call items.
        cleaned_input_scan: list[Any] = []
        existing_sig_keys: set[tuple[str, str]] = set()
        for t in merged_tools:
            if isinstance(t, dict) and t.get("name"):
                existing_sig_keys.add((str(t.get("type") or ""), str(t["name"])))

        for item in inp:
            if not isinstance(item, dict):
                cleaned_input_scan.append(item)
                continue
            itype = str(item.get("type") or "").strip()
            if itype == "additional_tools":
                add_list = item.get("tools")
                if isinstance(add_list, list):
                    for at in add_list:
                        if isinstance(at, dict):
                            key = (str(at.get("type") or ""), str(at.get("name") or ""))
                            if not key[1] or key not in existing_sig_keys:
                                if key[1]:
                                    existing_sig_keys.add(key)
                                merged_tools.append(at)
                mutated = True
                continue
            if itype == "custom_tool_call":
                cname = str(item.get("name") or "").strip()
                if cname:
                    bridge.custom_tools.add(cname)
            elif itype in ("tool_search_call", "tool_search_output"):
                bridge.has_tool_search = True
                if itype == "tool_search_output":
                    status = str(item.get("status") or "").strip()
                    disc = item.get("tools")
                    if (not status or status == "completed") and isinstance(disc, list):
                        for dt in disc:
                            if not isinstance(dt, dict):
                                continue
                            dtype = str(dt.get("type") or "").strip()
                            dname = str(dt.get("name") or "").strip()
                            if dtype in ("function", "custom", "namespace") and dname:
                                if (dtype, dname) not in existing_sig_keys:
                                    existing_sig_keys.add((dtype, dname))
                                    merged_tools.append(dt)
                                    mutated = True
            cleaned_input_scan.append(item)
        if len(cleaned_input_scan) != len(inp):
            out["input"] = cleaned_input_scan
            inp = cleaned_input_scan

    # Scan declared function/custom names so tool_search proxy never collides
    declared_fn_or_custom: set[str] = set()
    for raw_t in merged_tools:
        if isinstance(raw_t, dict):
            tt = str(raw_t.get("type") or "").strip()
            tn = str(raw_t.get("name") or "").strip()
            if tt == "function" and tn:
                bridge.function_tools.add(tn)
                declared_fn_or_custom.add(tn)
            elif tt == "custom" and tn:
                declared_fn_or_custom.add(tn)
            elif tt == "tool_search":
                bridge.has_tool_search = True

    if bridge.has_tool_search and "tool_search" in declared_fn_or_custom:
        bridge.tool_search_proxy_name = "__codex_tool_search"

    # 2) Lower & filter tools[]
    lowered_tools: list[dict[str, Any]] = []
    seen_tool_search = False
    should_flatten_ns = flatten_all_namespaces or (engine == "llama_cpp_gguf")

    for raw_t in merged_tools:
        if not isinstance(raw_t, dict):
            mutated = True
            continue
        ttype = str(raw_t.get("type") or "").strip()
        if ttype == "function":
            tcopy = dict(raw_t)
            if "defer_loading" in tcopy:
                tcopy.pop("defer_loading", None)
                mutated = True
            # Normalize nested {"type":"function","function":{...}} -> flat if needed by Responses API
            if isinstance(tcopy.get("function"), dict) and not tcopy.get("name"):
                fn_d = tcopy.pop("function")
                tcopy["name"] = fn_d.get("name", "")
                if fn_d.get("description"):
                    tcopy["description"] = fn_d["description"]
                tcopy["parameters"] = fn_d.get("parameters") or {"type": "object", "properties": {}}
                mutated = True
            if tcopy.get("name"):
                bridge.function_tools.add(str(tcopy["name"]))
                lowered_tools.append(tcopy)
        elif ttype == "custom":
            lt = _lower_custom_tool_def(raw_t, bridge)
            if lt is not None:
                lowered_tools.append(lt)
            mutated = True
        elif ttype == "tool_search":
            bridge.has_tool_search = True
            if not seen_tool_search:
                seen_tool_search = True
                lowered_tools.append(
                    {
                        "type": "function",
                        "name": bridge.tool_search_proxy_name,
                        "description": "Search and load Codex tools, plugins, connectors, and MCP namespaces for the current task.",
                        "parameters": copy.deepcopy(_TOOL_SEARCH_PROXY_SCHEMA),
                    }
                )
            mutated = True
        elif ttype == "namespace":
            ns_name = str(raw_t.get("name") or "").strip()
            children = raw_t.get("tools") if isinstance(raw_t.get("tools"), list) else raw_t.get("children")
            if not ns_name or not isinstance(children, list) or not children:
                mutated = True
                continue
            has_custom_child = any(isinstance(c, dict) and c.get("type") == "custom" for c in children)
            if should_flatten_ns or has_custom_child:
                for ch in children:
                    if not isinstance(ch, dict):
                        continue
                    ctype = str(ch.get("type") or "").strip()
                    cname = str(ch.get("name") or "").strip()
                    if not cname:
                        continue
                    flat = flatten_namespace_tool_name(ns_name, cname)
                    if ctype == "custom":
                        bridge.custom_tools.add(flat)
                        lt = _lower_custom_tool_def({**ch, "name": flat}, bridge)
                        if lt is not None:
                            lowered_tools.append(lt)
                    elif ctype == "function":
                        fcopy = dict(ch)
                        fcopy.pop("defer_loading", None)
                        fcopy["type"] = "function"
                        fcopy["name"] = flat
                        bridge.namespace_tools[flat] = (ns_name, cname)
                        lowered_tools.append(fcopy)
                mutated = True
            else:
                clean_children = []
                for ch in children:
                    if isinstance(ch, dict) and ch.get("type") == "function" and ch.get("name"):
                        ch_copy = dict(ch)
                        if "defer_loading" in ch_copy:
                            ch_copy.pop("defer_loading", None)
                            mutated = True
                        clean_children.append(ch_copy)
                if clean_children:
                    ns_copy = dict(raw_t)
                    ns_copy.pop("defer_loading", None)
                    ns_copy.pop("children", None)
                    ns_copy["tools"] = clean_children
                    lowered_tools.append(ns_copy)
        elif ttype in _RESPONSES_UNSUPPORTED_SERVER_TOOLS or ttype.startswith(("web_search", "mcp", "computer_use")):
            mutated = True
            continue
        else:
            mutated = True

    if lowered_tools:
        if out.get("tools") != lowered_tools:
            out["tools"] = lowered_tools
            mutated = True
    elif "tools" in out:
        out.pop("tools", None)
        mutated = True

    # 3) Normalize tool_choice (shallow copy dict before mutating)
    tc = out.get("tool_choice")
    surviving_names = {
        str(t.get("name") or "") for t in lowered_tools if isinstance(t, dict) and t.get("name")
    } | {str(t.get("name") or "") for t in lowered_tools if isinstance(t, dict) and t.get("type") == "namespace"}
    if not lowered_tools:
        if "tool_choice" in out:
            out.pop("tool_choice", None)
            mutated = True
    elif isinstance(tc, dict):
        tc_copy = dict(tc)
        tc_type = str(tc_copy.get("type") or "").strip()
        if tc_type == "custom":
            tc_copy["type"] = "function"
            out["tool_choice"] = tc_copy
            mutated = True
        elif tc_type == "tool_search":
            out["tool_choice"] = {"type": "function", "name": bridge.tool_search_proxy_name}
            mutated = True
        elif tc_type == "namespace" and should_flatten_ns:
            out["tool_choice"] = "auto"
            mutated = True
        elif tc_copy.get("namespace") and tc_copy.get("name"):
            flat = flatten_namespace_tool_name(str(tc_copy["namespace"]), str(tc_copy["name"]))
            if flat in bridge.namespace_tools:
                tc_copy["name"] = flat
                tc_copy.pop("namespace", None)
                out["tool_choice"] = tc_copy
                mutated = True
        elif tc_type not in ("function", "namespace", "allowed_tools", "") or (
            tc_type == "function" and tc_copy.get("name") and str(tc_copy["name"]) not in surviving_names
        ):
            out.pop("tool_choice", None)
            mutated = True

    # 4) Rewrite & sanitize input[]
    if isinstance(inp, list):
        allow_media_list = keep_tool_output_media or (engine != "llama_cpp_gguf")
        new_inp: list[Any] = []
        for item in inp:
            if not isinstance(item, dict):
                new_inp.append(item)
                continue
            icopy = dict(item)
            if "internal_chat_message_metadata_passthrough" in icopy:
                icopy.pop("internal_chat_message_metadata_passthrough", None)
                mutated = True

            itype = str(icopy.get("type") or "").strip()
            if itype in _RESPONSES_UNSUPPORTED_HISTORY_ITEMS:
                mutated = True
                continue
            if itype == "custom_tool_call":
                cname = str(icopy.get("name") or "").strip()
                if cname:
                    bridge.custom_tools.add(cname)
                fc_id = _retype_tool_item_id(icopy.get("id"), "function_call")
                new_fc: dict[str, Any] = {
                    "type": "function_call",
                    "call_id": str(icopy.get("call_id") or icopy.get("id") or f"call_{secrets.token_hex(6)}"),
                    "name": cname,
                    "arguments": json.dumps({"input": str(icopy.get("input") or "")}, ensure_ascii=False),
                    "status": str(icopy.get("status") or "completed"),
                }
                if fc_id:
                    new_fc["id"] = fc_id
                new_inp.append(new_fc)
                mutated = True
                continue
            if itype == "custom_tool_call_output":
                new_fco: dict[str, Any] = {
                    "type": "function_call_output",
                    "call_id": str(icopy.get("call_id") or ""),
                    "output": _stringify_tool_output_for_upstream(icopy.get("output"), allow_media_list=allow_media_list),
                }
                new_inp.append(new_fco)
                mutated = True
                continue
            if itype == "tool_search_call":
                bridge.has_tool_search = True
                raw_args = icopy.get("arguments")
                if raw_args is None:
                    args_str = "{}"
                elif isinstance(raw_args, str):
                    args_str = raw_args or "{}"
                else:
                    args_str = json.dumps(raw_args, ensure_ascii=False)
                fc_id = _retype_tool_item_id(icopy.get("id"), "function_call")
                new_ts: dict[str, Any] = {
                    "type": "function_call",
                    "call_id": str(icopy.get("call_id") or icopy.get("id") or f"call_{secrets.token_hex(6)}"),
                    "name": bridge.tool_search_proxy_name,
                    "arguments": args_str,
                    "status": str(icopy.get("status") or "completed"),
                }
                if fc_id:
                    new_ts["id"] = fc_id
                new_inp.append(new_ts)
                mutated = True
                continue
            if itype == "tool_search_output":
                bridge.has_tool_search = True
                if "output" in icopy and icopy["output"] is not None:
                    out_val = _stringify_tool_output_for_upstream(icopy["output"], allow_media_list=False)
                elif "tools" in icopy and icopy["tools"] is not None:
                    out_val = json.dumps(icopy["tools"], ensure_ascii=False)
                else:
                    out_val = "[]"
                new_inp.append(
                    {
                        "type": "function_call_output",
                        "call_id": str(icopy.get("call_id") or ""),
                        "output": str(out_val),
                    }
                )
                mutated = True
                continue
            if itype == "function_call":
                ns = str(icopy.get("namespace") or "").strip()
                fn_name = str(icopy.get("name") or "").strip()
                if ns and fn_name:
                    flat = flatten_namespace_tool_name(ns, fn_name)
                    if flat in bridge.namespace_tools:
                        icopy["name"] = flat
                        icopy.pop("namespace", None)
                        mutated = True
            elif itype == "function_call_output":
                norm_out = _stringify_tool_output_for_upstream(icopy.get("output"), allow_media_list=allow_media_list)
                if norm_out != icopy.get("output"):
                    icopy["output"] = norm_out
                    mutated = True
            elif itype == "agent_message":
                agent_txt = _extract_agent_message_text(icopy.get("content"))
                if agent_txt:
                    new_inp.append(
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": agent_txt}],
                        }
                    )
                mutated = True
                continue

            new_inp.append(icopy)

        # Remove orphan function_call_output items when stateless (no previous_response_id)
        if not out.get("previous_response_id"):
            call_ids: set[str] = set()
            ref_ids: set[str] = set()
            for item in new_inp:
                if not isinstance(item, dict):
                    continue
                it = str(item.get("type") or "")
                if it == "item_reference" and item.get("id"):
                    ref_ids.add(str(item["id"]))
                elif it == "function_call":
                    for k in ("call_id", "id"):
                        if item.get(k):
                            call_ids.add(str(item[k]))
            filtered_inp: list[Any] = []
            for item in new_inp:
                if isinstance(item, dict) and item.get("type") == "function_call_output":
                    cid = str(item.get("call_id") or "").strip()
                    if not cid and item.get("name"):
                        filtered_inp.append(item)
                    elif cid and (cid in call_ids or cid in ref_ids):
                        filtered_inp.append(item)
                    else:
                        mutated = True
                        continue
                else:
                    filtered_inp.append(item)
            new_inp = filtered_inp

        out["input"] = new_inp

    # 5) Engine-specific top-level fields & context clamping
    raw_max_out = out.get("max_output_tokens")
    if isinstance(raw_max_out, int) and raw_max_out > 0:
        clamped = _clamp_max_tokens_by_context(raw_max_out, max_context_size)
        if clamped != raw_max_out:
            out["max_output_tokens"] = clamped
            mutated = True
    else:
        out["max_output_tokens"] = _default_safe_max_output_tokens(max_context_size)
        mutated = True

    if engine == "llama_cpp_gguf":
        if out.get("store") is True and not out.get("previous_response_id"):
            out["store"] = False
            mutated = True
        for k in _LLAMA_UNSUPPORTED_RESPONSES_KEYS:
            if k in out:
                out.pop(k, None)
                mutated = True

    schemas: dict[str, dict[str, Any]] = {}
    schemas.update(extract_tool_parameter_schemas({"tools": merged_tools}))
    schemas.update(extract_tool_parameter_schemas({"tools": lowered_tools}))
    for cname in bridge.custom_tools:
        schemas.setdefault(cname, {"type": "object", "properties": {"input": {"type": "string"}}})
    if bridge.has_tool_search:
        schemas.setdefault(
            bridge.tool_search_proxy_name,
            {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}},
        )
    bridge.tool_schemas = schemas

    return out, bridge, mutated


def _resolve_restored_tool_kind(name: str, bridge: ResponsesToolBridgeState) -> tuple[str, Any]:
    """Return ('function', name) | ('custom', custom_name) | ('tool_search', '') | ('namespace', (ns, orig_name))."""
    if name in bridge.function_tools:
        return "function", name
    if name in bridge.custom_tools:
        return "custom", name
    if bridge.has_tool_search and name == bridge.tool_search_proxy_name:
        return "tool_search", ""
    if name in bridge.namespace_tools:
        return "namespace", bridge.namespace_tools[name]
    # Recover hallucinated namespace prefix on custom tools (e.g. functions__apply_patch)
    if bridge.custom_tools and bridge.namespace_tools:
        namespaces = {ns for ns, _ in bridge.namespace_tools.values()}
        matched = [
            cname
            for cname in bridge.custom_tools
            for ns in namespaces
            if flatten_namespace_tool_name(ns, cname) == name
        ]
        unique_matches = set(matched)
        if len(unique_matches) == 1:
            return "custom", next(iter(unique_matches))
    return "function", name


def extract_custom_tool_input(arguments: str) -> str:
    """Extract raw free-form text from lowered custom tool JSON arguments."""
    trimmed = arguments.strip()
    if not trimmed:
        return ""
    try:
        parsed = json.loads(trimmed)
    except Exception:
        return arguments
    if isinstance(parsed, dict):
        if "input" in parsed and isinstance(parsed["input"], str):
            return parsed["input"]
        if not parsed:
            return ""
    return arguments


def _parse_tool_search_args(arguments: str) -> Any:
    trimmed = arguments.strip()
    if not trimmed:
        return {}
    try:
        return json.loads(trimmed)
    except Exception:
        return arguments


def _restore_response_output_list(output_items: list[Any], bridge: ResponsesToolBridgeState) -> bool:
    changed = False
    for idx, item in enumerate(output_items):
        if not isinstance(item, dict) or item.get("type") != "function_call":
            continue
        name = str(item.get("name") or "")
        kind, payload_meta = _resolve_restored_tool_kind(name, bridge)
        if kind == "custom":
            raw_args = item.get("arguments", "")
            args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
            restored_item: dict[str, Any] = {
                "id": _retype_tool_item_id(item.get("id"), "custom_tool_call"),
                "type": "custom_tool_call",
                "status": str(item.get("status") or "completed"),
                "call_id": str(item.get("call_id") or ""),
                "name": str(payload_meta),
                "input": extract_custom_tool_input(args_str),
            }
            output_items[idx] = restored_item
            changed = True
        elif kind == "tool_search":
            raw_args = item.get("arguments", "{}")
            args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
            restored_item = {
                "id": _retype_tool_item_id(item.get("id"), "tool_search_call"),
                "type": "tool_search_call",
                "status": str(item.get("status") or "completed"),
                "call_id": str(item.get("call_id") or ""),
                "execution": "client",
                "arguments": _parse_tool_search_args(args_str),
            }
            output_items[idx] = restored_item
            changed = True
        elif kind == "namespace":
            ns, orig_name = payload_meta
            item["name"] = orig_name
            item["namespace"] = ns
            changed = True
    return changed


def _restore_response_object_in_place(obj: dict[str, Any], bridge: ResponsesToolBridgeState) -> bool:
    changed = False
    out = obj.get("output")
    if isinstance(out, list) and _restore_response_output_list(out, bridge):
        changed = True
    resp = obj.get("response")
    if isinstance(resp, dict) and isinstance(resp.get("output"), list):
        if _restore_response_output_list(resp["output"], bridge):
            changed = True
    return changed


def _maybe_inject_responses_usage_cache(
    obj: dict[str, Any],
    cached_tokens: int | None,
) -> bool:
    """Write resolved cached_tokens and normalize Codex Responses usage detail structs."""
    if not isinstance(obj, dict):
        return False
    targets: list[dict[str, Any]] = []
    if isinstance(obj.get("usage"), dict):
        targets.append(obj["usage"])
    resp = obj.get("response")
    if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
        targets.append(resp["usage"])
    changed = False
    for u in targets:
        out_det = u.get("output_tokens_details")
        if not isinstance(out_det, dict):
            u["output_tokens_details"] = {"reasoning_tokens": 0}
            changed = True
        elif not isinstance(out_det.get("reasoning_tokens"), int):
            out_det["reasoning_tokens"] = 0
            changed = True

        in_det = u.get("input_tokens_details")
        cur = _extract_cached_from_usage(u)
        if not isinstance(in_det, dict):
            u["input_tokens_details"] = {"cached_tokens": max(0, cur or 0)}
            changed = True
        elif not isinstance(in_det.get("cached_tokens"), int):
            in_det["cached_tokens"] = max(0, cur or 0)
            changed = True

        if cached_tokens is None:
            continue
        if isinstance(cur, int) and cur > 0:
            continue
        in_tok = u.get("input_tokens") if isinstance(u.get("input_tokens"), int) else u.get("prompt_tokens")
        if not isinstance(in_tok, int) or in_tok <= 0:
            continue
        val = max(0, min(in_tok, cached_tokens))
        det = u["input_tokens_details"]
        if det.get("cached_tokens") != val:
            det["cached_tokens"] = val
            changed = True
    return changed


def _recover_native_responses_embedded_tools(
    obj: dict[str, Any],
    bridge: ResponsesToolBridgeState,
) -> bool:
    """Extract embedded XML/JSON <tool_call> blocks from native /v1/responses output items."""
    tool_schemas = bridge.tool_schemas
    if not tool_schemas:
        return False
    changed = False
    targets: list[dict[str, Any]] = [obj]
    if isinstance(obj.get("response"), dict):
        targets.append(obj["response"])

    for target in targets:
        output = target.get("output")
        if not isinstance(output, list) or not output:
            continue
        new_output: list[dict[str, Any]] = []
        recovered_items: list[dict[str, Any]] = []
        removed_or_cleaned_msg = False
        existing_calls = {
            (str(it.get("name") or ""), str(it.get("arguments") or it.get("input") or ""))
            for it in output
            if isinstance(it, dict) and it.get("type") in ("function_call", "custom_tool_call", "tool_search_call")
        }
        visible_text_parts: list[str] = []

        for item in output:
            if not isinstance(item, dict):
                new_output.append(item)
                continue
            itype = str(item.get("type") or "")
            if itype == "reasoning":
                item_changed = False
                for field_name in ("summary", "content"):
                    entries = item.get(field_name)
                    if not isinstance(entries, list):
                        continue
                    cleaned_entries = []
                    for entry in entries:
                        if not isinstance(entry, dict) or not isinstance(entry.get("text"), str):
                            cleaned_entries.append(entry)
                            continue
                        cleaned_txt, recs = extract_embedded_tool_calls(entry["text"], tool_schemas)
                        if recs:
                            item_changed = True
                            for rec in recs:
                                sig = (rec["name"], rec["arguments"])
                                if sig not in existing_calls:
                                    existing_calls.add(sig)
                                    recovered_items.append(
                                        {
                                            "id": f"fc_{secrets.token_hex(8)}",
                                            "type": "function_call",
                                            "status": "completed",
                                            "call_id": f"call_{secrets.token_hex(6)}",
                                            "name": rec["name"],
                                            "arguments": rec["arguments"],
                                        }
                                    )
                            if cleaned_txt:
                                entry_copy = dict(entry)
                                entry_copy["text"] = cleaned_txt
                                cleaned_entries.append(entry_copy)
                        else:
                            cleaned_entries.append(entry)
                    if item_changed:
                        item[field_name] = cleaned_entries
                has_text = any(
                    isinstance(item.get(fn), list)
                    and any(isinstance(e, dict) and str(e.get("text") or "").strip() for e in item[fn])
                    for fn in ("summary", "content")
                )
                if item_changed:
                    changed = True
                    if not has_text:
                        continue
                new_output.append(item)
            elif itype == "message":
                content = item.get("content")
                if isinstance(content, list):
                    item_changed = False
                    cleaned_parts = []
                    for part in content:
                        if not isinstance(part, dict) or not isinstance(part.get("text"), str):
                            cleaned_parts.append(part)
                            continue
                        cleaned_txt, recs = extract_embedded_tool_calls(part["text"], tool_schemas)
                        if recs:
                            item_changed = True
                            for rec in recs:
                                sig = (rec["name"], rec["arguments"])
                                if sig not in existing_calls:
                                    existing_calls.add(sig)
                                    recovered_items.append(
                                        {
                                            "id": f"fc_{secrets.token_hex(8)}",
                                            "type": "function_call",
                                            "status": "completed",
                                            "call_id": f"call_{secrets.token_hex(6)}",
                                            "name": rec["name"],
                                            "arguments": rec["arguments"],
                                        }
                                    )
                            if cleaned_txt:
                                part_copy = dict(part)
                                part_copy["text"] = cleaned_txt
                                cleaned_parts.append(part_copy)
                                visible_text_parts.append(cleaned_txt)
                        else:
                            cleaned_parts.append(part)
                            visible_text_parts.append(part["text"])
                    if item_changed:
                        changed = True
                        removed_or_cleaned_msg = True
                        if not cleaned_parts:
                            continue
                        item["content"] = cleaned_parts
                new_output.append(item)
            else:
                new_output.append(item)

        if recovered_items:
            new_output.extend(recovered_items)
            target["output"] = new_output
            if removed_or_cleaned_msg and isinstance(target.get("output_text"), str):
                target["output_text"] = "\n".join(visible_text_parts)
            changed = True
        elif removed_or_cleaned_msg:
            target["output"] = new_output
            if isinstance(target.get("output_text"), str):
                target["output_text"] = "\n".join(visible_text_parts)
            changed = True
    return changed


def restore_responses_json_payload(
    payload: bytes,
    bridge: ResponsesToolBridgeState,
    *,
    inferred_cached_tokens: int | None = None,
) -> bytes:
    """Restore lowered custom/tool_search/namespace calls, recover embedded XML tools, and inject cached_tokens."""
    if (
        not payload
        or (
            not bridge.active
            and not bridge.tool_schemas
            and inferred_cached_tokens is None
            and b'"timings"' not in payload
        )
    ):
        return payload
    try:
        obj = json.loads(payload)
    except Exception:
        return payload
    if not isinstance(obj, dict):
        return payload
    changed = False
    if bridge.tool_schemas and _recover_native_responses_embedded_tools(obj, bridge):
        changed = True
    if bridge.active and _restore_response_object_in_place(obj, bridge):
        changed = True
    _t_pt, _t_ct, t_cached = _extract_timings_usage_fallback(obj.get("timings"))
    eff_cached = t_cached if (isinstance(t_cached, int) and t_cached > 0) else inferred_cached_tokens
    if _maybe_inject_responses_usage_cache(obj, eff_cached):
        changed = True
    if not changed:
        return payload
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


class _IncrementalJsonStringFieldExtractor:
    """Incrementally extracts the 'input' string value from a streaming JSON object like '{"input":"..."}'."""

    def __init__(self) -> None:
        self._buf = ""
        self._pos = 0
        self._state = "INIT"  # INIT | IN_STRING | ESCAPE | HEX | DONE | FALLBACK
        self._hex_buf = ""
        self._high_surrogate: int | None = None
        self.emitted_text: list[str] = []

    def feed(self, chunk: str) -> str:
        if not chunk or self._state in ("DONE", "FALLBACK"):
            return ""
        self._buf += chunk
        out: list[str] = []

        if self._state == "INIT":
            stripped = self._buf.lstrip()
            if not stripped:
                return ""
            if not stripped.startswith("{"):
                self._state = "FALLBACK"
                return ""
            # Locate `"input"` key followed by `:` and opening `"`
            idx = 1
            n = len(stripped)
            while idx < n and stripped[idx].isspace():
                idx += 1
            if n - idx < 9:
                # Wait for more bytes unless clearly not `"input"`
                expected = '"input"'
                part = stripped[idx:]
                if not expected.startswith(part) and not part.startswith(expected):
                    self._state = "FALLBACK"
                return ""
            if not stripped.startswith('"input"', idx):
                self._state = "FALLBACK"
                return ""
            idx += 7
            while idx < n and stripped[idx].isspace():
                idx += 1
            if idx >= n:
                return ""
            if stripped[idx] != ":":
                self._state = "FALLBACK"
                return ""
            idx += 1
            while idx < n and stripped[idx].isspace():
                idx += 1
            if idx >= n:
                return ""
            if stripped[idx] != '"':
                self._state = "FALLBACK"
                return ""
            self._buf = stripped[idx + 1 :]
            self._pos = 0
            self._state = "IN_STRING"

        while self._pos < len(self._buf) and self._state in ("IN_STRING", "ESCAPE", "HEX"):
            ch = self._buf[self._pos]
            self._pos += 1
            if self._state == "IN_STRING":
                if ch == '"':
                    self._state = "DONE"
                    break
                if ch == "\\":
                    self._state = "ESCAPE"
                    continue
                if self._high_surrogate is not None:
                    out.append(chr(self._high_surrogate))
                    self._high_surrogate = None
                out.append(ch)
            elif self._state == "ESCAPE":
                simple = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
                if ch in simple:
                    if self._high_surrogate is not None:
                        out.append(chr(self._high_surrogate))
                        self._high_surrogate = None
                    out.append(simple[ch])
                    self._state = "IN_STRING"
                elif ch == "u":
                    self._hex_buf = ""
                    self._state = "HEX"
                else:
                    out.append(ch)
                    self._state = "IN_STRING"
            elif self._state == "HEX":
                self._hex_buf += ch
                if len(self._hex_buf) == 4:
                    try:
                        code = int(self._hex_buf, 16)
                    except Exception:
                        code = 0xFFFD
                    if 0xD800 <= code <= 0xDBFF:
                        if self._high_surrogate is not None:
                            out.append(chr(self._high_surrogate))
                        self._high_surrogate = code
                    elif 0xDC00 <= code <= 0xDFFF and self._high_surrogate is not None:
                        combined = 0x10000 + ((self._high_surrogate - 0xD800) << 10) + (code - 0xDC00)
                        out.append(chr(combined))
                        self._high_surrogate = None
                    else:
                        if self._high_surrogate is not None:
                            out.append(chr(self._high_surrogate))
                            self._high_surrogate = None
                        out.append(chr(code))
                    self._state = "IN_STRING"

        piece = "".join(out)
        if piece:
            self.emitted_text.append(piece)
        return piece

    def current_emitted(self) -> str:
        return "".join(self.emitted_text)


async def iter_restore_responses_sse(
    byte_iter: AsyncIterator[bytes],
    bridge: ResponsesToolBridgeState,
    *,
    resolve_cached_tokens: CacheTokensResolver | None = None,
) -> AsyncIterator[bytes]:
    """Stream-restore custom/tool_search/namespace calls, recover embedded XML tools, and inject cached_tokens in Responses SSE."""
    if not bridge.active and not bridge.tool_schemas and resolve_cached_tokens is None:
        async for chunk in byte_iter:
            if chunk:
                yield chunk
        return

    calls_by_key: dict[str, dict[str, Any]] = {}
    calls_by_out: dict[int, dict[str, Any]] = {}
    seq_next: int | None = None
    next_out_idx = 0
    seen_native_tool = False
    item_filters: dict[str, _StreamingEmbeddedToolCallFilter] = {}
    synth_items: list[dict[str, Any]] = []
    emitted_synth_sigs: set[tuple[str, str]] = set()

    def _emit_sse(event_name: str | None, obj: dict[str, Any]) -> bytes:
        nonlocal seq_next
        ev = event_name or str(obj.get("type") or "message")
        if event_name and "type" not in obj:
            obj = {"type": event_name, **obj}
        if "sequence_number" in obj:
            if seq_next is None:
                seq_next = int(obj["sequence_number"])
            else:
                obj["sequence_number"] = seq_next
            seq_next += 1
        elif seq_next is not None:
            obj["sequence_number"] = seq_next
            seq_next += 1
        return _sse_event(ev, obj)

    def _emit_synth_tool_calls(recs: list[dict[str, str]]) -> list[bytes]:
        nonlocal next_out_idx
        evts: list[bytes] = []
        for rec in recs:
            raw_name = rec["name"]
            raw_args = rec["arguments"]
            sig = (raw_name, raw_args)
            if sig in emitted_synth_sigs:
                continue
            emitted_synth_sigs.add(sig)
            out_idx = next_out_idx
            next_out_idx += 1
            call_id = f"call_{secrets.token_hex(6)}"
            fc_item: dict[str, Any] = {
                "id": f"fc_{secrets.token_hex(8)}",
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": raw_name,
                "arguments": raw_args,
            }
            if bridge.active:
                kind, meta = _resolve_restored_tool_kind(raw_name, bridge)
                if kind == "custom":
                    cid = _retype_tool_item_id(fc_item["id"], "custom_tool_call")
                    inp_txt = extract_custom_tool_input(raw_args)
                    added_item = {"id": cid, "type": "custom_tool_call", "status": "in_progress", "call_id": call_id, "name": str(meta), "input": ""}
                    done_item = {"id": cid, "type": "custom_tool_call", "status": "completed", "call_id": call_id, "name": str(meta), "input": inp_txt}
                    evts.append(_emit_sse("response.output_item.added", {"output_index": out_idx, "item": added_item}))
                    if inp_txt:
                        evts.append(_emit_sse("response.custom_tool_call_input.delta", {"item_id": cid, "output_index": out_idx, "delta": inp_txt}))
                    evts.append(_emit_sse("response.custom_tool_call_input.done", {"item_id": cid, "output_index": out_idx, "call_id": call_id, "name": str(meta), "input": inp_txt}))
                    evts.append(_emit_sse("response.output_item.done", {"output_index": out_idx, "item": done_item}))
                    synth_items.append(done_item)
                    continue
                if kind == "tool_search":
                    cid = _retype_tool_item_id(fc_item["id"], "tool_search_call")
                    parsed_ts = _parse_tool_search_args(raw_args)
                    added_item = {"id": cid, "type": "tool_search_call", "status": "in_progress", "call_id": call_id, "execution": "client", "arguments": {}}
                    done_item = {"id": cid, "type": "tool_search_call", "status": "completed", "call_id": call_id, "execution": "client", "arguments": parsed_ts}
                    evts.append(_emit_sse("response.output_item.added", {"output_index": out_idx, "item": added_item}))
                    evts.append(_emit_sse("response.output_item.done", {"output_index": out_idx, "item": done_item}))
                    synth_items.append(done_item)
                    continue
                if kind == "namespace":
                    ns, orig_name = meta
                    fc_item["name"] = orig_name
                    fc_item["namespace"] = ns
            added_fc = {**fc_item, "status": "in_progress", "arguments": ""}
            evts.append(_emit_sse("response.output_item.added", {"output_index": out_idx, "item": added_fc}))
            evts.append(_emit_sse("response.function_call_arguments.delta", {"item_id": fc_item["id"], "output_index": out_idx, "delta": raw_args}))
            evts.append(_emit_sse("response.function_call_arguments.done", {"item_id": fc_item["id"], "output_index": out_idx, "arguments": raw_args}))
            evts.append(_emit_sse("response.output_item.done", {"output_index": out_idx, "item": fc_item}))
            synth_items.append(fc_item)
        return evts

    def _flush_all_filters() -> list[bytes]:
        evts: list[bytes] = []
        for fkey in list(item_filters):
            flt = item_filters.pop(fkey)
            safe_rem, recs, _ = flt.flush()
            if safe_rem:
                kind, iid = fkey.split(":", 1)
                if kind == "r":
                    evts.append(_emit_sse("response.reasoning_summary_text.delta", {"item_id": iid, "output_index": max(0, next_out_idx - 1), "summary_index": 0, "delta": safe_rem}))
                else:
                    evts.append(_emit_sse("response.output_text.delta", {"item_id": iid, "output_index": max(0, next_out_idx - 1), "content_index": 0, "delta": safe_rem, "logprobs": []}))
            if recs:
                evts.extend(_emit_synth_tool_calls(recs))
        return evts

    def _lookup_call(obj: dict[str, Any]) -> dict[str, Any] | None:
        item_id = str(obj.get("item_id") or "")
        if item_id and item_id in calls_by_key:
            return calls_by_key[item_id]
        call_id = str(obj.get("call_id") or "")
        if call_id and call_id in calls_by_key:
            return calls_by_key[call_id]
        out_idx = obj.get("output_index")
        if isinstance(out_idx, int) and out_idx in calls_by_out:
            return calls_by_out[out_idx]
        return None

    async def _maybe_enrich_terminal_cache(obj: dict[str, Any]) -> bool:
        resp = obj.get("response")
        u = resp.get("usage") if (isinstance(resp, dict) and isinstance(resp.get("usage"), dict)) else obj.get("usage")
        if not isinstance(u, dict):
            return False
        existing_c = _extract_cached_from_usage(u)
        if isinstance(existing_c, int) and existing_c > 0:
            return False
        in_tok = u.get("input_tokens") if isinstance(u.get("input_tokens"), int) else u.get("prompt_tokens")
        if not isinstance(in_tok, int) or in_tok <= 0:
            return False
        _t_pt, _t_ct, t_cached = _extract_timings_usage_fallback(obj.get("timings"))
        if isinstance(t_cached, int) and t_cached > 0:
            return _maybe_inject_responses_usage_cache(obj, t_cached)
        if resolve_cached_tokens is not None:
            inferred = await resolve_cached_tokens(in_tok)
            if isinstance(inferred, int) and inferred >= 0:
                return _maybe_inject_responses_usage_cache(obj, inferred)
        return False

    async def _process_event(event_hint: str | None, payload_str: str) -> list[bytes]:
        nonlocal next_out_idx, seen_native_tool
        try:
            obj = json.loads(payload_str)
        except Exception:
            raw_line = f"{f'event: {event_hint}\n' if event_hint else ''}data: {payload_str}\n\n".encode("utf-8")
            return [raw_line]
        if not isinstance(obj, dict):
            return [f"data: {payload_str}\n\n".encode("utf-8")]

        etype = str(obj.get("type") or event_hint or "")
        if isinstance(obj.get("output_index"), int):
            next_out_idx = max(next_out_idx, obj["output_index"] + 1)

        if etype in ("response.created", "response.in_progress", "response.completed", "response.incomplete", "response.done", "response.failed"):
            pre_evts: list[bytes] = []
            if etype in ("response.completed", "response.incomplete", "response.done"):
                if bridge.tool_schemas and not seen_native_tool:
                    pre_evts.extend(_flush_all_filters())
                if bridge.tool_schemas:
                    _recover_native_responses_embedded_tools(obj, bridge)
                if bridge.active:
                    _restore_response_object_in_place(obj, bridge)
                if synth_items and isinstance(obj.get("response"), dict) and isinstance(obj["response"].get("output"), list):
                    existing_sigs = {
                        (str(it.get("name") or ""), str(it.get("arguments") or it.get("input") or ""))
                        for it in obj["response"]["output"]
                        if isinstance(it, dict) and it.get("type") in ("function_call", "custom_tool_call", "tool_search_call")
                    }
                    for sit in synth_items:
                        sig = (str(sit.get("name") or ""), str(sit.get("arguments") or sit.get("input") or ""))
                        if sig not in existing_sigs:
                            obj["response"]["output"].append(sit)
                            existing_sigs.add(sig)
            elif bridge.active:
                _restore_response_object_in_place(obj, bridge)
            if bridge.client_reasoning and isinstance(obj.get("response"), dict) and not obj["response"].get("reasoning"):
                obj["response"]["reasoning"] = bridge.client_reasoning
            if etype in ("response.completed", "response.incomplete", "response.done"):
                await _maybe_enrich_terminal_cache(obj)
            elif etype in ("response.created", "response.in_progress"):
                _maybe_inject_responses_usage_cache(obj, None)
            return [*pre_evts, _emit_sse(etype, obj)]

        if bridge.tool_schemas and not seen_native_tool:
            if etype in ("response.reasoning_summary_text.delta", "response.output_text.delta"):
                iid = str(obj.get("item_id") or "_")
                fkey = f"{'r' if etype.startswith('response.reasoning') else 't'}:{iid}"
                flt = item_filters.get(fkey)
                if flt is None:
                    flt = _StreamingEmbeddedToolCallFilter(bridge.tool_schemas)
                    item_filters[fkey] = flt
                delta_s = str(obj.get("delta") or "")
                safe_delta, recs = flt.feed(delta_s)
                out_list: list[bytes] = []
                if safe_delta:
                    obj["delta"] = safe_delta
                    out_list.append(_emit_sse(etype, obj))
                elif not delta_s:
                    out_list.append(_emit_sse(etype, obj))
                if recs:
                    out_list.extend(_emit_synth_tool_calls(recs))
                return out_list
            if etype in ("response.reasoning_summary_text.done", "response.output_text.done"):
                iid = str(obj.get("item_id") or "_")
                fkey = f"{'r' if etype.startswith('response.reasoning') else 't'}:{iid}"
                flt = item_filters.pop(fkey, None)
                out_list = []
                if flt is not None:
                    safe_rem, recs, _ = flt.flush()
                    if safe_rem:
                        delta_ev = "response.reasoning_summary_text.delta" if fkey.startswith("r:") else "response.output_text.delta"
                        delta_obj: dict[str, Any] = {
                            "type": delta_ev,
                            "item_id": iid,
                            "output_index": int(obj.get("output_index") or 0),
                            "delta": safe_rem,
                        }
                        if fkey.startswith("r:"):
                            delta_obj["summary_index"] = int(obj.get("summary_index") or 0)
                        else:
                            delta_obj["content_index"] = int(obj.get("content_index") or 0)
                            delta_obj["logprobs"] = []
                        out_list.append(_emit_sse(delta_ev, delta_obj))
                    if recs:
                        out_list.extend(_emit_synth_tool_calls(recs))
                if isinstance(obj.get("text"), str):
                    cleaned, recs_done = extract_embedded_tool_calls(obj["text"], bridge.tool_schemas)
                    if recs_done:
                        obj["text"] = cleaned
                        out_list.extend(_emit_synth_tool_calls(recs_done))
                out_list.append(_emit_sse(etype, obj))
                return out_list
            if etype in ("response.reasoning_summary_part.done", "response.content_part.done"):
                part = obj.get("part")
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    cleaned, _ = extract_embedded_tool_calls(part["text"], bridge.tool_schemas)
                    part["text"] = cleaned

        if etype == "response.output_item.added":
            item = obj.get("item")
            if isinstance(item, dict) and item.get("type") in ("function_call", "custom_tool_call", "tool_search_call"):
                seen_native_tool = True
            if not bridge.active:
                return [_emit_sse(etype, obj)]

        if not bridge.active and etype != "response.output_item.done":
            return [_emit_sse(etype, obj)]

        if etype == "response.output_item.added":
            item = obj.get("item")
            if isinstance(item, dict) and item.get("type") == "function_call":
                kind, meta = _resolve_restored_tool_kind(str(item.get("name") or ""), bridge)
                if kind == "custom":
                    up_id = str(item.get("id") or "")
                    call_id = str(item.get("call_id") or "")
                    out_idx = int(obj.get("output_index") or 0)
                    client_id = _retype_tool_item_id(up_id, "custom_tool_call")
                    st = {
                        "kind": "custom",
                        "name": str(meta),
                        "up_id": up_id,
                        "client_id": client_id,
                        "call_id": call_id,
                        "output_index": out_idx,
                        "args": [],
                        "extractor": _IncrementalJsonStringFieldExtractor(),
                    }
                    if up_id:
                        calls_by_key[up_id] = st
                    if call_id:
                        calls_by_key[call_id] = st
                    calls_by_out[out_idx] = st
                    obj["item"] = {
                        "id": client_id,
                        "type": "custom_tool_call",
                        "status": str(item.get("status") or "in_progress"),
                        "call_id": call_id,
                        "name": str(meta),
                        "input": "",
                    }
                    return [_emit_sse(etype, obj)]
                if kind == "tool_search":
                    up_id = str(item.get("id") or "")
                    call_id = str(item.get("call_id") or "")
                    out_idx = int(obj.get("output_index") or 0)
                    client_id = _retype_tool_item_id(up_id, "tool_search_call")
                    st = {
                        "kind": "tool_search",
                        "up_id": up_id,
                        "client_id": client_id,
                        "call_id": call_id,
                        "output_index": out_idx,
                        "args": [],
                    }
                    if up_id:
                        calls_by_key[up_id] = st
                    if call_id:
                        calls_by_key[call_id] = st
                    calls_by_out[out_idx] = st
                    obj["item"] = {
                        "id": client_id,
                        "type": "tool_search_call",
                        "status": str(item.get("status") or "in_progress"),
                        "call_id": call_id,
                        "execution": "client",
                        "arguments": {},
                    }
                    return [_emit_sse(etype, obj)]
                if kind == "namespace":
                    ns, orig_name = meta
                    out_idx = int(obj.get("output_index") or 0)
                    st = {"kind": "namespace", "ns": ns, "name": orig_name, "output_index": out_idx}
                    if item.get("id"):
                        calls_by_key[str(item["id"])] = st
                    if item.get("call_id"):
                        calls_by_key[str(item["call_id"])] = st
                    calls_by_out[out_idx] = st
                    item["name"] = orig_name
                    item["namespace"] = ns
                    return [_emit_sse(etype, obj)]
            return [_emit_sse(etype, obj)]

        if etype == "response.function_call_arguments.delta":
            st = _lookup_call(obj)
            if st is None:
                return [_emit_sse(etype, obj)]
            delta_piece = str(obj.get("delta") or "")
            if st["kind"] == "custom":
                st["args"].append(delta_piece)
                extracted = st["extractor"].feed(delta_piece)
                if extracted:
                    return [
                        _emit_sse(
                            "response.custom_tool_call_input.delta",
                            {
                                "type": "response.custom_tool_call_input.delta",
                                "item_id": st["client_id"],
                                "output_index": st["output_index"],
                                "delta": extracted,
                            },
                        )
                    ]
                return []
            if st["kind"] == "tool_search":
                st["args"].append(delta_piece)
                return []
            if st["kind"] == "namespace":
                if "name" in obj:
                    obj["name"] = st["name"]
                return [_emit_sse(etype, obj)]

        if etype == "response.function_call_arguments.done":
            st = _lookup_call(obj)
            if st is None:
                return [_emit_sse(etype, obj)]
            full_args = str(obj.get("arguments") or "".join(st.get("args") or []))
            if full_args:
                st["args"] = [full_args]
            if st["kind"] == "custom":
                full_input = extract_custom_tool_input(full_args)
                emitted = st["extractor"].current_emitted()
                out_evts: list[bytes] = []
                if full_input:
                    if not emitted:
                        out_evts.append(
                            _emit_sse(
                                "response.custom_tool_call_input.delta",
                                {
                                    "type": "response.custom_tool_call_input.delta",
                                    "item_id": st["client_id"],
                                    "output_index": st["output_index"],
                                    "delta": full_input,
                                },
                            )
                        )
                    elif full_input.startswith(emitted) and len(full_input) > len(emitted):
                        out_evts.append(
                            _emit_sse(
                                "response.custom_tool_call_input.delta",
                                {
                                    "type": "response.custom_tool_call_input.delta",
                                    "item_id": st["client_id"],
                                    "output_index": st["output_index"],
                                    "delta": full_input[len(emitted):],
                                },
                            )
                        )
                out_evts.append(
                    _emit_sse(
                        "response.custom_tool_call_input.done",
                        {
                            "type": "response.custom_tool_call_input.done",
                            "item_id": st["client_id"],
                            "output_index": st["output_index"],
                            "call_id": st["call_id"],
                            "name": st["name"],
                            "input": full_input,
                        },
                    )
                )
                return out_evts
            if st["kind"] == "tool_search":
                return []
            if st["kind"] == "namespace":
                if "name" in obj:
                    obj["name"] = st["name"]
                return [_emit_sse(etype, obj)]

        if etype == "response.output_item.done":
            item = obj.get("item")
            if isinstance(item, dict) and item.get("type") in ("message", "reasoning") and bridge.tool_schemas:
                out_list_done: list[bytes] = []
                for fn in ("summary", "content"):
                    parts = item.get(fn)
                    if not isinstance(parts, list):
                        continue
                    new_parts = []
                    for p in parts:
                        if isinstance(p, dict) and isinstance(p.get("text"), str):
                            cleaned, recs_d = extract_embedded_tool_calls(p["text"], bridge.tool_schemas)
                            if recs_d:
                                out_list_done.extend(_emit_synth_tool_calls(recs_d))
                                if cleaned:
                                    p = {**p, "text": cleaned}
                                    new_parts.append(p)
                            else:
                                new_parts.append(p)
                        else:
                            new_parts.append(p)
                    item[fn] = new_parts
                out_list_done.append(_emit_sse(etype, obj))
                return out_list_done
            if not bridge.active:
                return [_emit_sse(etype, obj)]
            st = _lookup_call(obj) or (
                calls_by_key.get(str(item.get("id") or "")) if isinstance(item, dict) else None
            )
            if isinstance(item, dict) and item.get("type") == "function_call":
                if st and st["kind"] == "custom":
                    raw_args = item.get("arguments") or "".join(st.get("args") or [])
                    args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                    obj["item"] = {
                        "id": st["client_id"],
                        "type": "custom_tool_call",
                        "status": str(item.get("status") or "completed"),
                        "call_id": st["call_id"] or str(item.get("call_id") or ""),
                        "name": st["name"],
                        "input": extract_custom_tool_input(args_str),
                    }
                    return [_emit_sse(etype, obj)]
                if st and st["kind"] == "tool_search":
                    raw_args = item.get("arguments") or "".join(st.get("args") or [])
                    args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                    obj["item"] = {
                        "id": st["client_id"],
                        "type": "tool_search_call",
                        "status": str(item.get("status") or "completed"),
                        "call_id": st["call_id"] or str(item.get("call_id") or ""),
                        "execution": "client",
                        "arguments": _parse_tool_search_args(args_str),
                    }
                    return [_emit_sse(etype, obj)]
                _restore_response_output_list([item], bridge)
                return [_emit_sse(etype, obj)]

        return [_emit_sse(etype, obj)]

    buf = bytearray()
    current_event: str | None = None
    async for chunk in byte_iter:
        if not chunk:
            continue
        buf.extend(chunk)
        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                break
            line = bytes(buf[:nl]).decode("utf-8", errors="replace").rstrip("\r")
            del buf[: nl + 1]
            if not line:
                current_event = None
                continue
            if line.startswith("event:"):
                current_event = line[6:].strip()
                continue
            if line.startswith("data:"):
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    yield b"data: [DONE]\n\n"
                    continue
                if payload_str:
                    for out_b in await _process_event(current_event, payload_str):
                        yield out_b
                continue
            yield (line + "\n").encode("utf-8")

    if buf:
        line = bytes(buf).decode("utf-8", errors="replace").strip()
        if line.startswith("data:"):
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                yield b"data: [DONE]\n\n"
            elif payload_str:
                for out_b in await _process_event(current_event, payload_str):
                    yield out_b


def _convert_response_content_parts(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    parts: list[dict[str, Any]] = []
    for blk in content:
        if isinstance(blk, str):
            parts.append({"type": "text", "text": blk})
            continue
        if not isinstance(blk, dict):
            continue
        btype = str(blk.get("type") or "")
        if btype in ("input_text", "output_text", "text", "summary_text"):
            parts.append({"type": "text", "text": str(blk.get("text", ""))})
        elif btype == "input_image":
            img_url = blk.get("image_url")
            if isinstance(img_url, str) and img_url:
                parts.append({"type": "image_url", "image_url": {"url": img_url}})
            elif isinstance(img_url, dict) and img_url.get("url"):
                parts.append({"type": "image_url", "image_url": img_url})
        elif btype == "image_url" and blk.get("image_url"):
            parts.append({"type": "image_url", "image_url": blk["image_url"]})
    if not parts:
        return ""
    if all(p["type"] == "text" for p in parts):
        return "\n".join(p["text"] for p in parts)
    return parts


def _extract_responses_reasoning_item(item: dict[str, Any]) -> str:
    parts: list[str] = []
    for field_name in ("summary", "content"):
        val = item.get(field_name)
        if isinstance(val, list):
            for entry in val:
                if isinstance(entry, dict) and entry.get("text"):
                    parts.append(str(entry["text"]))
        elif isinstance(val, str) and val:
            parts.append(val)
        if parts:
            break
    return "\n".join(parts)


def _responses_text_format_to_chat_response_format(fmt: Any) -> dict[str, Any] | None:
    """Translate Responses text.format to Chat Completions response_format."""
    if not isinstance(fmt, dict):
        return None
    ftype = str(fmt.get("type") or "").strip().lower()
    if ftype == "text":
        return None
    if ftype == "json_object":
        return {"type": "json_object"}
    if ftype == "json_schema":
        if isinstance(fmt.get("json_schema"), dict):
            return {"type": "json_schema", "json_schema": fmt["json_schema"]}
        js: dict[str, Any] = {
            "name": str(fmt.get("name") or "response_schema"),
            "schema": fmt.get("schema") if isinstance(fmt.get("schema"), dict) else {"type": "object"},
        }
        if isinstance(fmt.get("strict"), bool):
            js["strict"] = fmt["strict"]
        if isinstance(fmt.get("description"), str) and fmt["description"]:
            js["description"] = fmt["description"]
        return {"type": "json_schema", "json_schema": js}
    return dict(fmt)


def _merge_adjacent_chat_assistants(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Coalesce adjacent assistant messages produced when converting Responses items."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        if (
            out
            and msg.get("role") == "assistant"
            and out[-1].get("role") == "assistant"
            and not out[-1].get("tool_calls")
            and not msg.get("tool_calls")
        ):
            prev_c = out[-1].get("content")
            cur_c = msg.get("content")
            if isinstance(prev_c, str) and isinstance(cur_c, str):
                out[-1]["content"] = f"{prev_c}\n{cur_c}".strip() if (prev_c and cur_c) else (prev_c or cur_c)
            elif cur_c is not None and prev_c in (None, ""):
                out[-1]["content"] = cur_c
            if msg.get("reasoning_content") and not out[-1].get("reasoning_content"):
                out[-1]["reasoning_content"] = msg["reasoning_content"]
            continue
        out.append(msg)
    return out


def responses_to_chat_request_with_bridge(
    req_obj: dict[str, Any],
    target_model: str,
    *,
    inject_stream_usage: bool = True,
    max_context_size: int | None = None,
) -> tuple[dict[str, Any], ResponsesToolBridgeState]:
    """Translate OpenAI /v1/responses payload to /v1/chat/completions payload + tool restoration bridge."""
    raw_reasoning_cfg = req_obj.get("reasoning") if isinstance(req_obj.get("reasoning"), dict) else {}
    raw_effort_str = str(raw_reasoning_cfg.get("effort") or "")
    norm_req, bridge, _ = adapt_responses_request_for_upstream(
        req_obj,
        engine="llama_cpp_gguf",
        flatten_all_namespaces=True,
        max_context_size=max_context_size,
        keep_tool_output_media=True,
    )

    chat_messages: list[dict[str, Any]] = []
    instructions = norm_req.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        chat_messages.append({"role": "system", "content": instructions})

    pending_reasoning = ""
    invalid_call_ids: set[str] = set()
    inp = norm_req.get("input")
    if isinstance(inp, str):
        chat_messages.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if isinstance(item, str):
                pending_reasoning = ""
                chat_messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            itype = str(item.get("type") or "")
            if itype == "reasoning":
                txt = _extract_responses_reasoning_item(item)
                if txt:
                    pending_reasoning = txt
                continue
            if itype == "function_call":
                call_id = str(item.get("call_id") or item.get("id") or f"call_{secrets.token_hex(6)}")
                args = item.get("arguments", "{}")
                args_str = (args or "{}") if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                # Validate JSON before forwarding to chat completions
                try:
                    json.loads(args_str)
                except Exception:
                    invalid_call_ids.add(call_id)
                    pending_reasoning = ""
                    continue
                tc_entry = {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": str(item.get("name") or ""), "arguments": args_str},
                }
                if chat_messages and chat_messages[-1].get("role") == "assistant":
                    chat_messages[-1].setdefault("tool_calls", []).append(tc_entry)
                    if pending_reasoning and not chat_messages[-1].get("reasoning_content"):
                        chat_messages[-1]["reasoning_content"] = pending_reasoning
                else:
                    amsg: dict[str, Any] = {"role": "assistant", "content": None, "tool_calls": [tc_entry]}
                    if pending_reasoning:
                        amsg["reasoning_content"] = pending_reasoning
                    chat_messages.append(amsg)
                pending_reasoning = ""
            elif itype == "function_call_output":
                pending_reasoning = ""
                call_id = str(item.get("call_id") or "")
                if not call_id or call_id in invalid_call_ids:
                    continue
                out_str, out_imgs = _split_responses_tool_output(item.get("output"))
                tmsg: dict[str, Any] = {"role": "tool", "tool_call_id": call_id, "content": out_str}
                if out_imgs:
                    tmsg["_media_parts"] = out_imgs
                chat_messages.append(tmsg)
            elif itype in ("input_text", "text", "output_text", "input_image", "image_url"):
                pending_reasoning = ""
                chat_messages.append({"role": "user", "content": _convert_response_content_parts([item])})
            elif itype in ("", "message") or "role" in item or "content" in item:
                role = str(item.get("role") or "user")
                if role == "developer":
                    role = "system"
                msg_dict: dict[str, Any] = {"role": role, "content": _convert_response_content_parts(item.get("content"))}
                if role == "assistant" and pending_reasoning:
                    msg_dict["reasoning_content"] = pending_reasoning
                pending_reasoning = ""
                chat_messages.append(msg_dict)

    chat_messages = _normalize_chat_tool_pairing(chat_messages)
    chat_messages = _merge_adjacent_chat_assistants(chat_messages)
    chat_messages = _normalize_chat_system_and_developer_messages(chat_messages)
    if not chat_messages:
        chat_messages.append({"role": "user", "content": ""})

    out: dict[str, Any] = {
        "model": target_model or str(norm_req.get("model") or ""),
        "messages": chat_messages,
    }
    if isinstance(norm_req.get("max_output_tokens"), int) and norm_req["max_output_tokens"] > 0:
        out["max_tokens"] = norm_req["max_output_tokens"]
    else:
        out["max_tokens"] = _default_safe_max_output_tokens(max_context_size)
    if isinstance(norm_req.get("temperature"), (int, float)):
        out["temperature"] = norm_req["temperature"]
    if isinstance(norm_req.get("top_p"), (int, float)):
        out["top_p"] = norm_req["top_p"]
    if norm_req.get("stop") is not None:
        out["stop"] = norm_req["stop"]
    if isinstance(norm_req.get("parallel_tool_calls"), bool):
        out["parallel_tool_calls"] = norm_req["parallel_tool_calls"]

    reasoning_cfg = norm_req.get("reasoning")
    if isinstance(reasoning_cfg, dict) and reasoning_cfg.get("effort"):
        raw_effort = str(reasoning_cfg["effort"])
        effort = _normalize_reasoning_effort_for_qwen(raw_effort).strip().lower()
        if effort in ("none", "off"):
            out["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            out["reasoning_effort"] = effort
    _reconcile_qwen_thinking_fields(out, engine="llama_cpp_gguf", explicit_raw_effort=raw_effort_str)

    text_cfg = norm_req.get("text")
    if isinstance(text_cfg, dict) and isinstance(text_cfg.get("format"), dict):
        chat_rf = _responses_text_format_to_chat_response_format(text_cfg["format"])
        if chat_rf is not None:
            out["response_format"] = chat_rf

    tools = norm_req.get("tools")
    if isinstance(tools, list) and tools:
        oa_tools = []
        for t in tools:
            if not isinstance(t, dict) or t.get("type") != "function":
                continue
            if isinstance(t.get("function"), dict):
                oa_tools.append(t)
            elif t.get("name"):
                fn_obj: dict[str, Any] = {
                    "name": str(t["name"]),
                    "parameters": t.get("parameters") if isinstance(t.get("parameters"), dict) else {"type": "object", "properties": {}},
                }
                if t.get("description"):
                    fn_obj["description"] = str(t["description"])
                oa_tools.append({"type": "function", "function": fn_obj})
        if oa_tools:
            out["tools"] = oa_tools

    tc = norm_req.get("tool_choice")
    if out.get("tools"):
        if isinstance(tc, str):
            out["tool_choice"] = tc
        elif isinstance(tc, dict):
            tc_type = str(tc.get("type") or "")
            if tc_type == "function" and tc.get("name"):
                out["tool_choice"] = {"type": "function", "function": {"name": str(tc["name"])}}
            elif tc_type == "allowed_tools":
                mode = str(tc.get("mode") or "auto").lower()
                allowed = [
                    str(x.get("name") or "")
                    for x in (tc.get("tools") or [])
                    if isinstance(x, dict) and x.get("name")
                ]
                if len(allowed) == 1 and mode == "required":
                    out["tool_choice"] = {"type": "function", "function": {"name": allowed[0]}}
                elif mode in ("auto", "required", "none"):
                    out["tool_choice"] = mode

    stream = bool(norm_req.get("stream", False))
    out["stream"] = stream
    if stream and inject_stream_usage:
        out["stream_options"] = {"include_usage": True}
    return out, bridge


def responses_to_chat_request(
    req_obj: dict[str, Any], target_model: str, *, inject_stream_usage: bool = True
) -> dict[str, Any]:
    """Translate OpenAI /v1/responses payload to OpenAI /v1/chat/completions payload."""
    out, _ = responses_to_chat_request_with_bridge(
        req_obj, target_model, inject_stream_usage=inject_stream_usage
    )
    return out


def _is_valid_json_text(raw: str) -> bool:
    s = raw.strip()
    if not s:
        return True
    try:
        json.loads(s)
        return True
    except Exception:
        return False


def _build_responses_usage(
    u: dict[str, Any] | None,
    *,
    timings: Any = None,
    inferred_cached: int | None = None,
) -> dict[str, Any]:
    u = u if isinstance(u, dict) else {}
    t_pt, t_ct, t_cached = _extract_timings_usage_fallback(timings)
    in_tok = int(u.get("prompt_tokens") or u.get("input_tokens") or t_pt or 0)
    out_tok = int(u.get("completion_tokens") or u.get("output_tokens") or t_ct or 0)
    cached = _extract_cached_from_usage(u)
    if (cached is None or cached == 0) and isinstance(t_cached, int) and t_cached > 0:
        cached = max(0, min(in_tok, t_cached))
    if (cached is None or cached == 0) and in_tok > 0 and isinstance(inferred_cached, int):
        cached = max(0, min(in_tok, inferred_cached))
    reasoning_tok = 0
    for dkey in ("completion_tokens_details", "output_tokens_details"):
        det = u.get(dkey)
        if isinstance(det, dict) and isinstance(det.get("reasoning_tokens"), int):
            reasoning_tok = int(det["reasoning_tokens"])
            break
    return {
        "input_tokens": in_tok,
        "input_tokens_details": {"cached_tokens": max(0, cached or 0)},
        "output_tokens": out_tok,
        "output_tokens_details": {"reasoning_tokens": reasoning_tok},
        "total_tokens": in_tok + out_tok,
    }


def chat_to_responses_response(
    chat_obj: dict[str, Any],
    orig_model: str,
    *,
    bridge: ResponsesToolBridgeState | None = None,
    inferred_cached_tokens: int | None = None,
) -> dict[str, Any]:
    """Translate OpenAI Chat Completions JSON response to OpenAI /v1/responses object."""
    resp_id = f"resp_{secrets.token_hex(12)}"
    choice = (chat_obj.get("choices") or [{}])[0] if isinstance(chat_obj.get("choices"), list) else {}
    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    finish_reason = choice.get("finish_reason")

    output_items: list[dict[str, Any]] = []
    reasoning_raw = msg.get("reasoning_content") or msg.get("reasoning")
    reasoning = reasoning_raw if isinstance(reasoning_raw, str) else ""

    tool_calls = [tc for tc in (msg.get("tool_calls") or []) if isinstance(tc, dict)]
    valid_tool_calls: list[dict[str, Any]] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        raw_args = fn.get("arguments", "{}")
        args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
        if finish_reason == "length" and not _is_valid_json_text(args_str):
            continue
        valid_tool_calls.append(
            {
                "id": f"fc_{secrets.token_hex(8)}",
                "type": "function_call",
                "status": "completed",
                "call_id": str(tc.get("id") or f"call_{secrets.token_hex(6)}"),
                "name": str(fn.get("name") or ""),
                "arguments": args_str or "{}",
            }
        )

    raw_text = msg.get("content")
    text = raw_text if isinstance(raw_text, str) else ("" if raw_text is None else str(raw_text))
    tool_schemas = bridge.tool_schemas if bridge else None
    if not valid_tool_calls and tool_schemas:
        recovered_calls: list[dict[str, str]] = []
        if text:
            text, c_calls = extract_embedded_tool_calls(text, tool_schemas)
            recovered_calls.extend(c_calls)
        if reasoning:
            reasoning, r_calls = extract_embedded_tool_calls(reasoning, tool_schemas)
            recovered_calls.extend(r_calls)
        for rec in recovered_calls:
            valid_tool_calls.append(
                {
                    "id": f"fc_{secrets.token_hex(8)}",
                    "type": "function_call",
                    "status": "completed",
                    "call_id": f"call_{secrets.token_hex(6)}",
                    "name": rec["name"],
                    "arguments": rec["arguments"],
                }
            )

    if reasoning:
        output_items.append(
            {
                "id": f"rs_{secrets.token_hex(8)}",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": reasoning}],
            }
        )

    if not text and not valid_tool_calls:
        if reasoning.strip():
            text = reasoning
        elif finish_reason == "length":
            text = "[Output truncated due to max_output_tokens limit. Please continue or break down the step.]"
    if text or not valid_tool_calls:
        output_items.append(
            {
                "id": f"msg_{secrets.token_hex(8)}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": str(text), "annotations": [], "logprobs": []}],
            }
        )

    output_items.extend(valid_tool_calls)

    if bridge and bridge.active:
        _restore_response_output_list(output_items, bridge)

    status = "completed"
    out_obj: dict[str, Any] = {
        "id": resp_id,
        "object": "response",
        "created_at": int(chat_obj.get("created") or time.time()),
        "status": status,
        "error": None,
        "incomplete_details": None,
        "model": orig_model or str(chat_obj.get("model") or ""),
        "output": output_items,
        "output_text": str(text),
        "usage": _build_responses_usage(
            chat_obj.get("usage"),
            timings=chat_obj.get("timings"),
            inferred_cached=inferred_cached_tokens,
        ),
    }
    if chat_obj.get("service_tier"):
        out_obj["service_tier"] = str(chat_obj["service_tier"])
    if bridge and bridge.client_reasoning:
        out_obj["reasoning"] = bridge.client_reasoning
    return out_obj


async def _raw_chat_sse_to_responses_sse(
    byte_iter: AsyncIterator[bytes],
    orig_model: str,
    *,
    client_reasoning: dict[str, Any] | None = None,
    resolve_cached_tokens: CacheTokensResolver | None = None,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> AsyncIterator[bytes]:
    """Stream-convert OpenAI /v1/chat/completions SSE chunks into standard Responses function_call SSE events."""
    resp_id = f"resp_{secrets.token_hex(12)}"
    created_at = int(time.time())
    seq = 0

    def _emit(event_name: str, payload: dict[str, Any]) -> bytes:
        nonlocal seq
        body = {"type": event_name, "sequence_number": seq, **payload}
        seq += 1
        return _sse_event(event_name, body)

    base_resp: dict[str, Any] = {
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": "in_progress",
        "error": None,
        "incomplete_details": None,
        "model": orig_model,
        "output": [],
    }
    if client_reasoning:
        base_resp["reasoning"] = client_reasoning
    yield _emit("response.created", {"response": base_resp})
    yield _emit("response.in_progress", {"response": base_resp})

    output_items: list[dict[str, Any]] = []
    reasoning_item_id: str | None = None
    reasoning_out_idx: int | None = None
    reasoning_buf: list[str] = []
    reasoning_closed = False

    msg_item_id: str | None = None
    msg_out_idx: int | None = None
    text_buf: list[str] = []

    tool_states: dict[int, dict[str, Any]] = {}
    tool_slot_ids: dict[int, str] = {}
    last_usage: dict[str, Any] | None = None
    last_timings: dict[str, Any] | None = None
    service_tier: str | None = None
    finish_reason: str | None = None

    effective_schemas = tool_schemas if tool_schemas else None
    r_filter = _StreamingEmbeddedToolCallFilter(effective_schemas) if effective_schemas else None
    c_filter = _StreamingEmbeddedToolCallFilter(effective_schemas) if effective_schemas else None

    def _close_reasoning_events() -> list[bytes]:
        nonlocal reasoning_closed
        if reasoning_item_id is None or reasoning_out_idx is None or reasoning_closed:
            return []
        reasoning_closed = True
        r_full = "".join(reasoning_buf)
        done_r = {"id": reasoning_item_id, "type": "reasoning", "status": "completed", "summary": [{"type": "summary_text", "text": r_full}]}
        output_items[reasoning_out_idx] = done_r
        return [
            _emit(
                "response.reasoning_summary_text.done",
                {"item_id": reasoning_item_id, "output_index": reasoning_out_idx, "summary_index": 0, "text": r_full},
            ),
            _emit(
                "response.reasoning_summary_part.done",
                {
                    "item_id": reasoning_item_id,
                    "output_index": reasoning_out_idx,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": r_full},
                },
            ),
            _emit("response.output_item.done", {"output_index": reasoning_out_idx, "item": done_r}),
        ]

    def _announce_tool_events(st: dict[str, Any]) -> list[bytes]:
        if st["announced"]:
            return []
        st["announced"] = True
        fc_item = {
            "id": st["id"],
            "type": "function_call",
            "status": "in_progress",
            "call_id": st["call_id"],
            "name": st["name"],
            "arguments": "",
        }
        output_items[st["output_index"]] = fc_item
        evts = [_emit("response.output_item.added", {"output_index": st["output_index"], "item": fc_item})]
        if st["args"]:
            buffered = "".join(st["args"])
            if buffered:
                evts.append(
                    _emit(
                        "response.function_call_arguments.delta",
                        {"item_id": st["id"], "output_index": st["output_index"], "delta": buffered},
                    )
                )
        return evts

    def _emit_reasoning_piece(piece: str) -> list[bytes]:
        nonlocal reasoning_item_id, reasoning_out_idx
        if not piece:
            return []
        evts: list[bytes] = []
        if reasoning_item_id is None:
            reasoning_item_id = f"rs_{secrets.token_hex(8)}"
            reasoning_out_idx = len(output_items)
            item = {"id": reasoning_item_id, "type": "reasoning", "status": "in_progress", "summary": []}
            output_items.append(item)
            evts.append(_emit("response.output_item.added", {"output_index": reasoning_out_idx, "item": item}))
            evts.append(
                _emit(
                    "response.reasoning_summary_part.added",
                    {"item_id": reasoning_item_id, "output_index": reasoning_out_idx, "summary_index": 0, "part": {"type": "summary_text", "text": ""}},
                )
            )
        reasoning_buf.append(piece)
        evts.append(
            _emit(
                "response.reasoning_summary_text.delta",
                {"item_id": reasoning_item_id, "output_index": reasoning_out_idx, "summary_index": 0, "delta": piece},
            )
        )
        return evts

    def _emit_content_piece(piece: str) -> list[bytes]:
        nonlocal msg_item_id, msg_out_idx
        if not piece:
            return []
        evts = _close_reasoning_events()
        if msg_item_id is None:
            msg_item_id = f"msg_{secrets.token_hex(8)}"
            msg_out_idx = len(output_items)
            msg_item = {
                "id": msg_item_id,
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            }
            output_items.append(msg_item)
            evts.append(_emit("response.output_item.added", {"output_index": msg_out_idx, "item": msg_item}))
            evts.append(
                _emit(
                    "response.content_part.added",
                    {
                        "item_id": msg_item_id,
                        "output_index": msg_out_idx,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": [], "logprobs": []},
                    },
                )
            )
        text_buf.append(piece)
        evts.append(
            _emit(
                "response.output_text.delta",
                {
                    "item_id": msg_item_id,
                    "output_index": msg_out_idx,
                    "content_index": 0,
                    "delta": piece,
                    "logprobs": [],
                },
            )
        )
        return evts

    def _emit_recovered_calls(calls: list[dict[str, str]]) -> list[bytes]:
        if not calls:
            return []
        evts = _close_reasoning_events()
        for rec in calls:
            tc_slot = max(tool_states) + 1 if tool_states else 0
            fc_id = f"fc_{secrets.token_hex(8)}"
            call_id = f"call_{secrets.token_hex(6)}"
            out_idx = len(output_items)
            placeholder = {
                "id": fc_id,
                "type": "function_call",
                "status": "in_progress",
                "call_id": call_id,
                "name": rec["name"],
                "arguments": "",
            }
            output_items.append(placeholder)
            st = {
                "id": fc_id,
                "call_id": call_id,
                "name": rec["name"],
                "output_index": out_idx,
                "args": [rec["arguments"]],
                "announced": False,
            }
            tool_states[tc_slot] = st
            tool_slot_ids[tc_slot] = call_id
            evts.extend(_announce_tool_events(st))
        return evts

    async for obj in _iter_sse_json_events(byte_iter):
        if isinstance(obj.get("error"), dict):
            for evt in _close_reasoning_events():
                yield evt
            err_obj = obj["error"]
            failed_resp = {
                "id": resp_id,
                "object": "response",
                "created_at": created_at,
                "status": "failed",
                "error": {
                    "code": str(err_obj.get("code") or err_obj.get("type") or "upstream_error"),
                    "message": str(err_obj.get("message") or "Upstream error"),
                },
                "incomplete_details": None,
                "model": orig_model,
                "output": output_items,
            }
            yield _emit("response.failed", {"response": failed_resp})
            return

        if isinstance(obj.get("service_tier"), str) and obj["service_tier"]:
            service_tier = obj["service_tier"]
        if isinstance(obj.get("usage"), dict):
            last_usage = obj["usage"]
        if isinstance(obj.get("timings"), dict):
            last_timings = obj["timings"]
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        ch = choices[0] if isinstance(choices[0], dict) else {}
        if ch.get("finish_reason"):
            finish_reason = str(ch["finish_reason"])
        delta = ch.get("delta")
        if not isinstance(delta, dict):
            continue

        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            if r_filter is not None:
                safe_r, rec_r = r_filter.feed(reasoning)
                for evt in _emit_reasoning_piece(safe_r):
                    yield evt
                for evt in _emit_recovered_calls(rec_r):
                    yield evt
            else:
                for evt in _emit_reasoning_piece(reasoning):
                    yield evt

        content_piece = delta.get("content")
        if isinstance(content_piece, str) and content_piece:
            if c_filter is not None:
                safe_c, rec_c = c_filter.feed(content_piece)
                for evt in _emit_content_piece(safe_c):
                    yield evt
                for evt in _emit_recovered_calls(rec_c):
                    yield evt
            else:
                for evt in _emit_content_piece(content_piece):
                    yield evt

        tcs = delta.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                for evt in _close_reasoning_events():
                    yield evt
                tc_slot = _resolve_stream_tool_slot(tc, tool_slot_ids)
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                tc_id = str(tc.get("id") or "")
                tc_name = str(fn.get("name") or "")
                if tc_slot not in tool_slot_ids:
                    tool_slot_ids[tc_slot] = tc_id or f"call_{secrets.token_hex(6)}"
                elif tc_id and not tool_slot_ids[tc_slot]:
                    tool_slot_ids[tc_slot] = tc_id

                if tc_slot not in tool_states:
                    fc_id = f"fc_{secrets.token_hex(8)}"
                    call_id = tc_id or tool_slot_ids[tc_slot]
                    out_idx = len(output_items)
                    placeholder = {
                        "id": fc_id,
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": call_id,
                        "name": tc_name,
                        "arguments": "",
                    }
                    output_items.append(placeholder)
                    tool_states[tc_slot] = {
                        "id": fc_id,
                        "call_id": call_id,
                        "name": tc_name,
                        "output_index": out_idx,
                        "args": [],
                        "announced": False,
                    }
                st = tool_states[tc_slot]
                if tc_id and not st["call_id"]:
                    st["call_id"] = tc_id
                if tc_name and not st["name"]:
                    st["name"] = tc_name
                if st["name"] and not st["announced"]:
                    for evt in _announce_tool_events(st):
                        yield evt
                arg_piece = fn.get("arguments")
                if isinstance(arg_piece, str) and arg_piece:
                    st["args"].append(arg_piece)
                    if st["announced"]:
                        yield _emit(
                            "response.function_call_arguments.delta",
                            {"item_id": st["id"], "output_index": st["output_index"], "delta": arg_piece},
                        )

    had_truncated_tool = False
    if r_filter is not None:
        safe_r, rec_r, r_trunc = r_filter.flush(finish_reason=finish_reason)
        if r_trunc:
            had_truncated_tool = True
        for evt in _emit_reasoning_piece(safe_r):
            yield evt
        for evt in _emit_recovered_calls(rec_r):
            yield evt
    if c_filter is not None:
        safe_c, rec_c, c_trunc = c_filter.flush(finish_reason=finish_reason)
        if c_trunc:
            had_truncated_tool = True
        for evt in _emit_content_piece(safe_c):
            yield evt
        for evt in _emit_recovered_calls(rec_c):
            yield evt

    for evt in _close_reasoning_events():
        yield evt

    completed_tool_count = 0
    invalid_tool_slots: set[int] = set()
    for tc_slot in sorted(tool_states):
        st = tool_states[tc_slot]
        args_full = "".join(st["args"]) or "{}"
        if finish_reason == "length" and not _is_valid_json_text(args_full):
            # Drop length-truncated invalid JSON tool calls to avoid persisting invalid history in Codex CLI
            invalid_tool_slots.add(tc_slot)
            output_items[st["output_index"]] = None  # type: ignore[call-overload]
            continue
        if not st["announced"]:
            for evt in _announce_tool_events(st):
                yield evt
        yield _emit(
            "response.function_call_arguments.done",
            {"item_id": st["id"], "output_index": st["output_index"], "arguments": args_full},
        )
        done_fc = {
            "id": st["id"],
            "type": "function_call",
            "status": "completed",
            "call_id": st["call_id"],
            "name": st["name"],
            "arguments": args_full,
        }
        output_items[st["output_index"]] = done_fc
        yield _emit("response.output_item.done", {"output_index": st["output_index"], "item": done_fc})
        completed_tool_count += 1

    # Remove dropped invalid tool placeholders before calculating fallback output index
    if invalid_tool_slots:
        output_items = [item for item in output_items if item is not None]

    # Synthesize fallback message when upstream emitted only reasoning/truncated call or empty completion
    # with no visible output, preventing Codex empty screen and downstream silent refusal checks.
    if msg_item_id is None and completed_tool_count == 0:
        fallback_txt = "".join(reasoning_buf).strip()
        if not fallback_txt and (finish_reason == "length" or had_truncated_tool):
            fallback_txt = "[Output truncated due to max_output_tokens limit. Please continue or break down the step.]"
        msg_item_id = f"msg_{secrets.token_hex(8)}"
        msg_out_idx = len(output_items)
        msg_item = {
            "id": msg_item_id,
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [],
        }
        output_items.append(msg_item)
        yield _emit("response.output_item.added", {"output_index": msg_out_idx, "item": msg_item})
        yield _emit(
            "response.content_part.added",
            {
                "item_id": msg_item_id,
                "output_index": msg_out_idx,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": [], "logprobs": []},
            },
        )
        if fallback_txt:
            text_buf.append(fallback_txt)
            yield _emit(
                "response.output_text.delta",
                {
                    "item_id": msg_item_id,
                    "output_index": msg_out_idx,
                    "content_index": 0,
                    "delta": fallback_txt,
                    "logprobs": [],
                },
            )

    full_text = "".join(text_buf)
    if msg_item_id is not None and msg_out_idx is not None:
        yield _emit(
            "response.output_text.done",
            {
                "item_id": msg_item_id,
                "output_index": msg_out_idx,
                "content_index": 0,
                "text": full_text,
                "logprobs": [],
            },
        )
        part_done = {"type": "output_text", "text": full_text, "annotations": [], "logprobs": []}
        yield _emit(
            "response.content_part.done",
            {"item_id": msg_item_id, "output_index": msg_out_idx, "content_index": 0, "part": part_done},
        )
        done_msg = {
            "id": msg_item_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [part_done],
        }
        output_items[msg_out_idx] = done_msg
        yield _emit("response.output_item.done", {"output_index": msg_out_idx, "item": done_msg})

    inferred_cached: int | None = None
    prelim_usage = _build_responses_usage(last_usage, timings=last_timings)
    if prelim_usage["input_tokens"] > 0 and prelim_usage["input_tokens_details"]["cached_tokens"] == 0:
        if resolve_cached_tokens is not None:
            inferred_cached = await resolve_cached_tokens(int(prelim_usage["input_tokens"]))

    final_usage = _build_responses_usage(last_usage, timings=last_timings, inferred_cached=inferred_cached)
    completed_resp: dict[str, Any] = {
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "model": orig_model,
        "output": output_items,
        "output_text": full_text,
        "usage": final_usage,
    }
    if service_tier:
        completed_resp["service_tier"] = service_tier
    if client_reasoning:
        completed_resp["reasoning"] = client_reasoning
    yield _emit("response.completed", {"response": completed_resp})


async def iter_chat_sse_to_responses_sse(
    byte_iter: AsyncIterator[bytes],
    orig_model: str,
    *,
    bridge: ResponsesToolBridgeState | None = None,
    resolve_cached_tokens: CacheTokensResolver | None = None,
) -> AsyncIterator[bytes]:
    """Stream-convert OpenAI /v1/chat/completions SSE chunks into OpenAI Responses SSE events (with optional custom/tool_search/ns restore)."""
    client_reasoning = bridge.client_reasoning if bridge else None
    tool_schemas = bridge.tool_schemas if (bridge and bridge.tool_schemas) else None
    raw_stream = _raw_chat_sse_to_responses_sse(
        byte_iter,
        orig_model,
        client_reasoning=client_reasoning,
        resolve_cached_tokens=resolve_cached_tokens,
        tool_schemas=tool_schemas,
    )
    if bridge and bridge.active:
        async for chunk in iter_restore_responses_sse(raw_stream, bridge):
            yield chunk
    else:
        async for chunk in raw_stream:
            yield chunk


# ---------------------------------------------------------------------------
# /v1/responses/compact Fallback Summarization Helpers
# ---------------------------------------------------------------------------

def build_responses_compaction_chat_request(req_obj: dict[str, Any], target_model: str) -> dict[str, Any]:
    """Build a compact summarization request targeting /v1/chat/completions when upstream lacks /v1/responses/compact."""
    transcript_parts: list[str] = []
    instructions = req_obj.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        transcript_parts.append(f"[instructions]\n{instructions.strip()}")
    inp = req_obj.get("input")
    if isinstance(inp, str):
        transcript_parts.append(f"[user]\n{inp}")
    elif isinstance(inp, list):
        for item in inp:
            if isinstance(item, str):
                transcript_parts.append(f"[user]\n{item}")
            elif isinstance(item, dict):
                itype = str(item.get("type") or "")
                if itype == "custom_tool_call":
                    transcript_parts.append(f"[assistant tool:{item.get('name')}]\n{item.get('input', '')}")
                elif itype == "function_call":
                    transcript_parts.append(f"[assistant tool:{item.get('name')}]\n{item.get('arguments', '')}")
                elif itype in ("function_call_output", "custom_tool_call_output", "tool_search_output"):
                    out_s = _stringify_tool_output_for_upstream(item.get("output") or item.get("tools"), allow_media_list=False)
                    transcript_parts.append(f"[tool_output]\n{str(out_s)[:4000]}")
                elif itype == "reasoning":
                    rtxt = _extract_responses_reasoning_item(item)
                    if rtxt:
                        transcript_parts.append(f"[reasoning]\n{rtxt[:2000]}")
                else:
                    role = str(item.get("role") or "user")
                    txt = _stringify_content_blocks(item.get("content"))
                    if txt:
                        transcript_parts.append(f"[{role}]\n{txt}")

    joined = "\n\n".join(transcript_parts) if transcript_parts else "(empty conversation)"
    return {
        "model": target_model or str(req_obj.get("model") or ""),
        "stream": False,
        "temperature": 0.1,
        "max_tokens": 2048,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "system",
                "content": (
                    "Summarize the conversation history into a concise, lossless handoff context preserving key user goals, "
                    "file paths, symbol names, edits already applied, test results, and pending next steps."
                ),
            },
            {"role": "user", "content": joined},
        ],
    }


def chat_to_responses_compaction_response(
    chat_obj: dict[str, Any],
    *,
    inferred_cached_tokens: int | None = None,
) -> dict[str, Any]:
    """Wrap summarized chat response as OpenAI response.compaction payload."""
    choice = (chat_obj.get("choices") or [{}])[0] if isinstance(chat_obj.get("choices"), list) else {}
    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    summary_text = str(msg.get("content") or msg.get("reasoning_content") or "").strip()
    return {
        "id": f"resp_compact_{secrets.token_hex(12)}",
        "object": "response.compaction",
        "created_at": int(chat_obj.get("created") or time.time()),
        "output": [
            {
                "id": f"msg_{secrets.token_hex(8)}",
                "type": "message",
                "status": "completed",
                "role": "user",
                "content": [{"type": "input_text", "text": summary_text}],
            }
        ],
        "usage": _build_responses_usage(
            chat_obj.get("usage"),
            timings=chat_obj.get("timings"),
            inferred_cached=inferred_cached_tokens,
        ),
    }
