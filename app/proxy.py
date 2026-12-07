from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from typing import Any, AsyncIterator, Awaitable, Callable, TypeVar

import anyio
import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from app.audit import AuditLogger
from app.colab_manager import ColabManager, RuntimeState
from app.protocol_adapters import (
    RESPONSES_ECHO_BYPASS_THRESHOLD_BYTES,
    ResponsesToolBridgeState,
    StreamMetricsAccumulator,
    adapt_responses_request_for_upstream,
    anthropic_to_chat_request,
    build_responses_compaction_chat_request,
    chat_to_anthropic_response,
    chat_to_responses_compaction_response,
    chat_to_responses_response,
    classify_inference_route,
    enrich_anthropic_json_usage,
    enrich_openai_json_usage,
    estimate_anthropic_input_tokens,
    extract_fast_reasoning_effort_bytes,
    extract_multi_protocol_metrics,
    extract_request_reasoning_effort,
    extract_tool_parameter_schemas,
    is_inference_access_path,
    iter_chat_sse_to_anthropic_sse,
    iter_chat_sse_to_responses_sse,
    iter_enrich_anthropic_sse_usage,
    iter_enrich_openai_sse_usage,
    iter_restore_responses_sse,
    normalize_anthropic_request_for_upstream,
    normalize_chat_request_for_upstream,
    normalize_completions_request_for_upstream,
    normalize_proxy_path,
    recover_openai_chat_json_tool_calls,
    responses_to_chat_request_with_bridge,
    restore_responses_json_payload,
    should_bypass_responses_echo_obj,
)
from app.security import RateLimiter, get_client_ip

router = APIRouter()

_T = TypeVar("_T")

MAX_CONCURRENT_REQUESTS = 32
_LARGE_BODY_FASTPATH_BYTES = 64 * 1024
_MODEL_BYTES_RE = re.compile(rb'"model"\s*:\s*"([^"\\]{1,80})"')
_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,80}$")
_STREAM_BYTES_RE = re.compile(rb'"stream"\s*:\s*(true|false)')
_INCLUDE_USAGE_TRUE_RE = re.compile(rb'"include_usage"\s*:\s*true')

_CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS, PATCH",
    "Access-Control-Allow-Headers": (
        "Authorization, Content-Type, X-Api-Key, Anthropic-Version, Anthropic-Beta, "
        "Anthropic-Dangerous-Direct-Browser-Access, OpenAI-Beta, X-Stainless-Lang, "
        "X-Stainless-Package-Version, X-Stainless-OS, X-Stainless-Arch, X-Stainless-Runtime, "
        "X-Stainless-Runtime-Version"
    ),
    "Access-Control-Max-Age": "600",
}

_HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-encoding",
    "content-length",
    "host",
    "accept-encoding",
    "authorization",
    "x-api-key",
    "cookie",
    "access-control-allow-origin",
    "access-control-allow-methods",
    "access-control-allow-headers",
}

# Bounded per-session cache of endpoints unsupported natively by the active upstream (fallback to chat adapter)
_MAX_CAPABILITY_SESSIONS = 64


_ADAPTER_SUPPORTED_ROUTES = ("messages", "responses", "count_tokens", "responses_compact")

_LARGE_RESPONSES_BYPASS_MARKERS = (
    b'"custom"',
    b"custom_tool",
    b"tool_search",
    b"web_search",
    b"file_search",
    b"code_interpreter",
    b"computer_",
    b"image_generation",
    b'"mcp"',
    b"additional_tools",
    b"agent_message",
    b"defer_loading",
    b"internal_chat_message_metadata",
    b'"reasoning"',
)
_LARGE_MESSAGES_BYPASS_MARKERS = (
    b'"thinking"',
    b"web_search",
    b"code_execution",
    b"bash_202",
    b"text_editor_",
)


def _session_needs_adapter(request: Request, session_name: str | None, route: str) -> bool:
    if not session_name or route not in _ADAPTER_SUPPORTED_ROUTES:
        return False
    caps = getattr(request.app.state, "upstream_adapter_routes", None)
    if not isinstance(caps, dict):
        return False
    return route in caps.get(session_name, ())


def _mark_session_needs_adapter(request: Request, session_name: str | None, route: str) -> None:
    if not session_name or route not in _ADAPTER_SUPPORTED_ROUTES:
        return
    caps = getattr(request.app.state, "upstream_adapter_routes", None)
    if not isinstance(caps, dict):
        caps = {}
        request.app.state.upstream_adapter_routes = caps
    if session_name not in caps and len(caps) >= _MAX_CAPABILITY_SESSIONS:
        oldest = next(iter(caps))
        caps.pop(oldest, None)
    caps.setdefault(session_name, set()).add(route)


def _is_protocol_incompat_error(status_code: int, err_bytes: bytes) -> bool:
    """Return True when upstream rejected a /v1/responses or /v1/messages payload due to schema incompatibility."""
    if status_code not in (400, 422) or not err_bytes:
        return False
    low = err_bytes.decode("utf-8", errors="ignore").lower()
    context_limit_markers = (
        "maximum context length",
        "max_model_len",
        "context_length_exceeded",
        "exceeds the context",
        "prompt is too long",
        "too many tokens",
        "input length",
    )
    if any(m in low for m in context_limit_markers):
        return False
    incompat_markers = (
        "unknown variant",
        "failed to deserialize",
        "custom tools with a grammar",
        "extra inputs are not permitted",
        "unrecognized",
        "unsupported",
        "not supported",
        "unexpected field",
        "missing field",
        "invalid type",
        "system message must be at the beginning",
    )
    return any(m in low for m in incompat_markers)


def _gateway_error(
    *,
    status_code: int,
    message: str,
    err_type: str,
    route: str = "other",
    code: str | None = None,
    extra: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    err_body: dict[str, Any] = {"message": message, "type": err_type}
    if code:
        err_body["code"] = code
    if extra:
        err_body.update(extra)
    content: dict[str, Any] = {"error": err_body}
    if route in ("messages", "count_tokens"):
        content["type"] = "error"
    merged_headers = dict(_CORS_HEADERS)
    if headers:
        merged_headers.update(headers)
    return JSONResponse(status_code=status_code, content=content, headers=merged_headers)


def _extract_bearer_token(request: Request) -> str:
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return request.headers.get("x-api-key", "").strip()


_BOT_UA_PREFIXES = ("python-httpx", "python-urllib", "python-requests", "aiohttp/", "python-aiohttp")


def _filter_headers(headers: httpx.Headers | dict[str, str], *, extra: dict[str, str] | None = None) -> dict[str, str]:
    extra_lower = {k.lower() for k in extra} if extra else set()
    filtered = {
        k: v
        for k, v in headers.items()
        if k.lower() not in _HOP_BY_HOP_HEADERS and k.lower() not in extra_lower
    }
    if "user-agent" not in extra_lower:
        ua_key = next((k for k in filtered if k.lower() == "user-agent"), None)
        if ua_key is None or filtered[ua_key].lower().startswith(_BOT_UA_PREFIXES):
            if ua_key is not None:
                del filtered[ua_key]
            filtered["User-Agent"] = "Mozilla/5.0 (compatible; ColabController/1.0)"
    if extra:
        filtered.update(extra)
    return filtered


def _is_safe_proxy_subpath(path: str, raw_path: bytes = b"") -> bool:
    if not path or len(path) > 256:
        return False
    raw_lower = raw_path.decode("latin-1", errors="ignore").lower()
    if ".." in raw_lower or "%2e" in raw_lower or "%5c" in raw_lower or "%2f" in raw_lower:
        return False
    if "\\" in path or ".." in path or any(ord(ch) < 32 or ch.isspace() for ch in path):
        return False
    segments = [seg for seg in path.split("/") if seg]
    if not segments or any(seg in (".", "..") for seg in segments):
        return False
    return True


def _try_fast_prepare_large_body(
    body: bytes,
    subpath: str,
    target_model: str,
    *,
    rewrite_model: bool,
    inject_stream_usage: bool,
    engine: str | None = None,
) -> tuple[bytes, str, bool] | None:
    """Fast-path large payloads (>=64KB, e.g. multimodal images / long ctx) without full json.loads/dumps."""
    if len(body) < _LARGE_BODY_FASTPATH_BYTES:
        return None
    stripped = body.strip()
    if not (stripped.startswith(b"{") and stripped.endswith(b"}")):
        return None

    route = classify_inference_route(subpath)
    if b'"tools"' in body:
        return None
    if route == "responses":
        if (
            engine == "llama_cpp_gguf"
            or b'"max_output_tokens"' not in body
            or any(m in body for m in _LARGE_RESPONSES_BYPASS_MARKERS)
        ):
            return None
    elif route == "messages":
        if any(m in body for m in _LARGE_MESSAGES_BYPASS_MARKERS):
            return None
    elif route == "chat":
        if any(
            m in body
            for m in (
                b'"input_text"',
                b'"output_text"',
                b'"refusal"',
                b'"function_call"',
                b'"developer"',
                b"max_completion_tokens",
                b"reasoning_effort",
                b"enable_thinking",
            )
        ):
            return None
    elif route == "completions":
        if b'"max_tokens"' not in body:
            return None
    elif route == "responses_compact":
        return None

    anchor_idx = body.find(b'"messages"')
    if anchor_idx <= 0:
        anchor_idx = body.find(b'"input"')
    if anchor_idx <= 0:
        anchor_idx = body.find(b'"prompt"')
    if anchor_idx <= 0:
        return None

    pre_anchor = body[:anchor_idx]
    m_model = _MODEL_BYTES_RE.search(pre_anchor)
    if not m_model:
        return None
    orig_model = m_model.group(1).decode("utf-8", errors="ignore")
    if not orig_model:
        return None

    if rewrite_model and target_model and orig_model != target_model:
        if not _SAFE_MODEL_RE.match(target_model):
            return None

    m_stream = _STREAM_BYTES_RE.search(pre_anchor)
    if m_stream:
        req_stream = m_stream.group(1) == b"true"
    elif b'"stream"' not in body:
        req_stream = False
    else:
        return None

    has_include_usage = bool(_INCLUDE_USAGE_TRUE_RE.search(pre_anchor))
    if rewrite_model and target_model and orig_model != target_model:
        body = body[: m_model.start(1)] + target_model.encode("utf-8") + body[m_model.end(1) :]

    is_openai_stream_usage_route = route in ("chat", "completions")
    if not (inject_stream_usage and req_stream and is_openai_stream_usage_route):
        return body, (orig_model or target_model), req_stream

    if has_include_usage:
        return body, (orig_model or target_model), True

    if b'"stream_options"' not in body:
        rstripped = body.rstrip()
        if len(rstripped) > 2 and rstripped.endswith(b"}") and b":" in rstripped:
            out = rstripped[:-1] + b',"stream_options":{"include_usage":true}}'
            return out, (orig_model or target_model), True

    return None


def _prepare_forward_body_from_obj(
    obj: dict[str, Any],
    raw_body: bytes,
    subpath: str,
    target_model: str,
    *,
    rewrite_model: bool,
    inject_stream_usage: bool,
    engine: str | None = None,
    max_context_size: int | None = None,
    out_tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> tuple[bytes, str, bool, ResponsesToolBridgeState, str]:
    """Normalize a pre-parsed request dict without redundant json.loads."""
    empty_bridge = ResponsesToolBridgeState()
    orig_model = str(obj.get("model", ""))[:80]
    req_stream = bool(obj.get("stream", False))
    mutated = False
    route = classify_inference_route(subpath)
    req_effort = extract_request_reasoning_effort(obj, route=route)
    bridge = empty_bridge

    if rewrite_model and target_model and "model" in obj and obj["model"] != target_model:
        obj["model"] = target_model
        mutated = True

    if route == "responses":
        obj, bridge, resp_mutated = adapt_responses_request_for_upstream(
            obj, engine=engine, flatten_all_namespaces=False, max_context_size=max_context_size
        )
        mutated = mutated or resp_mutated
        if out_tool_schemas is not None and bridge.tool_schemas:
            out_tool_schemas.update(bridge.tool_schemas)
    elif route == "messages":
        obj, msg_mutated = normalize_anthropic_request_for_upstream(obj, max_context_size=max_context_size)
        mutated = mutated or msg_mutated
        if out_tool_schemas is not None:
            schemas = extract_tool_parameter_schemas(obj)
            if schemas:
                out_tool_schemas.update(schemas)
    elif route == "chat":
        obj, chat_mutated = normalize_chat_request_for_upstream(
            obj, engine=engine, max_context_size=max_context_size
        )
        mutated = mutated or chat_mutated
        if out_tool_schemas is not None:
            schemas = extract_tool_parameter_schemas(obj)
            if schemas:
                out_tool_schemas.update(schemas)
    elif route == "completions":
        obj, comp_mutated = normalize_completions_request_for_upstream(
            obj, engine=engine, max_context_size=max_context_size
        )
        mutated = mutated or comp_mutated

    if inject_stream_usage and req_stream and route in ("chat", "completions"):
        s_opt = obj.get("stream_options")
        if s_opt is None:
            obj["stream_options"] = {"include_usage": True}
            mutated = True
        elif isinstance(s_opt, dict) and "include_usage" not in s_opt:
            s_opt["include_usage"] = True
            mutated = True

    out_body = (
        json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8") if mutated else raw_body
    )
    return out_body, (orig_model or target_model), req_stream, bridge, req_effort


def _prepare_forward_body_with_bridge(
    body: bytes,
    subpath: str,
    target_model: str,
    *,
    rewrite_model: bool,
    inject_stream_usage: bool,
    engine: str | None = None,
    max_context_size: int | None = None,
    parsed_obj: dict[str, Any] | None = None,
    out_tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> tuple[bytes, str, bool, ResponsesToolBridgeState, str]:
    """Extract request metadata, reasoning effort, sanitize cross-protocol schemas, and inject stream usage."""
    empty_bridge = ResponsesToolBridgeState()
    if not body:
        return body, "", False, empty_bridge, ""
    if parsed_obj is not None:
        return _prepare_forward_body_from_obj(
            parsed_obj,
            body,
            subpath,
            target_model,
            rewrite_model=rewrite_model,
            inject_stream_usage=inject_stream_usage,
            engine=engine,
            max_context_size=max_context_size,
            out_tool_schemas=out_tool_schemas,
        )
    fast = _try_fast_prepare_large_body(
        body,
        subpath,
        target_model,
        rewrite_model=rewrite_model,
        inject_stream_usage=inject_stream_usage,
        engine=engine,
    )
    if fast is not None:
        return fast[0], fast[1], fast[2], empty_bridge, extract_fast_reasoning_effort_bytes(body)
    try:
        obj = json.loads(body)
        if not isinstance(obj, dict):
            return body, "", False, empty_bridge, ""
    except Exception:
        return body, "", False, empty_bridge, ""

    return _prepare_forward_body_from_obj(
        obj,
        body,
        subpath,
        target_model,
        rewrite_model=rewrite_model,
        inject_stream_usage=inject_stream_usage,
        engine=engine,
        max_context_size=max_context_size,
        out_tool_schemas=out_tool_schemas,
    )


def _prepare_forward_body(
    body: bytes,
    subpath: str,
    target_model: str,
    *,
    rewrite_model: bool,
    inject_stream_usage: bool,
    engine: str | None = None,
) -> tuple[bytes, str, bool]:
    """Backward-compatible 3-tuple wrapper around _prepare_forward_body_with_bridge."""
    out_body, req_model, req_stream, _, _ = _prepare_forward_body_with_bridge(
        body,
        subpath,
        target_model,
        rewrite_model=rewrite_model,
        inject_stream_usage=inject_stream_usage,
        engine=engine,
    )
    return out_body, req_model, req_stream


def _build_adapter_chat_body_from_obj(
    obj: dict[str, Any],
    route: str,
    target_model: str,
    *,
    rewrite_model: bool,
    inject_stream_usage: bool,
    max_context_size: int | None = None,
) -> tuple[bytes, str, bool, ResponsesToolBridgeState] | None:
    if not isinstance(obj, dict):
        return None
    orig_model = str(obj.get("model", ""))[:80]
    effective_model = (target_model if (rewrite_model and target_model) else orig_model) or target_model
    bridge = ResponsesToolBridgeState()
    if route == "messages":
        chat_obj = anthropic_to_chat_request(
            obj,
            effective_model,
            inject_stream_usage=inject_stream_usage,
            max_context_size=max_context_size,
        )
    elif route == "responses":
        chat_obj, bridge = responses_to_chat_request_with_bridge(
            obj,
            effective_model,
            inject_stream_usage=inject_stream_usage,
            max_context_size=max_context_size,
        )
    elif route == "responses_compact":
        chat_obj = build_responses_compaction_chat_request(obj, effective_model)
    else:
        return None
    return (
        json.dumps(chat_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        (orig_model or effective_model),
        bool(chat_obj.get("stream")),
        bridge,
    )


def _build_adapter_chat_body(
    raw_body: bytes,
    route: str,
    target_model: str,
    *,
    rewrite_model: bool,
    inject_stream_usage: bool,
    max_context_size: int | None = None,
) -> tuple[bytes, str, bool, ResponsesToolBridgeState] | None:
    try:
        obj = json.loads(raw_body)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    return _build_adapter_chat_body_from_obj(
        obj,
        route,
        target_model,
        rewrite_model=rewrite_model,
        inject_stream_usage=inject_stream_usage,
        max_context_size=max_context_size,
    )


async def _await_until_disconnect(coro: Awaitable[_T], request: Request) -> tuple[bool, _T | None]:
    """Run an upstream awaitable while aborting immediately if the client disconnects."""

    async def _watch_disconnect() -> bool:
        while True:
            try:
                if await request.is_disconnected():
                    return True
            except Exception:
                return True
            await asyncio.sleep(0.1)

    work_task = asyncio.create_task(coro)
    disc_task = asyncio.create_task(_watch_disconnect())
    try:
        done, pending = await asyncio.wait(
            {work_task, disc_task}, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
        if disc_task in done and work_task not in done:
            try:
                await work_task
            except BaseException:
                pass
            if work_task.done() and not work_task.cancelled() and work_task.exception() is None:
                res = work_task.result()
                if isinstance(res, httpx.Response):
                    await res.aclose()
            return True, None
        try:
            await disc_task
        except BaseException:
            pass
        return False, work_task.result()
    except BaseException:
        for task in (work_task, disc_task):
            if not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
        raise


def _extract_metrics_from_bytes(tail_text: str, head_text: str = "") -> dict[str, int | float | None]:
    """Best-effort extract prompt/completion/cached tokens and generation speeds across OpenAI & Anthropic."""
    return extract_multi_protocol_metrics(head_text or tail_text, tail_text)


def _normalize_nonstream_chat_payload(
    payload: bytes,
    subpath: str,
    status_code: int,
    *,
    inferred_cached_tokens: int | None = None,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> tuple[bytes, dict[str, int | float | None] | None]:
    """Ensure non-streaming chat/completions responses recover XML tools, fill cached usage and empty reasoning."""
    route = classify_inference_route(subpath)
    if status_code != 200 or not payload or route not in ("chat", "completions"):
        return payload, None
    try:
        obj = json.loads(payload)
    except Exception:
        return payload, None
    if not isinstance(obj, dict):
        return payload, None

    mutated = False
    if route == "chat" and tool_schemas and recover_openai_chat_json_tool_calls(obj, tool_schemas):
        mutated = True
    if enrich_openai_json_usage(obj, inferred_cached_tokens=inferred_cached_tokens):
        mutated = True

    if route == "chat":
        choices = obj.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                msg = choice.get("message")
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content")
                has_tools = bool(msg.get("tool_calls") or msg.get("function_call"))
                reasoning = (
                    msg.get("reasoning_content")
                    if isinstance(msg.get("reasoning_content"), str)
                    else msg.get("reasoning")
                )
                if (content is None or content == "") and not has_tools:
                    if isinstance(reasoning, str) and reasoning.strip():
                        msg["content"] = reasoning
                        mutated = True
                    elif content is None:
                        msg["content"] = ""
                        mutated = True

    metrics = extract_multi_protocol_metrics(
        json.dumps(obj, ensure_ascii=False) if mutated else payload.decode("utf-8", errors="replace"), ""
    )
    out_payload = json.dumps(obj, ensure_ascii=False).encode("utf-8") if mutated else payload
    return out_payload, metrics


def _finalize_perf_metrics(
    metrics: dict[str, int | float | None],
    *,
    duration_ms: float,
    ttft_ms: float | None,
    is_stream: bool,
    decode_duration_ms: float | None = None,
    engine_decode_tps: float | None = None,
    engine_prefill_tps: float | None = None,
) -> dict[str, int | float | None]:
    result = dict(metrics)
    ct = result.get("completion_tokens")
    if result.get("output_tps") is None and isinstance(ct, int) and ct > 0:
        if is_stream and ct >= 2 and decode_duration_ms is not None and decode_duration_ms >= 50.0:
            result["output_tps"] = ct / (decode_duration_ms / 1000.0)
        elif isinstance(engine_decode_tps, (int, float)) and engine_decode_tps > 0:
            result["output_tps"] = float(engine_decode_tps)
        elif is_stream and ttft_ms is not None and ct >= 2 and (duration_ms - ttft_ms) >= 50.0:
            result["output_tps"] = ct / ((duration_ms - ttft_ms) / 1000.0)
        else:
            result["output_tps"] = ct / max(0.05, duration_ms / 1000.0)

    if result.get("prompt_tps") is None and isinstance(engine_prefill_tps, (int, float)) and engine_prefill_tps > 0:
        result["prompt_tps"] = float(engine_prefill_tps)

    pt = result.get("prompt_tokens")
    cached = result.get("cached_tokens")
    if isinstance(cached, int) and isinstance(pt, int) and pt > 0:
        result["cache_hit_rate"] = min(100.0, max(0.0, (cached / pt) * 100.0))
    else:
        result["cache_hit_rate"] = None
    return result


def _build_local_models(manager: ColabManager) -> list[dict[str, Any]]:
    """Build deduplicated OpenAI-compatible model descriptors available even when VM is sleeping."""
    cfg = manager.store.config
    created_ts = int(manager.started_at or 1735689600)
    seen: set[str] = set()
    items: list[dict[str, Any]] = []

    candidates: list[tuple[str, int]] = []
    if manager.active_model_alias:
        candidates.append((manager.active_model_alias, cfg.context_size))
    candidates.append((cfg.model_alias, cfg.context_size))
    for fb in cfg.fallback_chain:
        if fb.enabled and fb.model_alias:
            candidates.append((fb.model_alias, fb.context_size))

    for alias, ctx_len in candidates:
        clean = alias.strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        items.append(
            {
                "id": clean,
                "object": "model",
                "created": created_ts,
                "owned_by": "colab-controller",
                "context_length": ctx_len,
                "runtime_state": manager.state.value,
            }
        )
    return items


async def _collect_models(manager: ColabManager, client: httpx.AsyncClient) -> list[dict[str, Any]]:
    items = _build_local_models(manager)
    seen = {item["id"] for item in items}

    if manager.state == RuntimeState.RUNNING and manager.upstream_url:
        try:
            up_resp = await client.get(
                f"{manager.upstream_url}/v1/models",
                headers={"Authorization": f"Bearer {manager.upstream_api_key or ''}"},
                timeout=5.0,
            )
            if up_resp.status_code == 200:
                payload = up_resp.json()
                data = payload.get("data") if isinstance(payload, dict) else None
                if isinstance(data, list):
                    for entry in data:
                        if not isinstance(entry, dict):
                            continue
                        mid = str(entry.get("id", "")).strip()
                        if mid and mid not in seen:
                            seen.add(mid)
                            items.append(entry)
        except Exception:
            pass
    return items


@router.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"])
async def proxy_openai_v1(path: str, request: Request) -> Response:
    """Multi-protocol AI reverse proxy (OpenAI Chat, Responses, and Anthropic Messages) with fallback adapters."""
    manager: ColabManager = request.app.state.manager
    audit: AuditLogger = request.app.state.audit
    cfg = manager.store.config
    limiter: RateLimiter = request.app.state.api_key_limiter

    if request.method == "OPTIONS":
        return Response(status_code=204, headers=_CORS_HEADERS)

    t_start = time.monotonic()
    client_ip = get_client_ip(request, cfg)
    norm_path = normalize_proxy_path(path)
    subpath = f"/v1/{norm_path}" if norm_path else "/v1"
    route = classify_inference_route(subpath)

    raw_path = request.scope.get("raw_path", b"")
    if not _is_safe_proxy_subpath(norm_path or path, raw_path):
        audit.log_access(
            ip=client_ip, method=request.method, path=subpath, status_code=400,
            duration_ms=(time.monotonic() - t_start) * 1000,
        )
        return _gateway_error(status_code=400, message="Invalid API path", err_type="invalid_request_error", route=route)

    blocked, retry_after = limiter.is_blocked(client_ip)
    if blocked:
        audit.log_access(
            ip=client_ip, method=request.method, path=subpath, status_code=429,
            duration_ms=(time.monotonic() - t_start) * 1000,
        )
        return _gateway_error(
            status_code=429,
            message="Too many invalid API key attempts. Try again later.",
            err_type="rate_limit_error",
            route=route,
            headers={"Retry-After": str(retry_after)},
        )

    normalized = norm_path.rstrip("/")
    is_models_probe = request.method == "GET" and (
        normalized == "models" or (normalized.startswith("models/") and "/" not in normalized[7:])
    )
    is_rpm_exempt = is_models_probe or (request.method == "POST" and route == "count_tokens")

    provided_key = _extract_bearer_token(request)
    auth_info = manager.store.authenticate_gateway_key_detailed(provided_key, consume_rpm=not is_rpm_exempt)
    if auth_info is None:
        now_blocked, ban_sec = limiter.record_failure(client_ip)
        if now_blocked:
            manager.log(f"安全告警：IP {client_ip} 因连续尝试错误 API Key 已被临时封禁 {ban_sec}s")
            audit.log_operation("security.api_key_banned", level="WARN", ip=client_ip, detail=f"封禁 {ban_sec}s")
            manager.notify("security.api_key_banned", "API Key 暴力破解触发临时封禁", f"IP={client_ip}, 封禁={ban_sec}s")
        audit.log_access(
            ip=client_ip, method=request.method, path=subpath, status_code=401,
            duration_ms=(time.monotonic() - t_start) * 1000,
        )
        return _gateway_error(
            status_code=401,
            message="Invalid gateway API key",
            err_type="authentication_error" if route in ("messages", "count_tokens") else "invalid_request_error",
            route=route,
        )
    limiter.reset(client_ip)
    matched_key_id = str(auth_info["key_id"])
    matched_key_name = str(auth_info["key_name"])

    if auth_info["status"] == "quota_exceeded":
        audit.log_access(
            ip=client_ip,
            method=request.method,
            path=subpath,
            status_code=429,
            duration_ms=(time.monotonic() - t_start) * 1000,
            key_name=matched_key_name,
        )
        return _gateway_error(
            status_code=429,
            message=f"API key token quota exceeded ({auth_info['used_tokens']}/{auth_info['token_quota']} tokens)",
            err_type="insufficient_quota",
            code="insufficient_quota",
            route=route,
        )

    if auth_info["status"] == "rpm_exceeded":
        audit.log_access(
            ip=client_ip,
            method=request.method,
            path=subpath,
            status_code=429,
            duration_ms=(time.monotonic() - t_start) * 1000,
            key_name=matched_key_name,
        )
        return _gateway_error(
            status_code=429,
            message=f"Rate limit exceeded ({auth_info['rpm_limit']} RPM)",
            err_type="rate_limit_error",
            route=route,
            headers={"Retry-After": str(auth_info["retry_after"])},
        )

    if request.method == "GET" and normalized == "models":
        client = request.app.state.proxy_client
        items = await _collect_models(manager, client)
        audit.log_access(
            ip=client_ip,
            method=request.method,
            path=subpath,
            status_code=200,
            duration_ms=(time.monotonic() - t_start) * 1000,
            ttft_ms=(time.monotonic() - t_start) * 1000,
            key_name=matched_key_name,
        )
        return JSONResponse(status_code=200, content={"object": "list", "data": items}, headers=_CORS_HEADERS)

    if request.method == "GET" and normalized.startswith("models/") and "/" not in normalized[7:]:
        target_id = normalized[7:]
        client = request.app.state.proxy_client
        items = await _collect_models(manager, client)
        found = next((m for m in items if m.get("id") == target_id), None)
        status = 200 if found else 404
        audit.log_access(
            ip=client_ip,
            method=request.method,
            path=subpath,
            model=target_id,
            status_code=status,
            duration_ms=(time.monotonic() - t_start) * 1000,
            ttft_ms=(time.monotonic() - t_start) * 1000,
            key_name=matched_key_name,
        )
        if found:
            return JSONResponse(status_code=200, content=found, headers=_CORS_HEADERS)
        return _gateway_error(
            status_code=404,
            message=f"Model '{target_id}' not found",
            err_type="invalid_request_error",
            route=route,
        )

    raw_body = await request.body()
    target_alias = manager.active_model_alias or cfg.model_alias
    active_engine = manager.active_engine or cfg.engine

    parsed_req_obj: dict[str, Any] | None = None
    pre_adapter_chat: tuple[bytes, str, bool, ResponsesToolBridgeState] | None = None
    should_direct_adapter = False
    req_tool_schemas: dict[str, dict[str, Any]] = {}

    if (
        request.method == "POST"
        and raw_body
        and route in ("messages", "responses", "responses_compact")
        and (
            _session_needs_adapter(request, manager.active_session_name, route)
            or (route == "responses" and len(raw_body) >= RESPONSES_ECHO_BYPASS_THRESHOLD_BYTES)
        )
    ):
        try:
            candidate_obj = json.loads(raw_body)
            if isinstance(candidate_obj, dict):
                parsed_req_obj = candidate_obj
                if _session_needs_adapter(request, manager.active_session_name, route) or (
                    route == "responses" and should_bypass_responses_echo_obj(candidate_obj)
                ):
                    should_direct_adapter = True
        except Exception:
            parsed_req_obj = None

    if should_direct_adapter and parsed_req_obj is not None:
        pre_adapter_chat = _build_adapter_chat_body_from_obj(
            parsed_req_obj,
            route,
            target_alias,
            rewrite_model=cfg.rewrite_model_alias,
            inject_stream_usage=cfg.auto_inject_stream_usage,
            max_context_size=cfg.context_size,
        )
        if pre_adapter_chat is not None:
            forward_body = b""
            req_model = pre_adapter_chat[1]
            req_stream = pre_adapter_chat[2]
            resp_bridge = pre_adapter_chat[3]
            req_effort = extract_request_reasoning_effort(parsed_req_obj, route=route)
            if route == "messages":
                req_tool_schemas = extract_tool_parameter_schemas(parsed_req_obj)
            elif resp_bridge.tool_schemas:
                req_tool_schemas = dict(resp_bridge.tool_schemas)
        else:
            forward_body, req_model, req_stream, resp_bridge, req_effort = _prepare_forward_body_with_bridge(
                raw_body,
                subpath,
                target_alias,
                rewrite_model=cfg.rewrite_model_alias,
                inject_stream_usage=cfg.auto_inject_stream_usage,
                engine=active_engine,
                max_context_size=cfg.context_size,
                parsed_obj=parsed_req_obj,
                out_tool_schemas=req_tool_schemas,
            )
    else:
        forward_body, req_model, req_stream, resp_bridge, req_effort = _prepare_forward_body_with_bridge(
            raw_body,
            subpath,
            target_alias,
            rewrite_model=cfg.rewrite_model_alias,
            inject_stream_usage=cfg.auto_inject_stream_usage,
            engine=active_engine,
            max_context_size=cfg.context_size,
            parsed_obj=parsed_req_obj,
            out_tool_schemas=req_tool_schemas,
        )

    # /v1/messages/count_tokens: return immediate estimate if VM is sleeping or upstream lacks endpoint
    if request.method == "POST" and route == "count_tokens":
        client = request.app.state.proxy_client
        if manager.state == RuntimeState.RUNNING and manager.upstream_url and not _session_needs_adapter(
            request, manager.active_session_name, "count_tokens"
        ):
            try:
                up_ct = await client.post(
                    f"{manager.upstream_url}/v1/messages/count_tokens",
                    headers=_filter_headers(
                        dict(request.headers),
                        extra={
                            "Authorization": f"Bearer {manager.upstream_api_key or ''}",
                            "x-api-key": manager.upstream_api_key or "",
                        },
                    ),
                    content=forward_body,
                    timeout=10.0,
                )
                if up_ct.status_code not in (403, 404, 405, 501):
                    audit.log_access(
                        ip=client_ip, method=request.method, path=subpath, model=req_model,
                        status_code=up_ct.status_code, duration_ms=(time.monotonic() - t_start) * 1000,
                        ttft_ms=(time.monotonic() - t_start) * 1000, req_bytes=len(raw_body),
                        resp_bytes=len(up_ct.content), key_name=matched_key_name,
                    )
                    return Response(
                        content=up_ct.content,
                        status_code=up_ct.status_code,
                        headers={**_filter_headers(up_ct.headers), **_CORS_HEADERS},
                        media_type=up_ct.headers.get("content-type") or "application/json",
                    )
                if up_ct.status_code in (404, 405, 501):
                    _mark_session_needs_adapter(request, manager.active_session_name, "count_tokens")
            except Exception:
                pass
        try:
            req_obj = json.loads(raw_body) if raw_body else {}
        except Exception:
            req_obj = {}
        est_tokens = estimate_anthropic_input_tokens(req_obj if isinstance(req_obj, dict) else {})
        audit.log_access(
            ip=client_ip, method=request.method, path=subpath, model=req_model,
            status_code=200, duration_ms=(time.monotonic() - t_start) * 1000,
            ttft_ms=(time.monotonic() - t_start) * 1000, req_bytes=len(raw_body),
            key_name=matched_key_name,
        )
        return JSONResponse(status_code=200, content={"input_tokens": est_tokens}, headers=_CORS_HEADERS)

    if manager.active_requests >= MAX_CONCURRENT_REQUESTS:
        audit.log_access(
            ip=client_ip, method=request.method, path=subpath, model=req_model, stream=req_stream,
            status_code=429, duration_ms=(time.monotonic() - t_start) * 1000, req_bytes=len(raw_body),
            key_name=matched_key_name,
        )
        return _gateway_error(
            status_code=429,
            message="Too many concurrent requests",
            err_type="rate_limit_error",
            route=route,
        )

    wake_disconnected, ready = await _await_until_disconnect(
        manager.ensure_running_for_request(trigger_ip=client_ip), request
    )
    if wake_disconnected:
        audit.log_access(
            ip=client_ip, method=request.method, path=subpath, model=req_model, stream=req_stream,
            status_code=499, duration_ms=(time.monotonic() - t_start) * 1000, req_bytes=len(raw_body),
            key_name=matched_key_name,
        )
        return Response(status_code=499, headers=_CORS_HEADERS)
    if not ready or not manager.upstream_url:
        audit.log_access(
            ip=client_ip, method=request.method, path=subpath, model=req_model, stream=req_stream,
            status_code=503, duration_ms=(time.monotonic() - t_start) * 1000, req_bytes=len(raw_body),
            key_name=matched_key_name,
        )
        return _gateway_error(
            status_code=503,
            message=(
                f"Colab 模型服务当前处于 {manager.state.value} 状态，尚未就绪。"
                "请在控制 Web 点击「一键启动」后再试。"
            ),
            err_type="service_unavailable",
            route=route,
            extra={"state": manager.state.value},
        )

    bound_session = manager.active_session_name
    bound_upstream_url = manager.upstream_url
    bound_upstream_key = manager.upstream_api_key or ""
    bound_engine = manager.active_engine or cfg.engine

    # Refresh alias rewrite in case auto-wake selected a different target alias
    resolved_alias = manager.active_model_alias or cfg.model_alias
    if resolved_alias != target_alias or bound_engine != active_engine:
        if should_direct_adapter and parsed_req_obj is not None:
            pre_adapter_chat = _build_adapter_chat_body_from_obj(
                parsed_req_obj,
                route,
                resolved_alias,
                rewrite_model=cfg.rewrite_model_alias,
                inject_stream_usage=cfg.auto_inject_stream_usage,
                max_context_size=cfg.context_size,
            )
            if pre_adapter_chat is not None:
                req_model = pre_adapter_chat[1]
                req_stream = pre_adapter_chat[2]
                resp_bridge = pre_adapter_chat[3]
                req_effort = extract_request_reasoning_effort(parsed_req_obj, route=route)
        else:
            forward_body, req_model, req_stream, resp_bridge, req_effort = _prepare_forward_body_with_bridge(
                raw_body,
                subpath,
                resolved_alias,
                rewrite_model=cfg.rewrite_model_alias,
                inject_stream_usage=cfg.auto_inject_stream_usage,
                engine=bound_engine,
                max_context_size=cfg.context_size,
                parsed_obj=parsed_req_obj,
            )

    query = request.url.query
    target_url = f"{bound_upstream_url}/v1/{norm_path}" if norm_path else f"{bound_upstream_url}/v1"
    if query:
        target_url = f"{target_url}?{query}"

    extra_headers: dict[str, str] = {
        "Authorization": f"Bearer {bound_upstream_key}",
        "Accept-Encoding": "identity",
        "User-Agent": "Mozilla/5.0 (compatible; ColabController/1.0)",
    }
    if route in ("messages", "count_tokens"):
        extra_headers["x-api-key"] = bound_upstream_key
    forward_headers = _filter_headers(dict(request.headers), extra=extra_headers)

    client: httpx.AsyncClient = request.app.state.proxy_client
    is_inference_req = is_inference_access_path(subpath)
    if (
        is_inference_req
        and manager.active_engine == "vllm_fp8"
        and manager._vllm_cache_baseline.get("session") != bound_session
    ):
        await manager.sample_vllm_cache_delta(
            client,
            session=bound_session,
            upstream_url=bound_upstream_url,
            upstream_key=bound_upstream_key,
            init_only=True,
        )

    prefetched_metrics_task: asyncio.Task[str | None] | None = None
    cache_sampled = False
    sampled_cached_tokens: int | None = None

    async def _prefetch_vllm_metrics_text() -> str | None:
        if not bound_upstream_url:
            return None
        try:
            r = await client.get(
                f"{bound_upstream_url}/metrics",
                headers={"Authorization": f"Bearer {bound_upstream_key}"} if bound_upstream_key else None,
                timeout=2.5,
            )
            if r.status_code == 200:
                return r.text
        except Exception:
            pass
        return None

    def _start_metrics_prefetch() -> None:
        nonlocal prefetched_metrics_task
        if (
            prefetched_metrics_task is None
            and is_inference_req
            and manager.active_engine == "vllm_fp8"
            and bound_upstream_url
        ):
            prefetched_metrics_task = asyncio.create_task(_prefetch_vllm_metrics_text())

    async def _resolve_vllm_cached_tokens(prompt_tokens: int) -> int | None:
        nonlocal cache_sampled, sampled_cached_tokens
        if not is_inference_req or manager.active_engine != "vllm_fp8" or prompt_tokens <= 0:
            return None
        if cache_sampled:
            return sampled_cached_tokens
        cache_sampled = True
        prefetched_text: str | None = None
        if prefetched_metrics_task is not None:
            try:
                prefetched_text = await prefetched_metrics_task
            except Exception:
                prefetched_text = None
        sample_fn = manager.sample_vllm_cache_delta
        kwargs: dict[str, Any] = {
            "session": bound_session,
            "upstream_url": bound_upstream_url,
            "upstream_key": bound_upstream_key,
            "prompt_tokens": int(prompt_tokens),
        }
        try:
            if "prefetched_metrics_text" in inspect.signature(sample_fn).parameters:
                kwargs["prefetched_metrics_text"] = prefetched_text
        except Exception:
            pass
        sampled_cached_tokens = await sample_fn(client, **kwargs)
        return sampled_cached_tokens

    def _engine_live_tps() -> tuple[float | None, float | None]:
        if manager.active_engine != "vllm_fp8":
            return None, None
        lm = getattr(manager, "live_metrics", None)
        if not isinstance(lm, dict):
            return None, None
        d_tps = lm.get("engine_decode_tps")
        p_tps = lm.get("engine_prefill_tps")
        return (
            float(d_tps) if isinstance(d_tps, (int, float)) and d_tps > 0 else None,
            float(p_tps) if isinstance(p_tps, (int, float)) and p_tps > 0 else None,
        )

    async def _fill_vllm_cached_perf(
        extracted: dict[str, int | float | None],
        perf: dict[str, int | float | None],
        *,
        status_code: int,
        duration_ms: float,
        ttft_ms: float | None,
        is_stream_resp: bool,
        decode_duration_ms: float | None = None,
    ) -> dict[str, int | float | None]:
        eng_dec_tps, eng_pre_tps = _engine_live_tps()
        updated_tps = False
        if status_code == 200 and manager.active_engine == "vllm_fp8":
            if eng_dec_tps is not None and perf.get("output_tps") != eng_dec_tps and (
                not is_stream_resp or decode_duration_ms is None or decode_duration_ms < 50.0
            ):
                updated_tps = True
            if eng_pre_tps is not None and perf.get("prompt_tps") is None:
                updated_tps = True

        if (
            is_inference_req
            and status_code == 200
            and manager.active_engine == "vllm_fp8"
            and (perf["cached_tokens"] is None or perf["cached_tokens"] == 0)
            and isinstance(perf["prompt_tokens"], int)
            and perf["prompt_tokens"] > 0
        ):
            inferred = await _resolve_vllm_cached_tokens(int(perf["prompt_tokens"]))
            if inferred is not None and (perf["cached_tokens"] is None or inferred > 0):
                extracted["cached_tokens"] = inferred
                return _finalize_perf_metrics(
                    extracted,
                    duration_ms=duration_ms,
                    ttft_ms=ttft_ms,
                    is_stream=is_stream_resp,
                    decode_duration_ms=decode_duration_ms,
                    engine_decode_tps=eng_dec_tps,
                    engine_prefill_tps=eng_pre_tps,
                )
        if updated_tps:
            return _finalize_perf_metrics(
                extracted,
                duration_ms=duration_ms,
                ttft_ms=ttft_ms,
                is_stream=is_stream_resp,
                decode_duration_ms=decode_duration_ms,
                engine_decode_tps=eng_dec_tps,
                engine_prefill_tps=eng_pre_tps,
            )
        return perf

    req_session = manager.begin_request(bound_session)
    using_adapter = False
    adapter_route = ""
    adapter_bridge: ResponsesToolBridgeState | None = None
    prefetched_nonstream_payload: bytes | None = None
    upstream_resp: httpx.Response | None = None

    async def _send_adapter_chat() -> tuple[bool, httpx.Response | None]:
        nonlocal using_adapter, adapter_route, adapter_bridge
        if pre_adapter_chat is not None:
            chat_prep: tuple[bytes, str, bool, ResponsesToolBridgeState] | None = pre_adapter_chat
        elif parsed_req_obj is not None:
            chat_prep = _build_adapter_chat_body_from_obj(
                parsed_req_obj,
                route,
                resolved_alias,
                rewrite_model=cfg.rewrite_model_alias,
                inject_stream_usage=cfg.auto_inject_stream_usage,
                max_context_size=cfg.context_size,
            )
        else:
            chat_prep = _build_adapter_chat_body(
                raw_body,
                route,
                resolved_alias,
                rewrite_model=cfg.rewrite_model_alias,
                inject_stream_usage=cfg.auto_inject_stream_usage,
                max_context_size=cfg.context_size,
            )
        if chat_prep is None:
            return False, None
        chat_body, _, _, bridge_state = chat_prep
        adapter_route = route
        adapter_bridge = bridge_state
        if bridge_state.tool_schemas and not req_tool_schemas:
            req_tool_schemas.update(bridge_state.tool_schemas)
        using_adapter = True
        chat_req = client.build_request(
            method="POST",
            url=f"{bound_upstream_url}/v1/chat/completions",
            headers=forward_headers,
            content=chat_body,
        )
        return await _await_until_disconnect(client.send(chat_req, stream=True), request)

    try:
        can_try_adapter = request.method == "POST" and route in ("messages", "responses", "responses_compact")
        prefer_chat_adapter = can_try_adapter and (
            _session_needs_adapter(request, bound_session, route) or should_direct_adapter
        )
        if prefer_chat_adapter:
            prefill_disconnected, upstream_resp = await _send_adapter_chat()
            if upstream_resp is None and not prefill_disconnected:
                manager.end_request(req_session)
                return _gateway_error(
                    status_code=400,
                    message="Invalid JSON request body",
                    err_type="invalid_request_error",
                    route=route,
                )
        else:
            req = client.build_request(
                method=request.method,
                url=target_url,
                headers=forward_headers,
                content=forward_body,
            )
            prefill_disconnected, upstream_resp = await _await_until_disconnect(
                client.send(req, stream=True), request
            )
            if (
                not prefill_disconnected
                and upstream_resp is not None
                and can_try_adapter
                and upstream_resp.status_code in (404, 405, 501)
            ):
                await upstream_resp.aclose()
                upstream_resp = None
                _mark_session_needs_adapter(request, bound_session, route)
                manager.log(f"检测到当前上游未开启原生 /{route} 接口，已切换至网关无损协议转换通道")
                prefill_disconnected, upstream_resp = await _send_adapter_chat()
                if upstream_resp is None and not prefill_disconnected:
                    manager.end_request(req_session)
                    return _gateway_error(
                        status_code=400,
                        message="Invalid JSON request body",
                        err_type="invalid_request_error",
                        route=route,
                    )
            elif (
                not prefill_disconnected
                and upstream_resp is not None
                and can_try_adapter
                and route in ("responses", "messages")
                and upstream_resp.status_code in (400, 422)
            ):
                read_disc, err_body = await _await_until_disconnect(upstream_resp.aread(), request)
                if read_disc or err_body is None:
                    prefill_disconnected = True
                elif _is_protocol_incompat_error(upstream_resp.status_code, err_body):
                    await upstream_resp.aclose()
                    upstream_resp = None
                    manager.log(f"检测到上游 /{route} 返回协议不兼容 ({err_body[:160].decode('utf-8', 'ignore')})，已自动降级至网关适配通道重试")
                    prefill_disconnected, upstream_resp = await _send_adapter_chat()
                    if upstream_resp is None and not prefill_disconnected:
                        manager.end_request(req_session)
                        return _gateway_error(
                            status_code=400,
                            message="Invalid JSON request body",
                            err_type="invalid_request_error",
                            route=route,
                        )
                else:
                    prefetched_nonstream_payload = err_body

        if prefill_disconnected or upstream_resp is None:
            manager.end_request(req_session)
            manager.log("客户端在等待上游首字响应（Prefill）期间断开，已主动中止远端推理")
            audit.log_access(
                ip=client_ip, method=request.method, path=subpath, model=req_model, stream=req_stream,
                status_code=499, duration_ms=(time.monotonic() - t_start) * 1000, req_bytes=len(raw_body),
                key_name=matched_key_name,
            )
            return Response(status_code=499, headers=_CORS_HEADERS)
    except Exception as exc:
        if upstream_resp is not None:
            await upstream_resp.aclose()
        manager.end_request(req_session)
        manager.log(f"上游请求转发失败: {exc}")
        audit.log_access(
            ip=client_ip, method=request.method, path=subpath, model=req_model, stream=req_stream,
            status_code=502, duration_ms=(time.monotonic() - t_start) * 1000, req_bytes=len(raw_body),
            key_name=matched_key_name,
        )
        return _gateway_error(
            status_code=502,
            message="Upstream model service unavailable",
            err_type="bad_gateway",
            route=route,
        )

    resp_headers = {**_filter_headers(upstream_resp.headers), **_CORS_HEADERS}
    content_type = upstream_resp.headers.get("content-type", "")
    is_stream = "text/event-stream" in content_type.lower()

    if is_stream:
        resp_headers["Cache-Control"] = "no-cache"
        resp_headers["X-Accel-Buffering"] = "no"
        async def _stream_chunks() -> AsyncIterator[bytes]:
            resp_bytes = 0
            ttft_ms: float | None = None
            metrics_acc = StreamMetricsAccumulator()
            client_disconnected = False
            started_prefetch = False

            async def _iter_upstream_bytes() -> AsyncIterator[bytes]:
                nonlocal started_prefetch
                async for raw_c in upstream_resp.aiter_bytes():
                    if raw_c:
                        if not started_prefetch:
                            started_prefetch = True
                            if upstream_resp.status_code == 200:
                                _start_metrics_prefetch()
                        yield raw_c

            up_bytes = _iter_upstream_bytes()
            eff_tool_schemas = req_tool_schemas or None
            if using_adapter and upstream_resp.status_code == 200:
                if adapter_route == "messages":
                    byte_source = iter_chat_sse_to_anthropic_sse(
                        up_bytes,
                        req_model or resolved_alias,
                        resolve_cached_tokens=_resolve_vllm_cached_tokens,
                        tool_schemas=eff_tool_schemas,
                    )
                else:
                    byte_source = iter_chat_sse_to_responses_sse(
                        up_bytes,
                        req_model or resolved_alias,
                        bridge=adapter_bridge or resp_bridge,
                        resolve_cached_tokens=_resolve_vllm_cached_tokens,
                    )
            elif upstream_resp.status_code == 200 and route == "responses":
                byte_source = iter_restore_responses_sse(
                    up_bytes,
                    resp_bridge,
                    resolve_cached_tokens=_resolve_vllm_cached_tokens,
                )
            elif upstream_resp.status_code == 200 and route in ("chat", "completions"):
                byte_source = iter_enrich_openai_sse_usage(
                    up_bytes,
                    resolve_cached_tokens=_resolve_vllm_cached_tokens,
                    tool_schemas=eff_tool_schemas if route == "chat" else None,
                )
            elif upstream_resp.status_code == 200 and route == "messages":
                byte_source = iter_enrich_anthropic_sse_usage(
                    up_bytes,
                    resolve_cached_tokens=_resolve_vllm_cached_tokens,
                    tool_schemas=eff_tool_schemas,
                )
            else:
                byte_source = up_bytes

            try:
                async for chunk in byte_source:
                    if chunk:
                        if ttft_ms is None:
                            ttft_ms = (time.monotonic() - t_start) * 1000
                        resp_bytes += len(chunk)
                        metrics_acc.feed(chunk)
                        manager.touch_activity()
                        yield chunk
            except BaseException:
                client_disconnected = True
                raise
            finally:
                with anyio.CancelScope(shield=True):
                    if prefetched_metrics_task is not None and not prefetched_metrics_task.done() and client_disconnected:
                        prefetched_metrics_task.cancel()
                        try:
                            await prefetched_metrics_task
                        except BaseException:
                            pass
                    await upstream_resp.aclose()
                    manager.end_request(req_session)
                    duration_ms = (time.monotonic() - t_start) * 1000
                    extracted = metrics_acc.finish()
                    if metrics_acc.first_output_at is not None:
                        ttft_ms = (metrics_acc.first_output_at - t_start) * 1000
                    decode_duration_ms: float | None = None
                    if (
                        metrics_acc.first_output_at is not None
                        and metrics_acc.last_output_at is not None
                        and metrics_acc.last_output_at > metrics_acc.first_output_at
                    ):
                        decode_duration_ms = (metrics_acc.last_output_at - metrics_acc.first_output_at) * 1000
                    eng_dec_tps, eng_pre_tps = _engine_live_tps()
                    perf = _finalize_perf_metrics(
                        extracted,
                        duration_ms=duration_ms,
                        ttft_ms=ttft_ms,
                        is_stream=True,
                        decode_duration_ms=decode_duration_ms,
                        engine_decode_tps=eng_dec_tps if upstream_resp.status_code == 200 else None,
                        engine_prefill_tps=eng_pre_tps if upstream_resp.status_code == 200 else None,
                    )
                    if not client_disconnected:
                        perf = await _fill_vllm_cached_perf(
                            extracted,
                            perf,
                            status_code=upstream_resp.status_code,
                            duration_ms=duration_ms,
                            ttft_ms=ttft_ms,
                            is_stream_resp=True,
                            decode_duration_ms=decode_duration_ms,
                        )
                    elif prefetched_metrics_task is not None and not prefetched_metrics_task.done():
                        prefetched_metrics_task.cancel()
                        try:
                            await prefetched_metrics_task
                        except BaseException:
                            pass
                    if upstream_resp.status_code == 200:
                        manager.store.record_api_key_tokens(
                            matched_key_id,
                            prompt_tokens=perf["prompt_tokens"],  # type: ignore[arg-type]
                            completion_tokens=perf["completion_tokens"],  # type: ignore[arg-type]
                            cached_tokens=perf["cached_tokens"],  # type: ignore[arg-type]
                        )
                    audit.log_access(
                        ip=client_ip,
                        method=request.method,
                        path=subpath,
                        model=req_model,
                        stream=True,
                        status_code=499 if client_disconnected else upstream_resp.status_code,
                        duration_ms=duration_ms,
                        ttft_ms=ttft_ms,
                        req_bytes=len(raw_body),
                        resp_bytes=resp_bytes,
                        prompt_tokens=perf["prompt_tokens"],  # type: ignore[arg-type]
                        completion_tokens=perf["completion_tokens"],  # type: ignore[arg-type]
                        cached_tokens=perf["cached_tokens"],  # type: ignore[arg-type]
                        cache_hit_rate=perf["cache_hit_rate"],  # type: ignore[arg-type]
                        output_tps=perf["output_tps"],  # type: ignore[arg-type]
                        prompt_tps=perf["prompt_tps"],  # type: ignore[arg-type]
                        reasoning_effort=req_effort,
                        reasoning_tokens=perf.get("reasoning_tokens"),  # type: ignore[arg-type]
                        key_name=matched_key_name,
                    )

        return StreamingResponse(
            _stream_chunks(),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type="text/event-stream",
        )

    logged = False
    try:
        if prefetched_nonstream_payload is not None:
            read_disconnected, payload = False, prefetched_nonstream_payload
        else:
            read_disconnected, payload = await _await_until_disconnect(upstream_resp.aread(), request)
        if read_disconnected or payload is None:
            logged = True
            audit.log_access(
                ip=client_ip,
                method=request.method,
                path=subpath,
                model=req_model,
                stream=False,
                status_code=499,
                duration_ms=(time.monotonic() - t_start) * 1000,
                req_bytes=len(raw_body),
                key_name=matched_key_name,
            )
            return Response(status_code=499, headers=_CORS_HEADERS)

        manager.touch_activity()
        duration_ms = (time.monotonic() - t_start) * 1000
        parsed_metrics: dict[str, int | float | None] | None = None
        inferred_cached_nonstream: int | None = None

        if upstream_resp.status_code == 200 and payload:
            prelim_metrics = extract_multi_protocol_metrics(payload.decode("utf-8", errors="replace"), "")
            prelim_pt = prelim_metrics.get("prompt_tokens")
            prelim_cached = prelim_metrics.get("cached_tokens")
            if (
                is_inference_req
                and manager.active_engine == "vllm_fp8"
                and (prelim_cached is None or prelim_cached == 0)
                and isinstance(prelim_pt, int)
                and prelim_pt > 0
            ):
                inferred_cached_nonstream = await _resolve_vllm_cached_tokens(int(prelim_pt))

        eff_tool_schemas_ns = req_tool_schemas or None
        if using_adapter and upstream_resp.status_code == 200 and payload:
            try:
                chat_obj = json.loads(payload)
            except Exception:
                chat_obj = None
            if isinstance(chat_obj, dict):
                if adapter_route == "messages":
                    converted = chat_to_anthropic_response(
                        chat_obj,
                        req_model or resolved_alias,
                        inferred_cached_tokens=inferred_cached_nonstream,
                        tool_schemas=eff_tool_schemas_ns,
                    )
                elif adapter_route == "responses_compact":
                    converted = chat_to_responses_compaction_response(
                        chat_obj,
                        inferred_cached_tokens=inferred_cached_nonstream,
                    )
                else:
                    converted = chat_to_responses_response(
                        chat_obj,
                        req_model or resolved_alias,
                        bridge=adapter_bridge or resp_bridge,
                        inferred_cached_tokens=inferred_cached_nonstream,
                    )
                payload = json.dumps(converted, ensure_ascii=False).encode("utf-8")
                parsed_metrics = extract_multi_protocol_metrics(payload.decode("utf-8", errors="replace"), "")
                content_type = "application/json"
        elif (
            route == "responses"
            and upstream_resp.status_code == 200
            and payload
            and (
                resp_bridge.active
                or resp_bridge.tool_schemas
                or inferred_cached_nonstream is not None
                or b'"timings"' in payload
            )
        ):
            payload = restore_responses_json_payload(
                payload, resp_bridge, inferred_cached_tokens=inferred_cached_nonstream
            )
        elif upstream_resp.status_code == 200 and payload and route == "messages":
            try:
                anth_obj = json.loads(payload)
            except Exception:
                anth_obj = None
            if isinstance(anth_obj, dict) and enrich_anthropic_json_usage(
                anth_obj,
                inferred_cached_tokens=inferred_cached_nonstream,
                tool_schemas=eff_tool_schemas_ns,
            ):
                payload = json.dumps(anth_obj, ensure_ascii=False).encode("utf-8")
        else:
            payload, parsed_metrics = _normalize_nonstream_chat_payload(
                payload,
                subpath,
                upstream_resp.status_code,
                inferred_cached_tokens=inferred_cached_nonstream,
                tool_schemas=eff_tool_schemas_ns if route == "chat" else None,
            )

        extracted = (
            parsed_metrics
            if parsed_metrics is not None
            else extract_multi_protocol_metrics(payload.decode("utf-8", errors="replace"), "")
        )
        eng_dec_tps, eng_pre_tps = _engine_live_tps()
        perf = _finalize_perf_metrics(
            extracted,
            duration_ms=duration_ms,
            ttft_ms=duration_ms,
            is_stream=False,
            engine_decode_tps=eng_dec_tps if upstream_resp.status_code == 200 else None,
            engine_prefill_tps=eng_pre_tps if upstream_resp.status_code == 200 else None,
        )
        perf = await _fill_vllm_cached_perf(
            extracted,
            perf,
            status_code=upstream_resp.status_code,
            duration_ms=duration_ms,
            ttft_ms=duration_ms,
            is_stream_resp=False,
        )
        if upstream_resp.status_code == 200:
            manager.store.record_api_key_tokens(
                matched_key_id,
                prompt_tokens=perf["prompt_tokens"],  # type: ignore[arg-type]
                completion_tokens=perf["completion_tokens"],  # type: ignore[arg-type]
                cached_tokens=perf["cached_tokens"],  # type: ignore[arg-type]
            )
        logged = True
        audit.log_access(
            ip=client_ip,
            method=request.method,
            path=subpath,
            model=req_model,
            stream=False,
            status_code=upstream_resp.status_code,
            duration_ms=duration_ms,
            ttft_ms=duration_ms,
            req_bytes=len(raw_body),
            resp_bytes=len(payload),
            prompt_tokens=perf["prompt_tokens"],  # type: ignore[arg-type]
            completion_tokens=perf["completion_tokens"],  # type: ignore[arg-type]
            cached_tokens=perf["cached_tokens"],  # type: ignore[arg-type]
            cache_hit_rate=perf["cache_hit_rate"],  # type: ignore[arg-type]
            output_tps=perf["output_tps"],  # type: ignore[arg-type]
            prompt_tps=perf["prompt_tps"],  # type: ignore[arg-type]
            reasoning_effort=req_effort,
            reasoning_tokens=perf.get("reasoning_tokens"),  # type: ignore[arg-type]
            key_name=matched_key_name,
        )
        return Response(
            content=payload,
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=content_type or None,
        )
    finally:
        with anyio.CancelScope(shield=True):
            await upstream_resp.aclose()
            manager.end_request(req_session)
            if not logged:
                audit.log_access(
                    ip=client_ip,
                    method=request.method,
                    path=subpath,
                    model=req_model,
                    stream=False,
                    status_code=499,
                    duration_ms=(time.monotonic() - t_start) * 1000,
                    req_bytes=len(raw_body),
                    key_name=matched_key_name,
                )


@router.api_route("/messages", methods=["POST", "OPTIONS"])
async def proxy_root_messages(request: Request) -> Response:
    return await proxy_openai_v1("messages", request)


@router.api_route("/messages/{sub:path}", methods=["GET", "POST", "OPTIONS"])
async def proxy_root_messages_sub(sub: str, request: Request) -> Response:
    return await proxy_openai_v1(f"messages/{sub}", request)


@router.api_route("/responses", methods=["POST", "OPTIONS"])
async def proxy_root_responses(request: Request) -> Response:
    return await proxy_openai_v1("responses", request)


@router.api_route("/responses/{sub:path}", methods=["GET", "POST", "OPTIONS"])
async def proxy_root_responses_sub(sub: str, request: Request) -> Response:
    return await proxy_openai_v1(f"responses/{sub}", request)


@router.api_route("/chat/completions", methods=["POST", "OPTIONS"])
async def proxy_root_chat(request: Request) -> Response:
    return await proxy_openai_v1("chat/completions", request)


@router.api_route("/completions", methods=["POST", "OPTIONS"])
async def proxy_root_completions(request: Request) -> Response:
    return await proxy_openai_v1("completions", request)
