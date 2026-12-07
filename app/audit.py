from __future__ import annotations

import json
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Any

from app.protocol_adapters import is_inference_access_path

_SECRET_PATTERNS = (
    (re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"), "hf_***REDACTED***"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"), "sk-***REDACTED***"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._-]{10,}"), r"\1***REDACTED***"),
    (re.compile(r"((?:https?|socks5h?)://[^/\s:@]+:)[^@\s]+(@)"), r"\1***REDACTED***\2"),
    (re.compile(r"((?:https?|socks5h?)://)[^/\s:@]+(@)"), r"\1***REDACTED***\2"),
    (re.compile(r"(--token\s+)\S+"), r"\1***REDACTED***"),
    (re.compile(r"(TUNNEL_TOKEN=)\S+"), r"\1***REDACTED***"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9._-]{10,}\b"), "eyJ***REDACTED***"),
    (re.compile(r"\bya29\.[A-Za-z0-9_.-]{16,}"), "ya29.***REDACTED***"),
    (re.compile(r'("(?:refresh_token|access_token|client_secret)"\s*:\s*")[^"]+(")'), r"\1***REDACTED***\2"),
    (re.compile(r"\b1//[A-Za-z0-9_-]{20,}"), "1//***REDACTED***"),
    (re.compile(r"(/api/push/)[A-Za-z0-9_-]{6,}"), r"\1***REDACTED***"),
    (re.compile(r"(/open-apis/bot/v2/hook/)[A-Za-z0-9_-]{8,}"), r"\1***REDACTED***"),
    (re.compile(r"(/api/webhooks/\d+/)[A-Za-z0-9_.-]{10,}"), r"\1***REDACTED***"),
    (re.compile(r"(/bot\d+:)[A-Za-z0-9_-]{15,}"), r"\1***REDACTED***"),
    (re.compile(r"(?i)([?&](?:access_token|token|key|secret|password|auth|sig|signature)=)[^&\s\"']+"), r"\1***REDACTED***"),
)


def redact_secrets(text: str) -> str:
    """Mask accidental secret tokens before storing or displaying logs."""
    result = text
    for pattern, repl in _SECRET_PATTERNS:
        result = pattern.sub(repl, result)
    return result


class AuditLogger:
    """Persistent, bounded JSONL logger for security/operation audits and API access logs."""

    MAX_MEMORY_ITEMS = 500
    MAX_DISK_LINES = 2000

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.op_path = self.data_dir / "operation_logs.jsonl"
        self.access_path = self.data_dir / "access_logs.jsonl"
        self._op_logs: deque[dict[str, Any]] = deque(maxlen=self.MAX_MEMORY_ITEMS)
        self._access_logs: deque[dict[str, Any]] = deque(maxlen=self.MAX_MEMORY_ITEMS)
        self._op_lines_count = self._load_tail(self.op_path, self._op_logs)
        self._access_lines_count = self._load_tail(self.access_path, self._access_logs)

    def _load_tail(self, path: Path, target: deque[dict[str, Any]]) -> int:
        if not path.exists():
            return 0
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for raw in lines[-self.MAX_MEMORY_ITEMS :]:
            raw = raw.strip()
            if not raw:
                continue
            try:
                target.append(json.loads(raw))
            except Exception:
                continue
        return len(lines)

    @staticmethod
    def _append_jsonl(path: Path, entry: dict[str, Any], current_count: int, max_lines: int) -> int:
        line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)

        new_count = current_count + 1
        if new_count > max_lines + 400:
            try:
                all_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                kept = all_lines[-max_lines:]
                tmp = path.with_suffix(".tmp")
                tmp.write_text("\n".join(kept) + "\n", encoding="utf-8")
                os.chmod(tmp, 0o600)
                tmp.replace(path)
                return len(kept)
            except Exception:
                pass
        return new_count

    def log_operation(
        self,
        action: str,
        *,
        level: str = "INFO",
        ip: str = "system",
        detail: str = "",
    ) -> dict[str, Any]:
        now = time.time()
        entry = {
            "ts": round(now, 3),
            "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "level": level,
            "action": action,
            "ip": ip,
            "detail": redact_secrets(detail)[:500],
        }
        self._op_logs.append(entry)
        self._op_lines_count = self._append_jsonl(
            self.op_path, entry, self._op_lines_count, self.MAX_DISK_LINES
        )
        return entry

    def log_access(
        self,
        *,
        ip: str,
        method: str,
        path: str,
        model: str = "",
        stream: bool = False,
        status_code: int,
        duration_ms: float,
        ttft_ms: float | None = None,
        req_bytes: int = 0,
        resp_bytes: int = 0,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        cached_tokens: int | None = None,
        cache_hit_rate: float | None = None,
        output_tps: float | None = None,
        prompt_tps: float | None = None,
        reasoning_effort: str = "",
        reasoning_tokens: int | None = None,
        key_name: str = "",
    ) -> dict[str, Any]:
        now = time.time()
        entry = {
            "ts": round(now, 3),
            "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "ip": ip,
            "method": method,
            "path": path[:160],
            "model": model[:80],
            "stream": stream,
            "status_code": status_code,
            "duration_ms": round(duration_ms, 1),
            "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
            "req_bytes": req_bytes,
            "resp_bytes": resp_bytes,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "cache_hit_rate": round(cache_hit_rate, 1) if cache_hit_rate is not None else None,
            "output_tps": round(output_tps, 1) if output_tps is not None else None,
            "prompt_tps": round(prompt_tps, 1) if prompt_tps is not None else None,
            "reasoning_effort": str(reasoning_effort or "")[:32],
            "reasoning_tokens": reasoning_tokens,
            "key_name": key_name[:40],
        }
        self._access_logs.append(entry)
        self._access_lines_count = self._append_jsonl(
            self.access_path, entry, self._access_lines_count, self.MAX_DISK_LINES
        )
        return entry

    def get_access_summary(self, *, since_ts: float | None = None) -> dict[str, Any]:
        """Aggregate output token speed, TTFT, success rate, and KV cache hit stats from recent requests."""
        tps_values: list[float] = []
        ttft_values: list[float] = []
        latest_tps: float | None = None
        latest_ttft: float | None = None
        latest_hit_rate: float | None = None
        total_cached = 0
        cached_prompt_total = 0

        all_chat = [
            item
            for item in self._access_logs
            if is_inference_access_path(str(item.get("path", "")))
        ]
        recent_pool = (
            [it for it in all_chat if float(it.get("ts") or 0.0) >= since_ts]
            if since_ts is not None
            else all_chat
        )
        if not recent_pool:
            recent_pool = all_chat
        recent_chat = recent_pool[-20:]
        recent_ok = sum(1 for item in recent_chat if item.get("status_code") == 200)
        recent_success_rate = round((recent_ok / len(recent_chat)) * 100.0, 1) if recent_chat else None

        ok_chat = [item for item in all_chat if item.get("status_code") == 200]
        if since_ts is not None:
            session_chat = [it for it in ok_chat if float(it.get("ts") or 0.0) >= since_ts]
            window = session_chat[-50:] if session_chat else ok_chat[-30:]
        else:
            window = ok_chat[-50:]

        for item in window:
            ttft = item.get("ttft_ms")
            if isinstance(ttft, (int, float)) and ttft > 0:
                ttft_val = round(float(ttft), 1)
                ttft_values.append(ttft_val)
                latest_ttft = ttft_val

            tps = item.get("output_tps")
            if tps is None:
                ct = item.get("completion_tokens")
                dur = item.get("duration_ms")
                if ct is not None and ct > 0 and dur is not None and dur > 0:
                    if item.get("stream") and ttft is not None and ct >= 2 and (dur - ttft) >= 50.0:
                        tps = ct / ((dur - ttft) / 1000.0)
                    else:
                        tps = ct / max(0.05, dur / 1000.0)
            if tps is not None and tps > 0:
                tps_val = round(float(tps), 1)
                tps_values.append(tps_val)
                latest_tps = tps_val

            ctok = item.get("cached_tokens")
            ptok = item.get("prompt_tokens")
            if ctok is not None and ptok is not None and ptok > 0:
                total_cached += int(ctok)
                cached_prompt_total += int(ptok)
                hit = item.get("cache_hit_rate")
                if hit is None:
                    hit = min(100.0, max(0.0, (int(ctok) / int(ptok)) * 100.0))
                latest_hit_rate = round(float(hit), 1)

        overall_hit_rate = (
            round(min(100.0, (total_cached / cached_prompt_total) * 100.0), 1)
            if cached_prompt_total > 0
            else None
        )
        avg_tps = round(sum(tps_values) / len(tps_values), 1) if tps_values else None
        avg_ttft = round(sum(ttft_values) / len(ttft_values), 1) if ttft_values else None
        return {
            "latest_output_tps": latest_tps,
            "avg_output_tps": avg_tps,
            "avg_ttft_ms": avg_ttft,
            "latest_ttft_ms": latest_ttft,
            "recent_success_rate": recent_success_rate,
            "latest_cache_hit_rate": latest_hit_rate,
            "overall_cache_hit_rate": overall_hit_rate,
            "total_cached_tokens": total_cached,
        }

    def get_operations(self, limit: int = 200) -> list[dict[str, Any]]:
        n = max(1, min(limit, self.MAX_MEMORY_ITEMS))
        return list(reversed(list(self._op_logs)[-n:]))

    def get_access(self, limit: int = 200) -> list[dict[str, Any]]:
        n = max(1, min(limit, self.MAX_MEMORY_ITEMS))
        return list(reversed(list(self._access_logs)[-n:]))

    def clear(self, target: str) -> None:
        if target in ("operations", "all"):
            self._op_logs.clear()
            self._op_lines_count = 0
            if self.op_path.exists():
                self.op_path.unlink()
        if target in ("access", "all"):
            self._access_logs.clear()
            self._access_lines_count = 0
            if self.access_path.exists():
                self.access_path.unlink()
