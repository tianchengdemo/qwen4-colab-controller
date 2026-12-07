from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import time
from collections import OrderedDict, defaultdict, deque
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from fastapi import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

if TYPE_CHECKING:
    from app.config import AppConfig

SESSION_COOKIE_NAME = "qwen4_admin_session"
PBKDF2_ITERATIONS = 310_000

_TRUSTED_PROXY_NETS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)


def _is_trusted_proxy_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str.strip())
    except ValueError:
        return False
    return any(addr in net for net in _TRUSTED_PROXY_NETS)


def hash_password(password: str, *, salt: bytes | None = None) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256."""
    actual_salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), actual_salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${actual_salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification of a password against a stored PBKDF2 hash."""
    try:
        scheme, iter_s, salt_hex, hash_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_s)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except Exception:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(candidate, expected)


def validate_password_strength(password: str) -> str | None:
    """Return an error reason if password is too weak, else None."""
    if len(password) < 10:
        return "新密码长度至少需要 10 位"
    has_letter = any(ch.isalpha() for ch in password)
    has_digit = any(ch.isdigit() for ch in password)
    if not (has_letter and has_digit):
        return "新密码必须同时包含字母和数字"
    return None


class SessionRegistry:
    """Server-side active session JTI registry supporting instant revocation on logout."""

    MAX_ACTIVE_SESSIONS = 32

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._sessions: OrderedDict[str, int] = OrderedDict()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            now = int(time.time())
            for jti, exp in raw.items():
                if int(exp) > now:
                    self._sessions[str(jti)] = int(exp)
        except Exception:
            self._sessions.clear()

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._sessions), encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(self.path)

    def _prune(self) -> None:
        now = int(time.time())
        expired = [j for j, exp in self._sessions.items() if exp <= now]
        for j in expired:
            del self._sessions[j]
        while len(self._sessions) > self.MAX_ACTIVE_SESSIONS:
            self._sessions.popitem(last=False)

    def register(self, jti: str, exp: int) -> None:
        self._prune()
        self._sessions[jti] = exp
        self._prune()
        self._save()

    def is_active(self, jti: str) -> bool:
        if not jti:
            return False
        exp = self._sessions.get(jti)
        if exp is None:
            return False
        if exp <= int(time.time()):
            del self._sessions[jti]
            self._save()
            return False
        return True

    def revoke(self, jti: str) -> None:
        if jti in self._sessions:
            del self._sessions[jti]
            self._save()

    def revoke_all(self) -> None:
        self._sessions.clear()
        self._save()


def create_session_token(cfg: AppConfig, registry: SessionRegistry | None = None) -> str:
    """Create an HMAC-SHA256 signed session token and register its JTI server-side."""
    now = int(time.time())
    exp = now + cfg.session_ttl_hours * 3600
    jti = secrets.token_hex(12)
    payload = {
        "iat": now,
        "exp": exp,
        "ver": cfg.admin_password_hash[-12:] if cfg.admin_password_hash else "",
        "jti": jti,
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(cfg.session_secret.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
    if registry is not None:
        registry.register(jti, exp)
    return f"{b64}.{sig}"


def parse_session_payload(token: str, cfg: AppConfig, registry: SessionRegistry | None = None) -> dict[str, Any] | None:
    """Verify signature, expiration, password version, and server-side revocation."""
    if not token or "." not in token:
        return None
    b64, sig = token.split(".", 1)
    expected_sig = hmac.new(cfg.session_secret.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return None
    try:
        padding = "=" * (-len(b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(b64 + padding).decode("utf-8"))
        if int(payload.get("exp", 0)) <= int(time.time()):
            return None
        expected_ver = cfg.admin_password_hash[-12:] if cfg.admin_password_hash else ""
        if not hmac.compare_digest(str(payload.get("ver", "")), expected_ver):
            return None
        jti = str(payload.get("jti", ""))
        if registry is not None and not registry.is_active(jti):
            return None
        return payload
    except Exception:
        return None


def verify_session_token(token: str, cfg: AppConfig, registry: SessionRegistry | None = None) -> bool:
    return parse_session_payload(token, cfg, registry=registry) is not None


def derive_csrf_token(session_token: str, cfg: AppConfig) -> str:
    """Derive a CSRF token bound to the active session token."""
    msg = f"csrf:{session_token}".encode("utf-8")
    return hmac.new(cfg.session_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def verify_csrf_token(request: Request, cfg: AppConfig, registry: SessionRegistry | None = None) -> bool:
    """Verify X-CSRF-Token and optional Origin header match."""
    session_token = request.cookies.get(SESSION_COOKIE_NAME, "")
    if not verify_session_token(session_token, cfg, registry=registry):
        return False
    origin = request.headers.get("origin", "").strip()
    if origin:
        host = request.headers.get("host", "").strip().lower()
        parsed = urlparse(origin)
        if not host or parsed.netloc.lower() != host:
            return False
    header_csrf = request.headers.get("x-csrf-token", "").strip()
    if not header_csrf:
        return False
    expected = derive_csrf_token(session_token, cfg)
    return hmac.compare_digest(header_csrf, expected)


def is_https_request(request: Request, cfg: AppConfig) -> bool:
    if request.url.scheme == "https":
        return True
    peer_ip = request.client.host if request.client else ""
    if cfg.trust_proxy_headers and _is_trusted_proxy_ip(peer_ip):
        proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        return proto == "https"
    return False


def get_client_ip(request: Request, cfg: AppConfig) -> str:
    """Resolve real client IP using rightmost non-trusted proxy IP when behind a trusted proxy."""
    peer_ip = request.client.host if request.client else "unknown"
    if not (cfg.trust_proxy_headers and _is_trusted_proxy_ip(peer_ip)):
        return peer_ip

    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        for candidate in reversed(parts):
            try:
                ipaddress.ip_address(candidate)
            except ValueError:
                continue
            if not _is_trusted_proxy_ip(candidate):
                return candidate
        if parts:
            try:
                ipaddress.ip_address(parts[0])
                return parts[0]
            except ValueError:
                pass

    x_real = request.headers.get("x-real-ip", "").strip()
    if x_real:
        try:
            ipaddress.ip_address(x_real)
            return x_real
        except ValueError:
            pass
    return peer_ip


class RateLimiter:
    """Bounded sliding-window failure tracker with temporary IP lockout."""

    MAX_TRACKED_KEYS = 4096

    def __init__(self, *, max_failures: int, window_seconds: int, ban_seconds: int) -> None:
        self.max_failures = max_failures
        self.window_seconds = window_seconds
        self.ban_seconds = ban_seconds
        self._failures: OrderedDict[str, deque[float]] = OrderedDict()
        self._banned_until: OrderedDict[str, float] = OrderedDict()

    def is_blocked(self, key: str) -> tuple[bool, int]:
        now = time.time()
        until = self._banned_until.get(key)
        if until is not None:
            if now < until:
                return True, max(1, int(until - now))
            del self._banned_until[key]
        return False, 0

    def record_failure(self, key: str) -> tuple[bool, int]:
        now = time.time()
        if key not in self._failures and len(self._failures) >= self.MAX_TRACKED_KEYS:
            self._failures.popitem(last=False)
        q = self._failures.setdefault(key, deque())
        self._failures.move_to_end(key)
        cutoff = now - self.window_seconds
        while q and q[0] < cutoff:
            q.popleft()
        q.append(now)
        if len(q) >= self.max_failures:
            if len(self._banned_until) >= self.MAX_TRACKED_KEYS:
                self._banned_until.popitem(last=False)
            self._banned_until[key] = now + self.ban_seconds
            self._banned_until.move_to_end(key)
            q.clear()
            return True, self.ban_seconds
        return False, 0

    def reset(self, key: str) -> None:
        self._failures.pop(key, None)
        self._banned_until.pop(key, None)


class SlidingWindowLimiter:
    """Bounded per-key sliding-window request rate limiter."""

    MAX_TRACKED_KEYS = 4096

    def __init__(self, *, max_requests: int, window_seconds: int) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.time()
        if key not in self._hits and len(self._hits) >= self.MAX_TRACKED_KEYS:
            self._hits.popitem(last=False)
        q = self._hits.setdefault(key, deque())
        self._hits.move_to_end(key)
        cutoff = now - self.window_seconds
        while q and q[0] <= cutoff:
            q.popleft()
        if len(q) >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (now - q[0])) + 1)
            return False, retry_after
        q.append(now)
        return True, 0


class _BodyTooLargeError(BaseException):
    pass


class SecurityASGIMiddleware:
    """Pure ASGI middleware enforcing streaming request size limits and security headers without buffering SSE."""

    MAX_CONTROL_BODY_BYTES = 64 * 1024          # 64 KB for /api/*
    MAX_PROXY_BODY_BYTES = 32 * 1024 * 1024     # 32 MB for /v1/*

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    @staticmethod
    async def _send_json_error(send: Send, status: int, message: str) -> None:
        body = json.dumps({"error": {"message": message, "type": "invalid_request_error"}}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"cache-control", b"no-store"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path: str = scope.get("path", "")
        is_proxy_path = path.startswith("/v1/") or path.startswith(
            ("/messages", "/responses", "/chat/completions", "/completions")
        )
        limit = self.MAX_PROXY_BODY_BYTES if is_proxy_path else self.MAX_CONTROL_BODY_BYTES
        headers = {k.lower(): v for k, v in scope.get("headers", [])}

        content_len_raw = headers.get(b"content-length")
        if content_len_raw is not None:
            try:
                if int(content_len_raw.decode("ascii")) > limit:
                    await self._send_json_error(send, 413, "Request payload too large")
                    return
            except ValueError:
                await self._send_json_error(send, 400, "Invalid Content-Length")
                return

        # Determine if HTTPS for HSTS (only trust X-Forwarded-Proto from trusted proxy IPs)
        scheme = scope.get("scheme", "http")
        peer_ip = str(scope["client"][0]) if scope.get("client") else ""
        xfp = headers.get(b"x-forwarded-proto", b"").decode("latin-1").split(",")[0].strip().lower()
        is_https = scheme == "https" or (_is_trusted_proxy_ip(peer_ip) and xfp == "https")

        received_bytes = 0
        too_large = False
        response_started = False

        async def guarded_receive() -> Message:
            nonlocal received_bytes, too_large
            msg = await receive()
            if msg["type"] == "http.request":
                chunk = msg.get("body", b"")
                received_bytes += len(chunk)
                if received_bytes > limit:
                    too_large = True
                    raise _BodyTooLargeError()
            return msg

        async def hardened_send(message: Message) -> None:
            nonlocal response_started
            if too_large:
                return
            if message["type"] == "http.response.start":
                response_started = True
                raw_headers = list(message.get("headers", []))
                extra: list[tuple[bytes, bytes]] = [
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"permissions-policy", b"geolocation=(), microphone=(), camera=()"),
                    (b"cross-origin-opener-policy", b"same-origin"),
                    (b"cross-origin-resource-policy", b"same-origin"),
                    (b"x-robots-tag", b"noindex, nofollow"),
                    (
                        b"content-security-policy",
                        b"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                        b"img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'",
                    ),
                ]
                if path.startswith("/api/"):
                    extra.append((b"cache-control", b"no-store"))
                elif path == "/" or path.startswith("/static/"):
                    extra.append((b"cache-control", b"no-cache, no-store, must-revalidate"))
                if is_https:
                    extra.append((b"strict-transport-security", b"max-age=31536000; includeSubDomains"))

                existing_keys = {k.lower() for k, _ in raw_headers}
                for k, v in extra:
                    if k not in existing_keys:
                        raw_headers.append((k, v))
                message = {**message, "headers": raw_headers}
            await send(message)

        try:
            await self.app(scope, guarded_receive, hardened_send)
        except _BodyTooLargeError:
            if not response_started:
                await self._send_json_error(send, 413, "Request payload too large")
