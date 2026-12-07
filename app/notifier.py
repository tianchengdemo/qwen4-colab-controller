from __future__ import annotations

import asyncio
import ipaddress
import socket
import time
from typing import Any
from urllib.parse import parse_qs, urlparse, urlunparse

import httpx


_BLOCKED_HOSTS = {
    "localhost",
    "localhost.localdomain",
    "0.0.0.0",
    "metadata",
    "metadata.google.internal",
    "instance-data",
}


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    )


def validate_public_https_url(url: str, *, label: str = "URL") -> str:
    """Validate a public HTTPS URL and block loopback/private SSRF targets."""
    clean = url.strip()
    if not clean:
        return ""
    if len(clean) > 512 or any(ch.isspace() or ord(ch) < 32 for ch in clean):
        raise ValueError(f"{label} 长度超限或包含非法空白字符")

    parsed = urlparse(clean)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(f"{label} 必须使用合法的 https:// 地址")

    host = (parsed.hostname or "").strip().lower()
    if not host or host in _BLOCKED_HOSTS or host.endswith((".local", ".internal", ".localhost")):
        raise ValueError(f"禁止使用本机或内网域名作为 {label}")

    try:
        ip_obj = ipaddress.ip_address(host.strip("[]"))
        if _is_forbidden_ip(ip_obj):
            raise ValueError(f"禁止使用内网或保留地址作为 {label}")
    except ValueError as exc:
        if "禁止使用内网或保留地址" in str(exc):
            raise
    return clean


async def _assert_public_resolved_ip(url: str) -> None:
    """Resolve DNS host and reject private/loopback/link-local targets (anti DNS-rebinding)."""
    host = (urlparse(url).hostname or "").strip().lower().strip("[]")
    if not host:
        raise ValueError("Webhook URL 缺少主机名")
    try:
        ip_obj = ipaddress.ip_address(host)
        if _is_forbidden_ip(ip_obj):
            raise ValueError("Webhook 目标地址指向内网或保留地址，已拦截")
        return
    except ValueError as exc:
        if "已拦截" in str(exc):
            raise

    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(raw_ip)
            if _is_forbidden_ip(resolved_ip):
                raise ValueError("Webhook 域名解析指向内网或保留地址，已拦截")
        except ValueError as exc:
            if "已拦截" in str(exc):
                raise


def validate_webhook_url(url: str) -> str:
    """Validate an HTTPS webhook URL and block loopback/private SSRF targets."""
    return validate_public_https_url(url, label="Webhook URL")


def mask_webhook_url(url: str) -> str:
    """Mask secret path/query parts of a webhook URL while keeping its host visible."""
    if not url:
        return ""
    parsed = urlparse(url)
    host = parsed.netloc or ""
    tail = url[-4:] if len(url) > 8 else "****"
    return f"{parsed.scheme}://{host}/...{tail}"


def build_webhook_payload(
    url: str, event: str, message: str, *, title: str = ""
) -> tuple[str, dict[str, Any]]:
    """Build platform-specific webhook target URL and JSON body."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""

    if host.endswith(("open.feishu.cn", "open.larksuite.com")):
        return url, {"msg_type": "text", "content": {"text": message}}
    if host.endswith("oapi.dingtalk.com"):
        return url, {"msgtype": "text", "text": {"content": message}}
    if host.endswith("qyapi.weixin.qq.com"):
        return url, {"msgtype": "text", "text": {"content": message}}
    if host == "api.telegram.org" and "/bot" in path:
        qs = parse_qs(parsed.query)
        chat_id = (qs.get("chat_id") or [""])[0]
        clean_url = urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))
        body: dict[str, Any] = {"text": message}
        if chat_id:
            body["chat_id"] = chat_id
        return clean_url, body
    if host.endswith(("discord.com", "discordapp.com")) and "/api/webhooks" in path:
        return url, {"content": message}
    return url, {
        "title": f"[Colab 控制台] {title}" if title else "[Colab 控制台] 通知",
        "content": message,
        "text": message,
        "event": event,
        "ts": int(time.time()),
    }


def _is_known_vendor_webhook(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    if host.endswith(("open.feishu.cn", "open.larksuite.com", "oapi.dingtalk.com", "qyapi.weixin.qq.com")):
        return True
    if host == "api.telegram.org" and "/bot" in path:
        return True
    if host.endswith(("discord.com", "discordapp.com")) and "/api/webhooks" in path:
        return True
    return False


class WebhookNotifier:
    """Non-blocking HTTPS webhook sender for runtime & security alerts."""

    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self._client = client

    async def _post_json(self, target_url: str, payload: dict[str, Any]) -> httpx.Response:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; ColabController/1.0)"}
        if self._client is not None:
            return await self._client.post(
                target_url, json=payload, headers=headers, timeout=10.0, follow_redirects=False
            )
        await _assert_public_resolved_ip(target_url)
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as cli:
            return await cli.post(target_url, json=payload, headers=headers, follow_redirects=False)

    async def send(self, url: str, event: str, title: str, detail: str = "") -> tuple[bool, str]:
        if not url:
            return False, "未配置 Webhook URL"
        message = f"[Colab 控制台] {title}\n{detail}".strip() if detail else f"[Colab 控制台] {title}"
        target_url, payload = build_webhook_payload(url, event, message, title=title)
        try:
            resp = await self._post_json(target_url, payload)
            if resp.status_code in (400, 422) and not _is_known_vendor_webhook(url):
                # Fallback to minimal {"content": ...} payload for strict custom push endpoints
                resp = await self._post_json(target_url, {"content": message})
            if 200 <= resp.status_code < 300:
                return True, f"推送成功 (HTTP {resp.status_code})"
            return False, f"推送返回 HTTP {resp.status_code}: {resp.text[:160]}"
        except Exception as exc:
            return False, f"推送异常: {exc}"

    def fire_and_forget(self, url: str, event: str, title: str, detail: str = "") -> None:
        if not url:
            return

        async def _runner() -> None:
            try:
                await self.send(url, event, title, detail)
            except Exception:
                pass

        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_runner())
        except RuntimeError:
            pass
