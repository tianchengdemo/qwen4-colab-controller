from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from app.audit import AuditLogger
from app.colab_manager import ColabManager, ColabRunner
from app.config import ConfigStore, ConfigUpdate
from app.notifier import validate_webhook_url
from app.proxy import router as proxy_router
from app.security import (
    SESSION_COOKIE_NAME,
    RateLimiter,
    SecurityASGIMiddleware,
    SessionRegistry,
    SlidingWindowLimiter,
    create_session_token,
    derive_csrf_token,
    get_client_ip,
    is_https_request,
    parse_session_payload,
    validate_password_strength,
    verify_csrf_token,
    verify_password,
)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"


class LoginPayload(BaseModel):
    password: str = Field(min_length=1, max_length=256)


class ChangePasswordPayload(BaseModel):
    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=10, max_length=256)


class StopSessionPayload(BaseModel):
    target: str = Field(min_length=1, max_length=128)


class AdoptSessionPayload(BaseModel):
    endpoint: str = Field(min_length=1, max_length=128)


class ClearAuditPayload(BaseModel):
    target: Literal["operations", "access", "all"] = "all"


class IdleAutoStopPayload(BaseModel):
    enabled: bool
    idle_timeout_minutes: int | None = Field(default=None, ge=0, le=1440)


class CreateApiKeyPayload(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    rpm_limit: int = Field(default=0, ge=0, le=10000)
    token_quota: int = Field(default=0, ge=0, le=100_000_000_000)


class UpdateApiKeyLimitsPayload(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=40)
    rpm_limit: int | None = Field(default=None, ge=0, le=10000)
    token_quota: int | None = Field(default=None, ge=0, le=100_000_000_000)


class ToggleApiKeyPayload(BaseModel):
    enabled: bool


class ConfigImportPayload(BaseModel):
    backup: dict[str, Any]


class WebhookTestPayload(BaseModel):
    url: str = Field(default="", max_length=512)


def create_app(
    *,
    data_dir: Path | None = None,
    runner: ColabRunner | None = None,
    watchdog_interval: float = 5.0,
    health_check_interval: float = 30.0,
    metrics_poll_interval: float = 25.0,
    enable_watchdog: bool = True,
    allow_local_upstream: bool = False,
    background_startup_probe: bool | None = None,
) -> FastAPI:
    resolved_data_dir = Path(data_dir) if data_dir else Path(os.environ.get("QWEN4_DATA_DIR", BASE_DIR / "data"))
    store = ConfigStore(resolved_data_dir)
    audit = AuditLogger(resolved_data_dir)
    registry = SessionRegistry(resolved_data_dir / "sessions.json")
    manager = ColabManager(
        store,
        runner=runner,
        audit=audit,
        watchdog_interval=watchdog_interval,
        health_check_interval=health_check_interval,
        metrics_poll_interval=metrics_poll_interval,
        allow_local_upstream=allow_local_upstream,
    )

    use_bg_probe = (runner is None) if background_startup_probe is None else background_startup_probe

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.proxy_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=600.0, write=60.0, pool=15.0),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
        )

        async def _startup_probes() -> None:
            try:
                await manager.recover_or_cleanup_on_startup()
                await manager.check_cli_auth(force=True)
                await manager.list_colab_sessions(force=True)
                if manager.state.value == "RUNNING":
                    if manager.active_engine == "vllm_fp8" and manager.upstream_url:
                        await manager.sample_vllm_cache_delta(
                            app.state.proxy_client,
                            session=manager.active_session_name,
                            upstream_url=manager.upstream_url,
                            upstream_key=manager.upstream_api_key or "",
                            init_only=True,
                        )
                    await manager.poll_remote_metrics()
            except Exception as exc:
                manager.log(f"后台启动巡检异常: {exc}")
            finally:
                manager.startup_probe_in_progress = False

        if enable_watchdog:
            manager.auto_resume_interrupted_deploy = True

        manager.startup_probe_in_progress = True
        startup_task: asyncio.Task[None] | None = None
        if use_bg_probe:
            startup_task = asyncio.create_task(_startup_probes())
        else:
            await _startup_probes()

        if enable_watchdog:
            manager.start_watchdog()
        try:
            yield
        finally:
            if startup_task and not startup_task.done():
                startup_task.cancel()
                try:
                    await startup_task
                except (asyncio.CancelledError, Exception):
                    pass
            await manager.shutdown()
            await app.state.proxy_client.aclose()

    app = FastAPI(
        title="Colab Controller",
        version="0.3.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(SecurityASGIMiddleware)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    app.state.store = store
    app.state.audit = audit
    app.state.registry = registry
    app.state.manager = manager
    app.state.auth_limiter = RateLimiter(max_failures=5, window_seconds=300, ban_seconds=900)
    app.state.api_key_limiter = RateLimiter(max_failures=20, window_seconds=300, ban_seconds=900)
    app.state.public_limiter = SlidingWindowLimiter(max_requests=60, window_seconds=10)
    app.state.reveal_limiter = SlidingWindowLimiter(max_requests=6, window_seconds=60)
    pw_hash_sem = asyncio.Semaphore(4)
    app.include_router(proxy_router)

    def require_admin(request: Request) -> None:
        cfg = store.config
        token = request.cookies.get(SESSION_COOKIE_NAME, "")
        if not parse_session_payload(token, cfg, registry=registry):
            raise HTTPException(status_code=401, detail="未登录或会话已过期")
        if request.method in ("POST", "PUT", "DELETE", "PATCH"):
            if not verify_csrf_token(request, cfg, registry=registry):
                raise HTTPException(status_code=403, detail="CSRF 校验失败，请刷新页面后重试")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/robots.txt")
    async def robots_txt() -> Response:
        return Response(content="User-agent: *\nDisallow: /\n", media_type="text/plain")

    @app.get("/health")
    async def health_check() -> dict[str, str]:
        return {"status": "ok", "runtime_state": manager.state.value}

    @app.get("/api/public/status")
    async def api_public_status(request: Request) -> JSONResponse:
        client_ip = get_client_ip(request, store.config)
        allowed, retry_after = app.state.public_limiter.allow(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(retry_after)},
                content={"detail": f"请求过于频繁，请 {retry_after} 秒后再试"},
            )
        return JSONResponse(status_code=200, content=manager.get_public_status())

    @app.get("/api/auth/status")
    async def auth_status(request: Request) -> dict[str, Any]:
        cfg = store.config
        token = request.cookies.get(SESSION_COOKIE_NAME, "")
        authed = parse_session_payload(token, cfg, registry=registry) is not None
        return {
            "authenticated": authed,
            "csrf_token": derive_csrf_token(token, cfg) if authed else "",
            "using_initial_password": store.initial_password_path.exists() if authed else False,
        }

    @app.post("/api/auth/login")
    async def auth_login(payload: LoginPayload, request: Request) -> JSONResponse:
        cfg = store.config
        limiter: RateLimiter = app.state.auth_limiter
        client_ip = get_client_ip(request, cfg)
        blocked, retry_after = limiter.is_blocked(client_ip)
        if blocked:
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(retry_after)},
                content={"detail": f"登录失败次数过多，请 {retry_after} 秒后再试"},
            )

        async with pw_hash_sem:
            pw_ok = await asyncio.to_thread(verify_password, payload.password, cfg.admin_password_hash)
        if not pw_ok:
            now_blocked, ban_sec = limiter.record_failure(client_ip)
            audit.log_operation(
                "auth.login_failed",
                level="WARN",
                ip=client_ip,
                detail=f"密码错误{'（已触发封禁 ' + str(ban_sec) + 's）' if now_blocked else ''}",
            )
            if now_blocked:
                manager.log(f"安全告警：IP {client_ip} 登录连续失败已被封禁 {ban_sec}s")
                manager.notify("auth.login_banned", "控制台登录防爆破触发封禁", f"IP={client_ip}, 封禁={ban_sec}s")
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(ban_sec)},
                    content={"detail": f"登录失败次数过多，请 {ban_sec} 秒后再试"},
                )
            return JSONResponse(status_code=401, content={"detail": "管理员密码错误"})

        limiter.reset(client_ip)
        session_token = create_session_token(cfg, registry=registry)
        csrf_token = derive_csrf_token(session_token, cfg)
        audit.log_operation("auth.login_ok", ip=client_ip, detail="管理员登录成功")
        resp = JSONResponse(
            content={
                "ok": True,
                "csrf_token": csrf_token,
                "using_initial_password": store.initial_password_path.exists(),
            }
        )
        resp.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=session_token,
            httponly=True,
            secure=is_https_request(request, cfg),
            samesite="strict",
            max_age=cfg.session_ttl_hours * 3600,
            path="/",
        )
        return resp

    @app.post("/api/auth/logout")
    async def auth_logout(request: Request, _: None = Depends(require_admin)) -> JSONResponse:
        cfg = store.config
        client_ip = get_client_ip(request, cfg)
        token = request.cookies.get(SESSION_COOKIE_NAME, "")
        payload = parse_session_payload(token, cfg, registry=registry)
        if payload and payload.get("jti"):
            registry.revoke(str(payload["jti"]))
        audit.log_operation("auth.logout", ip=client_ip, detail="管理员已注销会话")
        resp = JSONResponse(content={"ok": True})
        resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return resp

    @app.post("/api/auth/change-password")
    async def auth_change_password(
        payload: ChangePasswordPayload, request: Request, _: None = Depends(require_admin)
    ) -> JSONResponse:
        cfg = store.config
        client_ip = get_client_ip(request, cfg)
        async with pw_hash_sem:
            pw_ok = await asyncio.to_thread(verify_password, payload.current_password, cfg.admin_password_hash)
        if not pw_ok:
            audit.log_operation("auth.change_pw_failed", level="WARN", ip=client_ip, detail="当前密码不正确")
            return JSONResponse(status_code=400, content={"detail": "当前密码不正确"})

        weak_reason = validate_password_strength(payload.new_password)
        if weak_reason:
            return JSONResponse(status_code=400, content={"detail": weak_reason})

        store.set_admin_password(payload.new_password)
        registry.revoke_all()
        new_cfg = store.config
        session_token = create_session_token(new_cfg, registry=registry)
        csrf_token = derive_csrf_token(session_token, new_cfg)
        resp = JSONResponse(content={"ok": True, "csrf_token": csrf_token})
        resp.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=session_token,
            httponly=True,
            secure=is_https_request(request, new_cfg),
            samesite="strict",
            max_age=new_cfg.session_ttl_hours * 3600,
            path="/",
        )
        manager.log("管理员密码已更新，所有旧会话已自动失效")
        audit.log_operation("auth.password_changed", level="WARN", ip=client_ip, detail="管理员修改密码，旧会话已全部吊销")
        return resp

    @app.get("/api/status")
    async def api_status(
        request: Request, refresh_auth: bool = False, _: None = Depends(require_admin)
    ) -> dict[str, Any]:
        await manager.check_cli_auth(force=refresh_auth)
        if refresh_auth:
            await manager.list_colab_sessions(force=True)
            await manager.poll_remote_metrics()
        base_url = str(request.base_url).rstrip("/")
        if is_https_request(request, store.config) and base_url.startswith("http://"):
            base_url = "https://" + base_url[7:]
        return manager.get_status(base_url=base_url)

    @app.post("/api/start")
    async def api_start(request: Request, _: None = Depends(require_admin)) -> JSONResponse:
        client_ip = get_client_ip(request, store.config)
        res = await manager.start_background(trigger_ip=client_ip)
        code = 200 if res.get("accepted") else 400
        return JSONResponse(status_code=code, content=res)

    @app.post("/api/stop")
    async def api_stop(request: Request, _: None = Depends(require_admin)) -> dict[str, Any]:
        client_ip = get_client_ip(request, store.config)
        return await manager.stop(reason="manual", trigger_ip=client_ip)

    @app.post("/api/redeploy")
    async def api_redeploy(request: Request, _: None = Depends(require_admin)) -> JSONResponse:
        client_ip = get_client_ip(request, store.config)
        res = await manager.redeploy_current_background(trigger_ip=client_ip)
        code = 200 if res.get("accepted") else 400
        return JSONResponse(status_code=code, content=res)

    @app.post("/api/upgrade-now")
    async def api_upgrade_now(request: Request, _: None = Depends(require_admin)) -> JSONResponse:
        client_ip = get_client_ip(request, store.config)
        res = await manager.trigger_upgrade_check_now(trigger_ip=client_ip)
        code = 200 if res.get("accepted") else 400
        return JSONResponse(status_code=code, content=res)

    @app.post("/api/keepalive")
    async def api_keepalive(request: Request, _: None = Depends(require_admin)) -> dict[str, Any]:
        client_ip = get_client_ip(request, store.config)
        manager.touch_activity(force_persist=True)
        audit.log_operation("runtime.keepalive", ip=client_ip, detail="手动刷新自动停机倒计时")
        return {"ok": True, "last_activity_at": manager.last_activity_at}

    @app.post("/api/idle-auto-stop")
    async def api_idle_auto_stop(
        payload: IdleAutoStopPayload, request: Request, _: None = Depends(require_admin)
    ) -> dict[str, Any]:
        client_ip = get_client_ip(request, store.config)
        return manager.set_idle_auto_stop(
            payload.enabled,
            idle_timeout_minutes=payload.idle_timeout_minutes,
            trigger_ip=client_ip,
        )

    @app.get("/api/sessions")
    async def api_sessions(force: bool = True, _: None = Depends(require_admin)) -> dict[str, Any]:
        items = await manager.list_colab_sessions(force=force)
        return {"sessions": items}

    @app.post("/api/sessions/stop")
    async def api_sessions_stop(
        payload: StopSessionPayload, request: Request, _: None = Depends(require_admin)
    ) -> dict[str, Any]:
        client_ip = get_client_ip(request, store.config)
        return await manager.stop_colab_session(payload.target.strip(), trigger_ip=client_ip)

    @app.post("/api/sessions/stop-all")
    async def api_sessions_stop_all(request: Request, _: None = Depends(require_admin)) -> dict[str, Any]:
        client_ip = get_client_ip(request, store.config)
        return await manager.stop_all_colab_sessions(trigger_ip=client_ip)

    @app.post("/api/sessions/adopt")
    async def api_sessions_adopt(
        payload: AdoptSessionPayload, request: Request, _: None = Depends(require_admin)
    ) -> JSONResponse:
        client_ip = get_client_ip(request, store.config)
        res = await manager.adopt_session_background(payload.endpoint.strip(), trigger_ip=client_ip)
        code = 200 if res.get("accepted") else 400
        return JSONResponse(status_code=code, content=res)

    @app.get("/api/config")
    async def api_get_config(_: None = Depends(require_admin)) -> dict[str, Any]:
        return store.config.to_public_dict()

    @app.post("/api/config")
    async def api_update_config(
        patch: ConfigUpdate, request: Request, _: None = Depends(require_admin)
    ) -> dict[str, Any]:
        client_ip = get_client_ip(request, store.config)
        updated = store.update_config(patch)
        manager.clear_upgrade_cooldowns()
        if (patch.idle_timeout_minutes is not None or patch.idle_auto_stop_enabled) and manager.state.value == "RUNNING":
            manager.touch_activity()
        changed_keys = sorted(patch.model_dump(exclude_none=True).keys())
        audit.log_operation(
            "config.updated",
            ip=client_ip,
            detail=f"更新字段: {', '.join(changed_keys) if changed_keys else '无'} (gpu={updated.gpu_type}, engine={updated.engine})",
        )
        if patch.colab_auth_mode is not None:
            await manager.check_cli_auth(force=True)
        return {"ok": True, "config": updated.to_public_dict()}

    @app.get("/api/config/export")
    async def api_export_config(
        request: Request, _: None = Depends(require_admin)
    ) -> dict[str, Any]:
        client_ip = get_client_ip(request, store.config)
        backup = store.export_backup()
        audit.log_operation(
            "config.exported",
            level="INFO",
            ip=client_ip,
            detail="导出脱敏配置备份",
        )
        return backup

    @app.post("/api/config/import")
    async def api_import_config(
        payload: ConfigImportPayload, request: Request, _: None = Depends(require_admin)
    ) -> JSONResponse:
        client_ip = get_client_ip(request, store.config)
        try:
            updated = store.import_backup(payload.backup)
        except (ValueError, ValidationError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        manager.clear_upgrade_cooldowns()
        audit.log_operation(
            "config.imported",
            level="WARN",
            ip=client_ip,
            detail=f"导入脱敏配置参数 (gpu={updated.gpu_type})",
        )
        await manager.check_cli_auth(force=True)
        return JSONResponse(status_code=200, content={"ok": True, "config": updated.to_public_dict()})

    @app.post("/api/reveal-key")
    async def api_reveal_key(request: Request, _: None = Depends(require_admin)) -> JSONResponse:
        client_ip = get_client_ip(request, store.config)
        allowed, retry_after = app.state.reveal_limiter.allow(client_ip)
        if not allowed:
            audit.log_operation("security.reveal_rate_limited", level="WARN", ip=client_ip, detail="查看主密钥请求过于频繁")
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(retry_after)},
                content={"detail": f"操作过于频繁，请 {retry_after} 秒后再试"},
            )
        audit.log_operation("security.reveal_gateway_key", ip=client_ip, detail="管理员查看 Gateway API Key")
        return JSONResponse(status_code=200, content={"api_key": store.config.gateway_api_key})

    @app.post("/api/rotate-key")
    async def api_rotate_key(request: Request, _: None = Depends(require_admin)) -> dict[str, Any]:
        client_ip = get_client_ip(request, store.config)
        new_key = store.rotate_gateway_key()
        audit.log_operation("security.rotate_gateway_key", level="WARN", ip=client_ip, detail="管理员重置了 Gateway API Key")
        return {"ok": True, "api_key": new_key}

    @app.post("/api/keys")
    async def api_create_subkey(
        payload: CreateApiKeyPayload, request: Request, _: None = Depends(require_admin)
    ) -> JSONResponse:
        client_ip = get_client_ip(request, store.config)
        try:
            entry = store.create_api_key(
                payload.name,
                rpm_limit=payload.rpm_limit,
                token_quota=payload.token_quota,
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        audit.log_operation(
            "security.subkey_created",
            ip=client_ip,
            detail=f"创建子密钥: {entry.name} ({entry.id}, rpm={entry.rpm_limit}, quota={entry.token_quota})",
        )
        return JSONResponse(status_code=200, content={"ok": True, "entry": entry.to_public(), "api_key": entry.key})

    @app.patch("/api/keys/{key_id}")
    async def api_update_subkey(
        key_id: str, payload: UpdateApiKeyLimitsPayload, request: Request, _: None = Depends(require_admin)
    ) -> JSONResponse:
        client_ip = get_client_ip(request, store.config)
        try:
            updated = store.update_api_key_limits(
                key_id,
                name=payload.name,
                rpm_limit=payload.rpm_limit,
                token_quota=payload.token_quota,
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        if updated is None:
            return JSONResponse(status_code=404, content={"detail": "未找到该子密钥"})
        audit.log_operation(
            "security.subkey_updated",
            ip=client_ip,
            detail=f"更新子密钥配额: {updated.name} ({key_id}, rpm={updated.rpm_limit}, quota={updated.token_quota})",
        )
        return JSONResponse(status_code=200, content={"ok": True, "entry": updated.to_public()})

    @app.post("/api/keys/{key_id}/reset-usage")
    async def api_reset_subkey_usage(
        key_id: str, request: Request, _: None = Depends(require_admin)
    ) -> JSONResponse:
        client_ip = get_client_ip(request, store.config)
        updated = store.reset_api_key_usage(key_id)
        if updated is None:
            return JSONResponse(status_code=404, content={"detail": "未找到该子密钥"})
        audit.log_operation(
            "security.subkey_usage_reset",
            level="WARN",
            ip=client_ip,
            detail=f"清零子密钥用量: {updated.name} ({key_id})",
        )
        return JSONResponse(status_code=200, content={"ok": True, "entry": updated.to_public()})

    @app.post("/api/keys/{key_id}/toggle")
    async def api_toggle_subkey(
        key_id: str, payload: ToggleApiKeyPayload, request: Request, _: None = Depends(require_admin)
    ) -> JSONResponse:
        client_ip = get_client_ip(request, store.config)
        updated = store.toggle_api_key(key_id, payload.enabled)
        if updated is None:
            return JSONResponse(status_code=404, content={"detail": "未找到该子密钥"})
        audit.log_operation(
            "security.subkey_toggled",
            ip=client_ip,
            detail=f"子密钥 {updated.name} ({key_id}) -> {'启用' if payload.enabled else '禁用'}",
        )
        return JSONResponse(status_code=200, content={"ok": True, "entry": updated.to_public()})

    @app.delete("/api/keys/{key_id}")
    async def api_delete_subkey(
        key_id: str, request: Request, _: None = Depends(require_admin)
    ) -> JSONResponse:
        client_ip = get_client_ip(request, store.config)
        if not store.delete_api_key(key_id):
            return JSONResponse(status_code=404, content={"detail": "未找到该子密钥"})
        audit.log_operation("security.subkey_deleted", level="WARN", ip=client_ip, detail=f"删除子密钥: {key_id}")
        return JSONResponse(status_code=200, content={"ok": True})

    @app.post("/api/webhook/test")
    async def api_webhook_test(
        payload: WebhookTestPayload, request: Request, _: None = Depends(require_admin)
    ) -> JSONResponse:
        client_ip = get_client_ip(request, store.config)
        raw_url = payload.url.strip()
        if not raw_url or "/..." in raw_url:
            target_url = store.config.webhook_url
        else:
            try:
                target_url = validate_webhook_url(raw_url)
            except ValueError as exc:
                return JSONResponse(status_code=400, content={"ok": False, "detail": str(exc)})
        ok, msg = await manager.notifier.send(
            target_url,
            "webhook.test",
            "Webhook 测试通知",
            f"来自 Colab 控制台的推送验证（触发 IP={client_ip}）",
        )
        return JSONResponse(status_code=200 if ok else 400, content={"ok": ok, "message": msg})

    @app.post("/api/benchmark")
    async def api_benchmark(request: Request, _: None = Depends(require_admin)) -> JSONResponse:
        client_ip = get_client_ip(request, store.config)
        try:
            res = await manager.run_quick_benchmark(app.state.proxy_client)
        except Exception as exc:
            return JSONResponse(status_code=400, content={"ok": False, "detail": str(exc)})
        audit.log_operation(
            "runtime.benchmark",
            ip=client_ip,
            detail=f"speed={res.get('output_tps')} tok/s, hit={res.get('cache_hit_rate')}%, ttft={res.get('first_ttft_ms')}->{res.get('cached_ttft_ms')}ms",
        )
        return JSONResponse(status_code=200, content=res)

    @app.get("/api/logs")
    async def api_logs(limit: int = 200, _: None = Depends(require_admin)) -> dict[str, Any]:
        items = list(manager.logs)[-max(1, min(limit, 600)) :]
        return {"logs": items}

    @app.get("/api/remote-logs")
    async def api_remote_logs(lines: int = 120, _: None = Depends(require_admin)) -> JSONResponse:
        res = await manager.fetch_remote_engine_logs(lines=lines)
        code = 200 if res.get("ok") else 400
        return JSONResponse(status_code=code, content=res)

    @app.get("/api/audit/operations")
    async def api_audit_operations(limit: int = 200, _: None = Depends(require_admin)) -> dict[str, Any]:
        return {"items": audit.get_operations(limit=limit)}

    @app.get("/api/audit/access")
    async def api_audit_access(limit: int = 200, _: None = Depends(require_admin)) -> dict[str, Any]:
        return {"items": audit.get_access(limit=limit)}

    @app.post("/api/audit/clear")
    async def api_audit_clear(
        payload: ClearAuditPayload, request: Request, _: None = Depends(require_admin)
    ) -> dict[str, Any]:
        client_ip = get_client_ip(request, store.config)
        audit.clear(payload.target)
        audit.log_operation("audit.cleared", level="WARN", ip=client_ip, detail=f"清空日志类型: {payload.target}")
        return {"ok": True}

    return app


app = create_app()
