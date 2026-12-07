from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable

import httpx
import pytest
import pytest_asyncio
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.colab_manager import CommandResult, RuntimeState, SubprocessColabRunner
from app.main import create_app


class FakeColabRunner:
    """Fake CLI runner simulating google-colab-cli lifecycle, fallback, telemetry, and sessions."""

    def __init__(self, upstream_url: str, *, fail_new_gpus: set[str] | None = None, healed_url: str | None = None) -> None:
        self.upstream_url = upstream_url
        self.healed_url = healed_url or upstream_url
        self.fail_new_gpus = fail_new_gpus or set()
        self.calls: list[list[str]] = []
        self.active_sessions: list[dict[str, str]] = []
        self.proxy: str = ""
        self.bind_calls: list[tuple[str, str]] = []
        self.balance_cu: float = 2500.0
        self.drivemount_fail: bool = False
        self.heal_mode: str = "healed"
        self.exec_fail: bool = False

    def set_proxy(self, proxy: str) -> None:
        self.proxy = proxy

    async def bind_remote_endpoint(
        self, endpoint: str, session_name: str, *, auth_mode: str = "oauth2"
    ) -> CommandResult:
        self.bind_calls.append((endpoint, session_name))
        for item in self.active_sessions:
            if item["endpoint"] == endpoint:
                item["name"] = session_name
                return CommandResult(0, "ADOPTED_OK", "")
        return CommandResult(1, "", f"Endpoint {endpoint} not found")

    def find_binary(self) -> str | None:
        return "/usr/local/bin/colab"

    async def run_command(
        self,
        args: list[str],
        *,
        timeout: float | None = 30.0,
        on_line: Callable[[str], None] | None = None,
    ) -> CommandResult:
        self.calls.append(args)
        if "whoami" in args:
            return CommandResult(
                0,
                "Auth provider: oauth2\nEmail:         demo-user@example.com\nExpires in:    59m",
                "",
            )
        if "usage" in args:
            return CommandResult(
                0,
                f"Current balance: {self.balance_cu:.2f} compute units\nUsage rate: 0.00/hr\nActive assignments: 0",
                "",
            )
        if "drivemount" in args:
            if self.drivemount_fail:
                return CommandResult(1, "[colab] REQUIRED: Google Drive Authorization needed.", "")
            return CommandResult(0, "Mounted at /content/drive", "")
        if "sessions" in args:
            if not self.active_sessions:
                return CommandResult(0, "[colab] No active sessions found on server.", "")
            lines = [
                f"[{s['name']}] {s['endpoint']} | Hardware: {s['gpu']} | Shape: High-RAM | Variant: GPU"
                for s in self.active_sessions
            ]
            return CommandResult(0, "\n".join(lines), "")
        if "new" in args:
            gpu = args[args.index("--gpu") + 1] if "--gpu" in args else "CPU"
            name = args[args.index("-s") + 1] if "-s" in args else "default"
            if gpu in self.fail_new_gpus:
                return CommandResult(1, f"[colab] Capacity unavailable for {gpu}", "")
            ep = "m-s-test123" if name == "qwen4-vibe" else f"m-s-{name}"
            self.active_sessions = [s for s in self.active_sessions if s["name"] != name]
            self.active_sessions.append({"name": name, "endpoint": ep, "gpu": gpu})
            if on_line:
                on_line(f"Allocating {gpu} runtime...")
            return CommandResult(0, "Session created", "")
        if "exec" in args:
            script_arg = args[args.index("-f") + 1] if "-f" in args else ""
            content = Path(script_arg).read_text(encoding="utf-8") if script_arg and Path(script_arg).exists() else ""
            if "QWEN4_HEALED_TUNNEL" in content:
                if self.heal_mode == "engine_dead":
                    return CommandResult(2, "QWEN4_ENGINE_DEAD: Connection refused", "")
                if self.heal_mode == "vm_dead":
                    return CommandResult(1, "[colab] Session not found", "")
                return CommandResult(0, f"QWEN4_HEALED_TUNNEL:{self.healed_url}", "")
            if "QWEN4_REMOTE_LOGS_JSON" in content:
                log_payload = {
                    "engine_file": "/content/vllm_server.log",
                    "engine_tail": "INFO engine ready token=hf_secrettoken123456",
                    "tunnel_tail": "INF Registered tunnel connection",
                }
                return CommandResult(0, "QWEN4_REMOTE_LOGS_JSON:" + json.dumps(log_payload), "")
            if "QWEN4_SLOT_SAVED" in content:
                return CommandResult(0, "QWEN4_SLOT_SAVED:slot0_mock.bin", "")
            if "QWEN4_METRICS_JSON" in content:
                metrics = {
                    "cpu_pct": 24.5,
                    "ram_used_gb": 18.2,
                    "ram_total_gb": 120.0,
                    "disk_used_gb": 45.0,
                    "disk_total_gb": 200.0,
                    "gpu_name": "NVIDIA H100 80GB",
                    "gpu_util_pct": 68.0,
                    "vram_used_gb": 42.1,
                    "vram_total_gb": 80.0,
                    "gpu_temp_c": 54.0,
                    "gpu_power_w": 210.0,
                    "kv_cache_pct": 31.4,
                    "requests_running": 1,
                    "requests_waiting": 0,
                }
                return CommandResult(0, "QWEN4_METRICS_JSON:" + json.dumps(metrics), "")
            if self.exec_fail:
                return CommandResult(1, "unexpected cli glitch", "")
            if on_line:
                on_line("QWEN4_STAGE:installing")
                on_line("QWEN4_STAGE:loading")
                on_line("[remote] Starting model server...")
                payload = {
                    "engine": "vllm_fp8",
                    "tunnel_url": self.upstream_url,
                    "gpu_name": "NVIDIA RTX PRO 6000 Blackwell",
                    "vram_gb": 96.0,
                    "ram_gb": 120.0,
                    "disk_free_gb": 150.0,
                    "model_file": "slugger2333/Qwen4-35B-A3B-FP8-Abliterated",
                }
                on_line("QWEN4_READY_JSON:" + json.dumps(payload))
            return CommandResult(0, "ok", "")
        if "stop" in args:
            target = args[args.index("-s") + 1] if "-s" in args else ""
            self.active_sessions = [s for s in self.active_sessions if s["name"] != target and s["endpoint"] != target]
            return CommandResult(0, "Stopped", "")
        return CommandResult(0, "", "")


@pytest_asyncio.fixture
async def mock_upstream():
    """Local mock upstream server mimicking vLLM/llama-server OpenAI & health endpoints."""
    up = FastAPI()
    received_auth: list[str] = []
    received_bodies: list[dict] = []

    @up.get("/health")
    async def health():
        return {"status": "ok"}

    @up.get("/v1/models")
    async def models(request: Request):
        received_auth.append(request.headers.get("authorization", ""))
        return {"object": "list", "data": [{"id": "qwen4-35b-a3b-abliterated", "object": "model"}]}

    @up.post("/v1/chat/completions")
    async def chat(request: Request):
        received_auth.append(request.headers.get("authorization", ""))
        body = await request.json()
        received_bodies.append(body)
        if body.get("stream"):
            async def _gen():
                yield b'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n'
                await asyncio.sleep(0.03)
                yield b'data: {"choices":[{"delta":{"content":"world"}}],"usage":{"prompt_tokens":12,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":9}},"timings":{"cache_n":9,"prompt_n":3,"predicted_n":5,"predicted_per_second":84.2,"prompt_per_second":310.0}}\n\n'
                yield b"data: [DONE]\n\n"

            return StreamingResponse(_gen(), media_type="text/event-stream")
        return JSONResponse(
            {
                "id": "chatcmpl-1",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 10}},
                "timings": {"cache_n": 10, "prompt_n": 10, "predicted_n": 10, "predicted_per_second": 60.0},
            }
        )

    config = uvicorn.Config(up, host="127.0.0.1", port=0, log_level="error")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    sock = server.servers[0].sockets[0]
    port = sock.getsockname()[1]
    up.state.received_bodies = received_bodies
    yield f"http://127.0.0.1:{port}", received_auth
    server.should_exit = True
    await task


async def _login(client: httpx.AsyncClient, password: str) -> str:
    res = await client.post("/api/auth/login", json={"password": password})
    assert res.status_code == 200
    return res.json()["csrf_token"]


@pytest.mark.asyncio
async def test_security_asgi_revocation_xff_and_audit(tmp_path: Path, mock_upstream):
    upstream_url, _ = mock_upstream
    runner = FakeColabRunner(upstream_url)
    app = create_app(
        data_dir=tmp_path,
        runner=runner,
        enable_watchdog=False,
        allow_local_upstream=True,
    )

    async with app.router.lifespan_context(app):
        initial_pw = (tmp_path / "admin_initial_password.txt").read_text(encoding="utf-8").strip()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Security headers + unauthenticated access blocked
            root_res = await client.get("/")
            assert root_res.status_code == 200
            assert root_res.headers["x-frame-options"] == "DENY"
            assert root_res.headers["x-content-type-options"] == "nosniff"
            assert "script-src 'self'" in root_res.headers["content-security-policy"]

            unauth = await client.get("/api/status")
            assert unauth.status_code == 401
            assert unauth.headers["cache-control"] == "no-store"

            # 2. Streaming chunked body size cap via pure ASGI middleware (no Content-Length)
            async def _huge_stream():
                yield b"x" * (70 * 1024)

            oversize = await client.post("/api/auth/login", content=_huge_stream())
            assert oversize.status_code == 413

            # 3. Login + Logout revokes session server-side immediately
            csrf = await _login(client, initial_pw)
            old_cookie = client.cookies.get("qwen4_admin_session")
            await client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf})
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
                cookies={"qwen4_admin_session": old_cookie},
            ) as revoked_client:
                assert (await revoked_client.get("/api/status")).status_code == 401

            # 4. Re-login, enable trust_proxy_headers, test rightmost non-trusted XFF parsing
            csrf = await _login(client, initial_pw)
            await client.post(
                "/api/config",
                headers={"X-CSRF-Token": csrf},
                json={"trust_proxy_headers": True},
            )
            # Spoofed left-hand IP 1.1.1.1 should NOT bypass ban on real peer 198.51.100.7
            await client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf})
            for spoof in ("1.1.1.1", "2.2.2.2", "3.3.3.3", "4.4.4.4", "5.5.5.5"):
                await client.post(
                    "/api/auth/login",
                    headers={"X-Forwarded-For": f"{spoof}, 198.51.100.7, 172.17.0.2"},
                    json={"password": "wrong-password"},
                )
            banned = await client.post(
                "/api/auth/login",
                headers={"X-Forwarded-For": "9.9.9.9, 198.51.100.7"},
                json={"password": "wrong-password"},
            )
            assert banned.status_code == 429

            # 5. Weak password rejected, strong password succeeds & revokes old sessions
            csrf = await _login(client, initial_pw)
            weak = await client.post(
                "/api/auth/change-password",
                headers={"X-CSRF-Token": csrf},
                json={"current_password": initial_pw, "new_password": "onlyletterslong"},
            )
            assert weak.status_code == 400

            ch_res = await client.post(
                "/api/auth/change-password",
                headers={"X-CSRF-Token": csrf},
                json={"current_password": initial_pw, "new_password": "StrongPass2026!"},
            )
            assert ch_res.status_code == 200
            csrf = ch_res.json()["csrf_token"]

            # 6. Operation audit logs recorded login, failed logins, config update, password change
            op_res = await client.get("/api/audit/operations?limit=50")
            assert op_res.status_code == 200
            actions = [item["action"] for item in op_res.json()["items"]]
            assert "auth.login_ok" in actions
            assert "auth.login_failed" in actions
            assert "auth.password_changed" in actions


@pytest.mark.asyncio
async def test_gpu_fallback_telemetry_sessions_and_access_audit(tmp_path: Path, mock_upstream):
    upstream_url, received_auth = mock_upstream
    # Simulate G4 out of capacity -> should automatically fall back to H100 in fallback_chain
    runner = FakeColabRunner(upstream_url, fail_new_gpus={"G4"})
    app = create_app(
        data_dir=tmp_path,
        runner=runner,
        watchdog_interval=0.05,
        metrics_poll_interval=0.05,
        enable_watchdog=True,
        allow_local_upstream=True,
    )

    async with app.router.lifespan_context(app):
        initial_pw = (tmp_path / "admin_initial_password.txt").read_text(encoding="utf-8").strip()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            csrf = await _login(client, initial_pw)

            await client.post(
                "/api/config",
                headers={"X-CSRF-Token": csrf},
                json={"idle_timeout_minutes": 1, "enable_gpu_fallback": True},
            )

            # Start runtime (G4 fails -> automatically falls back to H100)
            start_res = await client.post("/api/start", headers={"X-CSRF-Token": csrf})
            assert start_res.status_code == 200

            manager = app.state.manager
            for _ in range(50):
                if manager.state == RuntimeState.RUNNING:
                    break
                await asyncio.sleep(0.05)
            assert manager.state == RuntimeState.RUNNING
            assert manager.active_gpu_type == "H100"

            # Verify G4 failed without --high-mem and fallback to H100 also omitted --high-mem
            new_calls = [c for c in runner.calls if "new" in c]
            assert any("G4" in c and "--high-mem" not in c for c in new_calls)
            assert any("H100" in c and "--high-mem" not in c for c in new_calls)

            # Verify public fallback chain includes A100_40G & L4 even without HF_TOKEN
            cands, skipped = manager._build_deploy_candidates(app.state.store.config)
            assert [c.gpu_type for c in cands] == ["G4", "H100", "A100_80G", "A100_40G", "L4"]
            assert skipped == []

            # Verify status includes live telemetry & sessions
            st = (await client.get("/api/status?refresh_auth=true")).json()
            assert st["live_metrics"]["cpu_pct"] == 24.5
            assert st["live_metrics"]["gpu_util_pct"] == 68.0
            assert len(st["colab_sessions"]) == 1
            assert st["colab_sessions"][0]["hardware"] == "H100"

            # Changing colab_session_name while RUNNING should NOT break stop() of original session
            await client.post(
                "/api/config",
                headers={"X-CSRF-Token": csrf},
                json={"colab_session_name": "renamed-later"},
            )

            # Make streaming API call and verify access audit log captures metadata & tokens (no message body)
            gateway_key = (await client.post("/api/reveal-key", headers={"X-CSRF-Token": csrf})).json()["api_key"]
            stream_res = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {gateway_key}"},
                json={"model": "qwen4-35b-a3b-abliterated", "stream": True, "messages": [{"role": "user", "content": "secret prompt"}]},
            )
            assert stream_res.status_code == 200
            assert received_auth[-1].startswith("Bearer sk-up-")

            access_items = (await client.get("/api/audit/access?limit=10")).json()["items"]
            assert len(access_items) >= 1
            latest = access_items[0]
            assert latest["path"] == "/v1/chat/completions"
            assert latest["stream"] is True
            assert latest["status_code"] == 200
            assert latest["prompt_tokens"] == 12
            assert latest["completion_tokens"] == 5
            assert latest["cached_tokens"] == 9
            assert latest["cache_hit_rate"] == 75.0
            assert latest["output_tps"] == 84.2
            assert "secret prompt" not in json.dumps(latest)

            # Verify non-stream access & summary aggregation in /api/status
            non_stream_res = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {gateway_key}"},
                json={"model": "qwen4-35b-a3b-abliterated", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert non_stream_res.status_code == 200
            st_after = (await client.get("/api/status")).json()
            summary = st_after["access_summary"]
            assert summary["latest_output_tps"] == 60.0
            assert summary["avg_output_tps"] == 72.1
            assert summary["total_cached_tokens"] == 19
            assert summary["overall_cache_hit_rate"] == 59.4

            # Watchdog triggers idle_timeout and stops ORIGINAL session `qwen4-vibe`
            manager.last_activity_at = time.time() - 65
            for _ in range(30):
                if manager.state == RuntimeState.STOPPED:
                    break
                await asyncio.sleep(0.05)
            assert manager.state == RuntimeState.STOPPED
            stop_calls = [c for c in runner.calls if "stop" in c]
            assert any("qwen4-vibe" in c for c in stop_calls)

            # Fallback audit event recorded
            op_actions = [i["action"] for i in (await client.get("/api/audit/operations?limit=20")).json()["items"]]
            assert "runtime.fallback" in op_actions


@pytest.mark.asyncio
async def test_subprocess_runner_kills_child_on_cancel(tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    fake_cli = tmp_path / "fake_colab.py"
    fake_cli.write_text(
        f"#!{sys.executable}\n"
        "import os, time\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "print('started', flush=True)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    os.chmod(fake_cli, 0o755)

    class _LocalRunner(SubprocessColabRunner):
        def find_binary(self) -> str | None:
            return str(fake_cli)

    runner = _LocalRunner()
    started_event = asyncio.Event()

    def _on_line(line: str) -> None:
        if line == "started":
            started_event.set()

    task = asyncio.create_task(runner.run_command(["new"], timeout=30.0, on_line=_on_line))
    await asyncio.wait_for(started_event.wait(), timeout=5.0)
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    for _ in range(20):
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.05)
    else:
        pytest.fail(f"Child process {child_pid} still alive after cancellation")


@pytest.mark.asyncio
async def test_multi_round_retry_session_adoption_and_tunnel_heal(tmp_path: Path, mock_upstream) -> None:
    upstream_url, _ = mock_upstream
    # Simulate round 1 failing all GPUs with 503, then round 2 succeeding on G4
    healed_url = f"{upstream_url}/"
    runner = FakeColabRunner(upstream_url, fail_new_gpus={"G4", "H100", "A100", "L4"}, healed_url=healed_url)
    app = create_app(
        data_dir=tmp_path,
        runner=runner,
        watchdog_interval=0.05,
        health_check_interval=0.05,
        metrics_poll_interval=0.05,
        enable_watchdog=False,
        allow_local_upstream=True,
    )

    async with app.router.lifespan_context(app):
        initial_pw = (tmp_path / "admin_initial_password.txt").read_text(encoding="utf-8").strip()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            csrf = await _login(client, initial_pw)

            # Update proxy (masked on read), multi-round retry, and disable auto-adopt during retry test
            cfg_res = await client.post(
                "/api/config",
                headers={"X-CSRF-Token": csrf},
                json={
                    "max_allocation_rounds": 3,
                    "retry_round_interval_seconds": 2,
                    "adopt_existing_gpu_session": False,
                    "colab_proxy": "http://user:secretpass@127.0.0.1:7890",
                    "fallback_chain": [
                        {"gpu_type": "L4", "engine": "llama_cpp_gguf", "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF"}
                    ],
                },
            )
            assert cfg_res.status_code == 200
            pub_cfg = cfg_res.json()["config"]
            assert pub_cfg["colab_proxy"] == "http://user:***@127.0.0.1:7890"
            assert pub_cfg["colab_proxy_configured"] is True

            # Start runtime -> round 1 fails, clear fail_new_gpus right after round 1 fails
            await client.post("/api/start", headers={"X-CSRF-Token": csrf})
            manager = app.state.manager
            for _ in range(40):
                if "排队等待" in manager.stage:
                    runner.fail_new_gpus.clear()
                    break
                await asyncio.sleep(0.05)

            for _ in range(80):
                if manager.state == RuntimeState.RUNNING:
                    break
                await asyncio.sleep(0.05)
            assert manager.state == RuntimeState.RUNNING
            assert runner.proxy == "http://user:secretpass@127.0.0.1:7890"

            # Tunnel auto-heal: break upstream_url and trigger 3 health failures -> should heal without stopping VM
            manager.upstream_url = "http://127.0.0.1:1"
            manager._last_health_check_at = 0.0
            for _ in range(3):
                manager._last_health_check_at = 0.0
                await manager.evaluate_watchdog_once()
            assert manager.state == RuntimeState.RUNNING
            assert manager.upstream_url == upstream_url
            op_actions = [i["action"] for i in (await client.get("/api/audit/operations?limit=20")).json()["items"]]
            assert "runtime.tunnel_healed" in op_actions

            # Stop runtime, simulate Web UI GPU session, and test one-click session adoption
            await client.post("/api/stop", headers={"X-CSRF-Token": csrf})
            assert manager.state == RuntimeState.STOPPED

            calls_before = len([c for c in runner.calls if "new" in c])
            runner.active_sessions = [{"name": "?", "endpoint": "m-gpu-web-1", "gpu": "L4"}]
            adopt_res = await client.post(
                "/api/sessions/adopt",
                headers={"X-CSRF-Token": csrf},
                json={"endpoint": "m-gpu-web-1"},
            )
            assert adopt_res.status_code == 200
            for _ in range(50):
                if manager.state == RuntimeState.RUNNING:
                    break
                await asyncio.sleep(0.05)
            assert manager.state == RuntimeState.RUNNING
            assert manager.active_gpu_type == "L4"
            assert manager.active_engine == "llama_cpp_gguf"
            assert ("m-gpu-web-1", "qwen4-vibe") in runner.bind_calls
            # Should NOT allocate a new VM via `colab new`
            assert len([c for c in runner.calls if "new" in c]) == calls_before


def test_bootstrap_script_optimizations_and_high_context_defaults() -> None:
    from app.config import GPU_OPTIMAL_PROFILES
    from app.remote_bootstrap import render_bootstrap_script

    gguf_script = render_bootstrap_script(
        "llama_cpp_gguf",
        {
            "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
            "model_file": "Qwen4-35B-A3B-abliterated-IQ4_NL.gguf",
            "upstream_api_key": "sk-up-test",
            "hf_token": "",
        },
    )
    assert "HF_XET_HIGH_PERFORMANCE" in gguf_script
    assert "HF_HUB_DISABLE_IMPLICIT_TOKEN" in gguf_script
    assert "ubuntu-cuda" in gguf_script
    assert "-DCMAKE_CUDA_ARCHITECTURES=native" in gguf_script
    assert "--kv-unified" in gguf_script
    assert "--cache-ram" in gguf_script
    assert "--slot-prompt-similarity" in gguf_script
    assert "--cache-reuse" in gguf_script
    assert "draft-mtp" in gguf_script
    assert "LLAMA_BIN.exists()" in gguf_script
    assert "HF_HUB_ENABLE_HF_TRANSFER" not in gguf_script
    assert "-DGGML_CUDA_FA_ALL_QUANTS=ON" not in gguf_script

    vllm_script = render_bootstrap_script(
        "vllm_fp8",
        {
            "hf_repo": "slugger2333/Qwen4-35B-A3B-FP8-Abliterated",
            "upstream_api_key": "sk-up-test",
            "hf_token": "",
        },
    )
    assert "HF_XET_HIGH_PERFORMANCE" in vllm_script
    assert "HF_HUB_DISABLE_IMPLICIT_TOKEN" in vllm_script
    assert "--enable-prefix-caching" in vllm_script
    assert "--mamba-cache-mode" in vllm_script
    assert "--enable-mamba-shared-prefix-checkpoint" in vllm_script
    assert "--prefix-match-unit" in vllm_script
    assert "indexer_kv_dtype" in vllm_script

    assert GPU_OPTIMAL_PROFILES["G4"]["vllm_fp8"]["context_size"] == 524288
    assert GPU_OPTIMAL_PROFILES["G4"]["vllm_fp8"]["max_num_seqs"] == 4
    assert GPU_OPTIMAL_PROFILES["H100"]["vllm_fp8"]["context_size"] == 524288
    assert GPU_OPTIMAL_PROFILES["H100"]["vllm_fp8"]["max_num_seqs"] == 8
    assert GPU_OPTIMAL_PROFILES["A100_80G"]["vllm_fp8"]["context_size"] == 262144
    assert GPU_OPTIMAL_PROFILES["A100_80G"]["vllm_fp8"]["max_num_seqs"] == 4
    assert GPU_OPTIMAL_PROFILES["A100_40G"]["llama_cpp_gguf"]["context_size"] == 262144
    assert GPU_OPTIMAL_PROFILES["A100_40G"]["llama_cpp_gguf"]["parallel_slots"] == 2
    assert GPU_OPTIMAL_PROFILES["L4"]["llama_cpp_gguf"]["context_size"] == 131072
    assert GPU_OPTIMAL_PROFILES["L4"]["llama_cpp_gguf"]["parallel_slots"] == 2
    assert GPU_OPTIMAL_PROFILES["L4"]["llama_cpp_gguf"]["enable_mtp"] is True
    assert GPU_OPTIMAL_PROFILES["T4"]["llama_cpp_gguf"]["context_size"] == 32768
    assert GPU_OPTIMAL_PROFILES["T4"]["llama_cpp_gguf"]["parallel_slots"] == 2


@pytest.mark.asyncio
async def test_v1_models_offline_online_and_in_place_redeploy(tmp_path: Path, mock_upstream) -> None:
    upstream_url, _ = mock_upstream
    runner = FakeColabRunner(upstream_url)
    app = create_app(
        data_dir=tmp_path,
        runner=runner,
        watchdog_interval=0.05,
        metrics_poll_interval=0.05,
        enable_watchdog=False,
        allow_local_upstream=True,
    )

    async with app.router.lifespan_context(app):
        initial_pw = (tmp_path / "admin_initial_password.txt").read_text(encoding="utf-8").strip()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            csrf = await _login(client, initial_pw)
            gateway_key = (await client.post("/api/reveal-key", headers={"X-CSRF-Token": csrf})).json()["api_key"]

            # Offline `/v1/models` returns 200 OK without starting VM or returning 503
            m_res = await client.get("/v1/models", headers={"Authorization": f"Bearer {gateway_key}"})
            assert m_res.status_code == 200
            ids = [m["id"] for m in m_res.json()["data"]]
            assert "qwen4-35b-a3b-abliterated" in ids

            single_res = await client.get(
                "/v1/models/qwen4-35b-a3b-abliterated",
                headers={"Authorization": f"Bearer {gateway_key}"},
            )
            assert single_res.status_code == 200
            assert single_res.json()["runtime_state"] == "STOPPED"

            miss_res = await client.get(
                "/v1/models/non-existent-model",
                headers={"Authorization": f"Bearer {gateway_key}"},
            )
            assert miss_res.status_code == 404

            # Start runtime then trigger in-place redeploy without `new` or `stop`
            await client.post("/api/start", headers={"X-CSRF-Token": csrf})
            manager = app.state.manager
            for _ in range(50):
                if manager.state == RuntimeState.RUNNING:
                    break
                await asyncio.sleep(0.05)
            assert manager.state == RuntimeState.RUNNING

            new_count = len([c for c in runner.calls if "new" in c])
            stop_count = len([c for c in runner.calls if "stop" in c])
            redep_res = await client.post("/api/redeploy", headers={"X-CSRF-Token": csrf})
            assert redep_res.status_code == 200
            await asyncio.sleep(0.2)
            for _ in range(50):
                if manager.state == RuntimeState.RUNNING:
                    break
                await asyncio.sleep(0.05)
            assert manager.state == RuntimeState.RUNNING
            assert len([c for c in runner.calls if "new" in c]) == new_count
            assert len([c for c in runner.calls if "stop" in c]) == stop_count

            # Hot-toggle idle auto-stop off -> preserved timeout, stays RUNNING even if idle > threshold
            await client.post("/api/config", headers={"X-CSRF-Token": csrf}, json={"idle_timeout_minutes": 1})
            off_res = await client.post("/api/idle-auto-stop", headers={"X-CSRF-Token": csrf}, json={"enabled": False})
            assert off_res.status_code == 200
            assert off_res.json()["idle_auto_stop_enabled"] is False
            assert off_res.json()["idle_timeout_minutes"] == 1
            manager.last_activity_at = time.time() - 120
            await manager.evaluate_watchdog_once()
            assert manager.state == RuntimeState.RUNNING

            # Hot-toggle back on -> refreshes activity timestamp so it doesn't immediately stop
            on_res = await client.post("/api/idle-auto-stop", headers={"X-CSRF-Token": csrf}, json={"enabled": True})
            assert on_res.status_code == 200
            assert on_res.json()["idle_auto_stop_enabled"] is True
            await manager.evaluate_watchdog_once()
            assert manager.state == RuntimeState.RUNNING

            # Now simulate idle beyond threshold -> stops normally
            manager.last_activity_at = time.time() - 65
            await manager.evaluate_watchdog_once()
            assert manager.state == RuntimeState.STOPPED


@pytest.mark.asyncio
async def test_advanced_features_rewrite_keys_benchmark_kv_metrics_and_webhook(tmp_path: Path, mock_upstream) -> None:
    from app.notifier import build_webhook_payload, mask_webhook_url, validate_webhook_url

    # 1. Webhook SSRF validation, masking & payload formatting
    for bad in ("http://open.feishu.cn/hook", "https://127.0.0.1/hook", "https://192.168.1.10/h", "https://localhost/h"):
        with pytest.raises(ValueError):
            validate_webhook_url(bad)
    feishu_url = "https://open.feishu.cn/open-apis/bot/v2/hook/secret1234"
    assert validate_webhook_url(feishu_url) == feishu_url
    assert mask_webhook_url(feishu_url) == "https://open.feishu.cn/...1234"
    u_f, p_f = build_webhook_payload(feishu_url, "test", "hello")
    assert p_f["msg_type"] == "text"
    u_tg, p_tg = build_webhook_payload("https://api.telegram.org/bot123:abc/sendMessage?chat_id=-10099", "test", "hi")
    assert "?" not in u_tg and p_tg["chat_id"] == "-10099"
    _, p_custom = build_webhook_payload("https://push.example.com/api/push/tok123", "test", "hello", title="T")
    assert p_custom["content"] == "hello"
    assert p_custom["text"] == "hello"

    # Strict custom push endpoint rejecting extra keys on 1st attempt should succeed via {"content": ...} fallback
    from app.notifier import WebhookNotifier

    seen_payloads: list[dict] = []

    def _mock_push_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if set(body.keys()) != {"content"}:
            return httpx.Response(400, json={"error": "only content allowed"})
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_push_handler)) as mock_push_cli:
        notifier = WebhookNotifier(client=mock_push_cli)
        ok_push, msg_push = await notifier.send("https://push.example.com/api/push/tok123", "webhook.test", "测试", "详情")
        assert ok_push is True
        assert "200" in msg_push
        assert len(seen_payloads) == 2
        assert seen_payloads[1] == {"content": "[Colab 控制台] 测试\n详情"}

    upstream_url, _ = mock_upstream
    runner = FakeColabRunner(upstream_url)
    app = create_app(
        data_dir=tmp_path,
        runner=runner,
        watchdog_interval=0.05,
        metrics_poll_interval=0.05,
        enable_watchdog=False,
        allow_local_upstream=True,
    )

    async with app.router.lifespan_context(app):
        initial_pw = (tmp_path / "admin_initial_password.txt").read_text(encoding="utf-8").strip()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            csrf = await _login(client, initial_pw)

            # Reject SSRF webhook via /api/config
            bad_wh = await client.post(
                "/api/config",
                headers={"X-CSRF-Token": csrf},
                json={"webhook_url": "https://10.0.0.5/hook"},
            )
            assert bad_wh.status_code == 422

            # Save valid webhook -> masked on read
            good_wh = await client.post(
                "/api/config",
                headers={"X-CSRF-Token": csrf},
                json={"webhook_url": feishu_url, "rewrite_model_alias": True, "auto_inject_stream_usage": True},
            )
            assert good_wh.status_code == 200
            assert good_wh.json()["config"]["webhook_url"] == "https://open.feishu.cn/...1234"

            # Start runtime
            await client.post("/api/start", headers={"X-CSRF-Token": csrf})
            manager = app.state.manager
            for _ in range(50):
                if manager.state == RuntimeState.RUNNING:
                    break
                await asyncio.sleep(0.05)
            assert manager.state == RuntimeState.RUNNING
            assert manager.live_metrics["kv_cache_pct"] == 31.4
            assert manager.live_metrics["requests_running"] == 1

            # Create sub-key, call with arbitrary model + stream without stream_options -> rewritten & injected
            sk_res = await client.post(
                "/api/keys",
                headers={"X-CSRF-Token": csrf},
                json={"name": "CursorIDE"},
            )
            assert sk_res.status_code == 200
            sub_id = sk_res.json()["entry"]["id"]
            sub_key = sk_res.json()["api_key"]

            chat_res = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {sub_key}"},
                json={"model": "gpt-4o", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert chat_res.status_code == 200

            access_latest = (await client.get("/api/audit/access?limit=5")).json()["items"][0]
            assert access_latest["key_name"] == "CursorIDE"
            assert access_latest["model"] == "gpt-4o"

            # Verify upstream actually received rewritten model & injected stream_options by inspecting mock_upstream? No, test via benchmark + non-reused key checks:
            # Toggle sub-key off -> 401
            tog_res = await client.post(
                f"/api/keys/{sub_id}/toggle",
                headers={"X-CSRF-Token": csrf},
                json={"enabled": False},
            )
            assert tog_res.status_code == 200
            denied = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {sub_key}"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert denied.status_code == 401

            # Delete sub-key
            del_res = await client.delete(f"/api/keys/{sub_id}", headers={"X-CSRF-Token": csrf})
            assert del_res.status_code == 200

            # Run quick benchmark
            bm_res = await client.post("/api/benchmark", headers={"X-CSRF-Token": csrf})
            assert bm_res.status_code == 200
            bm = bm_res.json()
            assert bm["ok"] is True
            assert bm["output_tps"] == 84.2
            assert bm["cache_hit_rate"] == 75.0


@pytest.mark.asyncio
async def test_vision_drive_cache_fixed_tunnel_budget_guard_subkey_quotas_and_backup(
    tmp_path: Path, mock_upstream
) -> None:
    from app.audit import redact_secrets
    from app.remote_bootstrap import render_bootstrap_script, render_tunnel_heal_script

    # 1. Secret redaction for Cloudflare tunnel token & JWT strings
    raw_log = "cloudflared tunnel run --token eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhIjoxfQ.sig TUNNEL_TOKEN=abc12345"
    redacted = redact_secrets(raw_log)
    assert "eyJhbGci" not in redacted
    assert "abc12345" not in redacted

    # 2. Remote bootstrap rendering: Vision --mmproj, Google Drive cache, Fixed Tunnel
    gguf_script = render_bootstrap_script(
        "llama_cpp_gguf",
        {
            "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
            "model_file": "Qwen4-35B-A3B-abliterated-IQ4_NL.gguf",
            "upstream_api_key": "sk-up-test",
            "hf_token": "",
            "enable_vision": True,
            "mmproj_file": "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf",
            "enable_drive_cache": True,
            "drive_cache_dir": "/content/drive/MyDrive/colab-llm-cache",
            "cf_tunnel_token": "eyJ_fake_token_val",
            "cf_tunnel_public_url": "https://llm-fixed.example.com",
        },
    )
    compile(gguf_script, "gguf_bootstrap", "exec")
    assert "--mmproj" in gguf_script
    assert "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf" in gguf_script
    assert "/content/drive/MyDrive/colab-llm-cache" in gguf_script
    assert "TUNNEL_TOKEN" in gguf_script
    assert "CF_TUNNEL_PUBLIC_URL" in gguf_script
    assert "Registered tunnel connection" in gguf_script

    vllm_script = render_bootstrap_script(
        "vllm_fp8",
        {
            "hf_repo": "slugger2333/Qwen4-35B-A3B-FP8-Abliterated",
            "upstream_api_key": "sk-up-test",
            "hf_token": "",
            "enable_drive_cache": True,
            "cf_tunnel_token": "eyJ_fake_token_val",
            "cf_tunnel_public_url": "https://llm-fixed.example.com",
        },
    )
    compile(vllm_script, "vllm_bootstrap", "exec")
    assert 'srv_env["HF_HOME"]' in vllm_script
    assert "Registered tunnel connection" in vllm_script

    heal_script = render_tunnel_heal_script(
        "sk-up-test",
        cf_tunnel_token="eyJ_fake_token_val",
        cf_tunnel_public_url="https://llm-fixed.example.com",
    )
    compile(heal_script, "heal_bootstrap", "exec")
    assert "QWEN4_HEALED_TUNNEL:" in heal_script

    # 3. Runtime lifecycle: Drive mount fallback, CU budget guard, max session hours, sub-key quotas & backup
    upstream_url, _ = mock_upstream
    runner = FakeColabRunner(upstream_url, healed_url="https://llm-fixed.example.com")
    runner.balance_cu = 50.0
    runner.drivemount_fail = True

    app = create_app(
        data_dir=tmp_path,
        runner=runner,
        watchdog_interval=0.05,
        metrics_poll_interval=0.05,
        enable_watchdog=False,
        allow_local_upstream=True,
    )

    async with app.router.lifespan_context(app):
        initial_pw = (tmp_path / "admin_initial_password.txt").read_text(encoding="utf-8").strip()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            csrf = await _login(client, initial_pw)
            manager = app.state.manager

            # Enable CU budget guard (min 100 CU), Drive cache & fixed CF tunnel
            cfg_res = await client.post(
                "/api/config",
                headers={"X-CSRF-Token": csrf},
                json={
                    "min_cu_balance": 100.0,
                    "max_session_hours": 1.0,
                    "enable_drive_cache": True,
                    "cf_tunnel_token": "eyJ_secret_cf_token_value",
                    "cf_tunnel_public_url": "https://llm-fixed.example.com",
                },
            )
            assert cfg_res.status_code == 200
            pub_cfg = cfg_res.json()["config"]
            assert pub_cfg["cf_tunnel_token"] == ""
            assert pub_cfg["cf_tunnel_token_configured"] is True
            assert pub_cfg["cf_tunnel_public_url"] == "https://llm-fixed.example.com"

            # Fixed tunnel domain should pass _validate_tunnel_url even without allow_local_upstream
            assert manager._validate_tunnel_url("https://llm-fixed.example.com/") == "https://llm-fixed.example.com"

            # Starting with balance 50 < min 100 must be blocked before `colab new`
            blocked_start = await client.post("/api/start", headers={"X-CSRF-Token": csrf})
            assert blocked_start.status_code == 400
            assert "最低余额护栏" in blocked_start.json()["message"]

            # Raise balance above guard and start -> drivemount failure must gracefully fall back without aborting
            runner.balance_cu = 200.0
            ok_start = await client.post("/api/start", headers={"X-CSRF-Token": csrf})
            assert ok_start.status_code == 200
            for _ in range(50):
                if manager.state == RuntimeState.RUNNING:
                    break
                await asyncio.sleep(0.05)
            assert manager.state == RuntimeState.RUNNING
            assert any("drivemount" in c for c in runner.calls)

            # Tunnel heal with fixed Cloudflare Tunnel URL
            manager.upstream_url = "http://127.0.0.1:1"
            for _ in range(3):
                manager._last_health_check_at = 0.0
                await manager.evaluate_watchdog_once()
            assert manager.upstream_url == "https://llm-fixed.example.com"

            # Sub-key with RPM=2 and Token Quota=30 (mock non-stream returns 20+10=30 tokens)
            sk_res = await client.post(
                "/api/keys",
                headers={"X-CSRF-Token": csrf},
                json={"name": "QuotaApp", "rpm_limit": 2, "token_quota": 30},
            )
            assert sk_res.status_code == 200
            sk_id = sk_res.json()["entry"]["id"]
            sk_secret = sk_res.json()["api_key"]

            # 1) GET /v1/models should NOT consume RPM quota
            for _ in range(3):
                m_res = await client.get("/v1/models", headers={"Authorization": f"Bearer {sk_secret}"})
                assert m_res.status_code == 200

            # Point manager upstream back to local mock_upstream for live inference calls
            manager.upstream_url = upstream_url

            # 2) First chat call -> succeeds (200) and bills 20+10=30 tokens (now hits quota=30)
            c1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {sk_secret}"},
                json={"model": "qwen4-35b-a3b-abliterated", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert c1.status_code == 200

            # 3) Second chat call -> blocked with 429 insufficient_quota
            c2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {sk_secret}"},
                json={"model": "qwen4-35b-a3b-abliterated", "stream": False, "messages": [{"role": "user", "content": "hi2"}]},
            )
            assert c2.status_code == 429
            assert c2.json()["error"]["code"] == "insufficient_quota"

            # 4) Raise token quota & keep rpm_limit=2 -> remaining RPM slot allows 1 call, 3rd call hits RPM 429
            upd_res = await client.patch(
                f"/api/keys/{sk_id}",
                headers={"X-CSRF-Token": csrf},
                json={"token_quota": 1000, "rpm_limit": 2},
            )
            assert upd_res.status_code == 200
            assert upd_res.json()["entry"]["total_tokens"] == 30

            c3 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {sk_secret}"},
                json={"model": "qwen4-35b-a3b-abliterated", "stream": False, "messages": [{"role": "user", "content": "hi3"}]},
            )
            assert c3.status_code == 200

            c4 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {sk_secret}"},
                json={"model": "qwen4-35b-a3b-abliterated", "stream": False, "messages": [{"role": "user", "content": "hi4"}]},
            )
            assert c4.status_code == 429
            assert c4.json()["error"]["type"] == "rate_limit_error"

            # 5) Reset usage clears token billing and RPM window
            rst_res = await client.post(f"/api/keys/{sk_id}/reset-usage", headers={"X-CSRF-Token": csrf})
            assert rst_res.status_code == 200
            assert rst_res.json()["entry"]["total_tokens"] == 0
            c5 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {sk_secret}"},
                json={"model": "qwen4-35b-a3b-abliterated", "stream": False, "messages": [{"role": "user", "content": "hi5"}]},
            )
            assert c5.status_code == 200

            # 6) Runtime CU balance drop below threshold -> watchdog stops with cu_budget_guard
            runner.balance_cu = 80.0
            manager._last_usage_poll_at = 0.0
            await manager.evaluate_watchdog_once()
            assert manager.state == RuntimeState.STOPPED
            assert app.state.store.stats.last_stop_reason == "cu_budget_guard"

            # 7) Max session hours guard
            runner.balance_cu = 200.0
            await client.post("/api/start", headers={"X-CSRF-Token": csrf})
            for _ in range(50):
                if manager.state == RuntimeState.RUNNING:
                    break
                await asyncio.sleep(0.05)
            assert manager.state == RuntimeState.RUNNING
            manager.started_at = time.time() - 3700.0
            await manager.evaluate_watchdog_once()
            assert manager.state == RuntimeState.STOPPED
            assert app.state.store.stats.last_stop_reason == "max_session_hours"

            # 8) Export/Import backup security checks (secrets NEVER exported or overwritten)
            exp_clean = (await client.get("/api/config/export")).json()
            assert "include_secrets" not in exp_clean
            for secret_key in (
                "admin_password_hash",
                "session_secret",
                "cf_tunnel_token",
                "gateway_api_key",
                "hf_token",
                "drive_rclone_token",
                "api_keys",
            ):
                assert secret_key not in exp_clean["config"]

            # Even if caller passes legacy ?include_secrets=true, secrets remain excluded
            exp_forced = (await client.get("/api/config/export?include_secrets=true")).json()
            for secret_key in ("admin_password_hash", "session_secret", "cf_tunnel_token", "gateway_api_key", "hf_token"):
                assert secret_key not in exp_forced["config"]

            # Reject SSRF fixed tunnel URL on import
            bad_imp = {
                "schema_version": 1,
                "config": {"cf_tunnel_public_url": "https://127.0.0.1/bad"},
            }
            bad_imp_res = await client.post(
                "/api/config/import",
                headers={"X-CSRF-Token": csrf},
                json={"backup": bad_imp},
            )
            assert bad_imp_res.status_code == 400

            # Valid import updates parameters while always preserving local secrets even if backup injects fake keys
            orig_gw = app.state.store.config.gateway_api_key
            good_imp = {
                "schema_version": 1,
                "config": {
                    "min_cu_balance": 150.0,
                    "max_session_hours": 6.0,
                    "cf_tunnel_token": "eyJ_hacked_token",
                    "gateway_api_key": "sk-hacked-gateway-key",
                },
            }
            good_imp_res = await client.post(
                "/api/config/import",
                headers={"X-CSRF-Token": csrf},
                json={"backup": good_imp},
            )
            assert good_imp_res.status_code == 200
            imp_cfg = good_imp_res.json()["config"]
            assert imp_cfg["min_cu_balance"] == 150.0
            assert imp_cfg["max_session_hours"] == 6.0
            assert imp_cfg["cf_tunnel_token_configured"] is True
            assert app.state.store.config.cf_tunnel_token == "eyJ_secret_cf_token_value"
            assert app.state.store.config.gateway_api_key == orig_gw


@pytest.mark.asyncio
async def test_stream_disconnect_cancel_vllm_kv_slot_cache_and_schedule(tmp_path: Path) -> None:
    import datetime
    from app.remote_bootstrap import build_llama_slot_filename, render_bootstrap_script, render_slot_save_script

    # 1. Verify vLLM UV_CACHE_DIR / VLLM_CACHE_ROOT & llama.cpp --slot-save-path / ?action=restore & save script
    vllm_script = render_bootstrap_script(
        "vllm_fp8",
        {
            "hf_repo": "slugger2333/Qwen4-35B-A3B-FP8-Abliterated",
            "upstream_api_key": "sk-up-test",
            "enable_drive_cache": True,
            "drive_cache_dir": "/content/drive/MyDrive/colab-llm-cache",
        },
    )
    compile(vllm_script, "vllm_cache_check", "exec")
    assert "UV_COMPILE_BYTECODE" in vllm_script
    assert "UV_CACHE_DIR" in vllm_script
    assert "VLLM_CACHE_ROOT" in vllm_script

    slot_fn = build_llama_slot_filename("Qwen4-35B-A3B-abliterated-IQ4_NL.gguf", 131072)
    gguf_script = render_bootstrap_script(
        "llama_cpp_gguf",
        {
            "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
            "model_file": "Qwen4-35B-A3B-abliterated-IQ4_NL.gguf",
            "upstream_api_key": "sk-up-test",
            "enable_kv_slot_persistence": True,
            "slot_filename": slot_fn,
        },
    )
    compile(gguf_script, "gguf_slot_check", "exec")
    assert "--slot-save-path" in gguf_script
    assert "?action=restore" in gguf_script

    save_script = render_slot_save_script("sk-up-test", slot_fn)
    compile(save_script, "slot_save_check", "exec")
    assert "?action=save" in save_script
    assert "QWEN4_SLOT_SAVED:" in save_script

    # 2. Real Uvicorn mock upstream + real Uvicorn proxy server to verify client disconnect aborts Prefill & SSE
    prefill_aborted = asyncio.Event()
    stream_aborted = asyncio.Event()
    slow_up = FastAPI()

    @slow_up.get("/health")
    async def slow_health():
        return {"status": "ok"}

    @slow_up.post("/v1/chat/completions")
    async def slow_chat(request: Request):
        body = await request.json()
        mode = body.get("mode", "stream_hang")
        if mode == "prefill_hang":
            for _ in range(100):
                if await request.is_disconnected():
                    prefill_aborted.set()
                    return JSONResponse({"aborted": True})
                await asyncio.sleep(0.05)
            return JSONResponse({"choices": [{"message": {"role": "assistant", "content": "done"}}]})

        async def _sse():
            try:
                yield b'data: {"choices":[{"delta":{"content":"first "}}]}\n\n'
                for _ in range(100):
                    if await request.is_disconnected():
                        stream_aborted.set()
                        break
                    await asyncio.sleep(0.05)
            except (asyncio.CancelledError, GeneratorExit):
                stream_aborted.set()
                raise

        return StreamingResponse(_sse(), media_type="text/event-stream")

    up_server = uvicorn.Server(uvicorn.Config(slow_up, host="127.0.0.1", port=0, log_level="error"))
    up_task = asyncio.create_task(up_server.serve())
    while not up_server.started:
        await asyncio.sleep(0.02)
    up_port = up_server.servers[0].sockets[0].getsockname()[1]
    upstream_url = f"http://127.0.0.1:{up_port}"

    runner = FakeColabRunner(upstream_url)
    app = create_app(
        data_dir=tmp_path,
        runner=runner,
        watchdog_interval=60.0,
        metrics_poll_interval=60.0,
        enable_watchdog=False,
        allow_local_upstream=True,
    )
    proxy_server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    proxy_task = asyncio.create_task(proxy_server.serve())
    while not proxy_server.started:
        await asyncio.sleep(0.02)
    proxy_port = proxy_server.servers[0].sockets[0].getsockname()[1]
    proxy_base = f"http://127.0.0.1:{proxy_port}"

    try:
        initial_pw = (tmp_path / "admin_initial_password.txt").read_text(encoding="utf-8").strip()
        async with httpx.AsyncClient(base_url=proxy_base, timeout=10.0) as client:
            csrf = await _login(client, initial_pw)
            gateway_key = (await client.post("/api/reveal-key", headers={"X-CSRF-Token": csrf})).json()["api_key"]

            # Switch to llama_cpp_gguf with KV slot persistence enabled
            await client.post(
                "/api/config",
                headers={"X-CSRF-Token": csrf},
                json={
                    "engine": "llama_cpp_gguf",
                    "gpu_type": "L4",
                    "enable_kv_slot_persistence": True,
                },
            )
            await client.post("/api/start", headers={"X-CSRF-Token": csrf})
            manager = app.state.manager
            for _ in range(50):
                if manager.state == RuntimeState.RUNNING:
                    break
                await asyncio.sleep(0.05)
            assert manager.state == RuntimeState.RUNNING

            # Scenario A: Client disconnects during slow Prefill before first byte
            with pytest.raises(httpx.ReadTimeout):
                async with httpx.AsyncClient(base_url=proxy_base, timeout=0.2) as short_client:
                    await short_client.post(
                        "/v1/chat/completions",
                        headers={"Authorization": f"Bearer {gateway_key}"},
                        json={"model": "qwen4-35b-a3b-abliterated", "mode": "prefill_hang", "messages": [{"role": "user", "content": "hi"}]},
                    )
            await asyncio.wait_for(prefill_aborted.wait(), timeout=2.5)
            assert manager.active_requests == 0

            # Scenario B: Client closes SSE stream right after receiving first token
            async with httpx.AsyncClient(base_url=proxy_base, timeout=5.0) as sse_client:
                async with sse_client.stream(
                    "POST",
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {gateway_key}"},
                    json={"model": "qwen4-35b-a3b-abliterated", "stream": True, "mode": "stream_hang", "messages": [{"role": "user", "content": "hi"}]},
                ) as s_resp:
                    assert s_resp.status_code == 200
                    async for line in s_resp.aiter_lines():
                        if line.startswith("data:"):
                            break
            await asyncio.wait_for(stream_aborted.wait(), timeout=2.5)
            for _ in range(20):
                if manager.active_requests == 0:
                    break
                await asyncio.sleep(0.05)
            assert manager.active_requests == 0

            access_items = (await client.get("/api/audit/access?limit=10")).json()["items"]
            assert sum(1 for item in access_items if item["status_code"] == 499) >= 2

            # 3. Stop GGUF runtime -> verifies slot save script runs BEFORE `colab stop`
            calls_before_stop = len(runner.calls)
            await client.post("/api/stop", headers={"X-CSRF-Token": csrf})
            assert manager.state == RuntimeState.STOPPED
            post_stop_calls = runner.calls[calls_before_stop:]
            exec_idx = next((i for i, c in enumerate(post_stop_calls) if "exec" in c), None)
            stop_idx = next((i for i, c in enumerate(post_stop_calls) if "stop" in c), None)
            assert exec_idx is not None and stop_idx is not None and exec_idx < stop_idx

            # 4. Schedule auto-warmup (weekdays only) and quiet-hours auto-stop
            sched_res = await client.post(
                "/api/config",
                headers={"X-CSRF-Token": csrf},
                json={
                    "schedule_enabled": True,
                    "schedule_start_time": "09:00",
                    "schedule_stop_time": "02:00",
                    "schedule_weekdays_only": True,
                    "idle_auto_stop_enabled": False,
                },
            )
            assert sched_res.status_code == 200

            sat_0900 = datetime.datetime(2026, 12, 5, 9, 0, 0).timestamp()  # Saturday
            mon_0900 = datetime.datetime(2026, 12, 7, 9, 0, 0).timestamp()  # Monday
            tue_0200 = datetime.datetime(2026, 12, 8, 2, 0, 0).timestamp()  # Tuesday 02:00

            await manager.evaluate_watchdog_once(now_override=sat_0900)
            assert manager.state == RuntimeState.STOPPED

            await manager.evaluate_watchdog_once(now_override=mon_0900)
            for _ in range(50):
                if manager.state == RuntimeState.RUNNING:
                    break
                await asyncio.sleep(0.05)
            assert manager.state == RuntimeState.RUNNING

            await manager.evaluate_watchdog_once(now_override=tue_0200)
            assert manager.state == RuntimeState.STOPPED
            assert app.state.store.stats.last_stop_reason == "scheduled_stop"
    finally:
        proxy_server.should_exit = True
        await proxy_task
        up_server.should_exit = True
        await up_task


@pytest.mark.asyncio
async def test_orphan_cleanup_web_url_two_tier_auto_heal_remote_logs_and_fastpath(
    tmp_path: Path, mock_upstream, monkeypatch
) -> None:
    import app.proxy as proxy_mod
    from app.proxy import _prepare_forward_body

    # 1. Verify large payload (>64KB) zero-re-serialization fastpath without calling json.loads
    big_b64 = "A" * 80000
    payload_no_stream = json.dumps(
        {
            "model": "qwen4-35b-a3b-abliterated",
            "stream": False,
            "messages": [{"role": "user", "content": f"contains \"model\": \"other\" and {big_b64}"}],
        }
    ).encode("utf-8")

    payload_stream = json.dumps(
        {
            "model": "qwen4-35b-a3b-abliterated",
            "stream": True,
            "messages": [{"role": "user", "content": big_b64}],
        }
    ).encode("utf-8")

    real_json_loads = proxy_mod.json.loads

    def _forbid_json_loads(*args, **kwargs):
        raise AssertionError("json.loads should NOT be called on matched large payloads")

    monkeypatch.setattr(proxy_mod.json, "loads", _forbid_json_loads)
    out1, m1, s1 = _prepare_forward_body(
        payload_no_stream,
        "/v1/chat/completions",
        "qwen4-35b-a3b-abliterated",
        rewrite_model=True,
        inject_stream_usage=True,
    )
    assert out1 is payload_no_stream
    assert m1 == "qwen4-35b-a3b-abliterated"
    assert s1 is False

    out2, m2, s2 = _prepare_forward_body(
        payload_stream,
        "/v1/chat/completions",
        "qwen4-35b-a3b-abliterated",
        rewrite_model=True,
        inject_stream_usage=True,
    )
    assert out2 is not payload_stream
    assert s2 is True
    assert m2 == "qwen4-35b-a3b-abliterated"
    parsed_out2 = real_json_loads(out2.decode("utf-8"))
    assert parsed_out2["stream_options"] == {"include_usage": True}
    assert parsed_out2["messages"][0]["content"] == big_b64
    monkeypatch.undo()

    # 2. Verify /health, non-blocking startup, stray session detection/stop-all, web_url, logs, throttled flush, and 2-tier self-heal
    upstream_url, _ = mock_upstream
    runner = FakeColabRunner(upstream_url)
    runner.active_sessions = [
        {"name": "?", "endpoint": "m-orphan-xyz", "gpu": "L4"},
        {"name": "manual-tab", "endpoint": "m-manual-1", "gpu": "T4"},
    ]
    app = create_app(
        data_dir=tmp_path,
        runner=runner,
        watchdog_interval=60.0,
        metrics_poll_interval=60.0,
        enable_watchdog=False,
        allow_local_upstream=True,
        background_startup_probe=True,
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # /health works immediately without auth
            h_res = await client.get("/health")
            assert h_res.status_code == 200
            assert h_res.json()["status"] == "ok"

            initial_pw = (tmp_path / "admin_initial_password.txt").read_text(encoding="utf-8").strip()
            csrf = await _login(client, initial_pw)
            manager = app.state.manager

            # Wait briefly for background startup probes to populate sessions
            for _ in range(30):
                if manager._sessions_cache["items"]:
                    break
                await asyncio.sleep(0.05)

            st = (await client.get("/api/status")).json()
            assert "未受控 Colab 实例" in st["stray_warning"]
            assert "#datalabBackendUrl=" in st["colab_sessions"][0]["web_url"]

            # One-click stop all clears even `name="?"` orphan sessions
            stop_all_res = await client.post("/api/sessions/stop-all", headers={"X-CSRF-Token": csrf})
            assert stop_all_res.status_code == 200
            assert stop_all_res.json()["stopped_count"] == 2
            assert runner.active_sessions == []

            # Auto-clean orphan sessions when STOPPED & stray session appears
            await client.post(
                "/api/config",
                headers={"X-CSRF-Token": csrf},
                json={"auto_clean_orphan_sessions": True, "auto_recover_on_preempt": True, "max_auto_recoveries": 2},
            )
            runner.active_sessions = [{"name": "?", "endpoint": "m-leak-99", "gpu": "G4"}]
            manager._last_idle_leak_check_at = 0.0
            await manager.evaluate_watchdog_once()
            assert runner.active_sessions == []

            # Start runtime & test throttled _save_runtime_state on touch_activity() vs forced flush on end_request()
            await client.post("/api/start", headers={"X-CSRF-Token": csrf})
            for _ in range(50):
                if manager.state == RuntimeState.RUNNING:
                    break
                await asyncio.sleep(0.05)
            assert manager.state == RuntimeState.RUNNING

            save_calls = 0
            orig_save = manager._save_runtime_state

            def _counted_save():
                nonlocal save_calls
                save_calls += 1
                orig_save()

            monkeypatch.setattr(manager, "_save_runtime_state", _counted_save)
            for _ in range(50):
                manager.touch_activity()
            assert save_calls == 0  # All skipped inside 15s throttle window after bootstrap flush

            manager.end_request()
            assert save_calls == 1  # end_request forces immediate persist
            monkeypatch.undo()

            # Fetch remote native engine logs & confirm secret redaction
            rlogs_res = await client.get("/api/remote-logs?lines=120")
            assert rlogs_res.status_code == 200
            assert rlogs_res.json()["ok"] is True
            assert "hf_secrettoken123456" not in rlogs_res.json()["content"]
            assert "hf_***REDACTED***" in rlogs_res.json()["content"]

            # Tier 1 self-heal: engine crashed inside live VM -> keeps GPU (no `colab stop`) & redeploys
            stop_cnt_before = len([c for c in runner.calls if "stop" in c])
            runner.heal_mode = "engine_dead"
            manager.upstream_url = "http://127.0.0.1:1"
            for _ in range(3):
                manager._last_health_check_at = 0.0
                await manager.evaluate_watchdog_once()

            for _ in range(50):
                if manager.state == RuntimeState.RUNNING and manager.upstream_url == upstream_url:
                    break
                await asyncio.sleep(0.05)
            assert manager.state == RuntimeState.RUNNING
            assert manager._engine_heal_count == 1
            assert len([c for c in runner.calls if "stop" in c]) == stop_cnt_before

            # Tier 2 self-heal: VM unreachable/preempted -> stops old & auto-recovers new VM
            new_cnt_before = len([c for c in runner.calls if "new" in c])
            runner.heal_mode = "vm_dead"
            manager.upstream_url = "http://127.0.0.1:1"
            for _ in range(3):
                manager._last_health_check_at = 0.0
                await manager.evaluate_watchdog_once()

            for _ in range(60):
                if manager.state == RuntimeState.RUNNING:
                    break
                await asyncio.sleep(0.05)
            assert manager.state == RuntimeState.RUNNING
            assert manager._auto_recovery_count == 1
            assert len([c for c in runner.calls if "new" in c]) > new_cnt_before


@pytest.mark.asyncio
async def test_colab_runner_zombie_crash_and_bootstrap_retry_and_a100_norm(
    tmp_path: Path, mock_upstream, monkeypatch
) -> None:
    from app.config import ConfigUpdate

    runner = SubprocessColabRunner()
    env = runner._build_env()
    assert env["REQUEST_TIMEOUT"] == "60"
    assert env["COLAB_CLI_REQUEST_TIMEOUT"] == "60"

    # Simulate colab CLI printing Connection was lost + hanging non-daemon background thread
    mock_bin = tmp_path / "mock_colab.sh"
    mock_bin.write_text(
        f"""#!{sys.executable}
import sys, threading, time
def _bg():
    time.sleep(60)
threading.Thread(target=_bg, daemon=False).start()
print("Traceback (most recent call last)", flush=True)
print("RuntimeError: Connection was lost.", flush=True)
sys.exit(1)
""",
        encoding="utf-8",
    )
    os.chmod(mock_bin, 0o755)
    monkeypatch.setattr(runner, "find_binary", lambda: str(mock_bin))

    t0 = time.monotonic()
    res = await runner.run_command(["exec", "-s", "qwen4-vibe"], timeout=30.0)
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0
    assert res.returncode != 0
    assert "Connection was lost" in res.stdout
    monkeypatch.undo()

    # Verify transient channel failure triggers in-place retry without stopping GPU,
    # A100_80G + vllm_fp8 normalizes to llama_cpp_gguf, and cf_tunnel_token strips install prefix.
    upstream_url, _ = mock_upstream
    fake = FakeColabRunner(upstream_url)
    orig_run = fake.run_command
    exec_attempts = 0

    async def _flaky_exec(args, *, timeout=30.0, on_line=None):
        nonlocal exec_attempts
        if "exec" in args:
            script_arg = args[args.index("-f") + 1] if "-f" in args else ""
            content = Path(script_arg).read_text(encoding="utf-8") if script_arg and Path(script_arg).exists() else ""
            if "QWEN4_METRICS_JSON" not in content and "QWEN4_REMOTE_LOGS_JSON" not in content and "QWEN4_HEALED_TUNNEL" not in content:
                exec_attempts += 1
                if exec_attempts == 1:
                    return CommandResult(1, "RuntimeError: Connection was lost.", "")
        return await orig_run(args, timeout=timeout, on_line=on_line)

    fake.run_command = _flaky_exec  # type: ignore[method-assign]
    app = create_app(
        data_dir=tmp_path / "app_data",
        runner=fake,
        enable_watchdog=False,
        allow_local_upstream=True,
    )

    async with app.router.lifespan_context(app):
        store = app.state.store
        manager = app.state.manager
        updated = store.update_config(
            ConfigUpdate(
                gpu_type="A100_80G",
                engine="vllm_fp8",
                enable_gpu_fallback=False,
                cf_tunnel_token="sudo cloudflared service install eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.mock",
            )
        )
        assert updated.cf_tunnel_token == "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.mock"
        cands, skipped = manager._build_deploy_candidates(updated)
        assert skipped == []
        assert len(cands) == 1
        assert cands[0].gpu_type == "A100_80G"
        assert cands[0].engine == "llama_cpp_gguf"
        assert cands[0].hf_repo == "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF"

        start_res = await manager.start_background(trigger_ip="test")
        assert start_res["accepted"] is True
        for _ in range(120):
            if manager.state == RuntimeState.RUNNING:
                break
            await asyncio.sleep(0.05)
        assert manager.state == RuntimeState.RUNNING
        assert exec_attempts == 2
        stop_calls = [c for c in fake.calls if "stop" in c]
        assert len(stop_calls) == 1  # Only initial cleanup before `colab new`, NOT stopped on transient exec retry
        assert len([c for c in fake.calls if "new" in c]) == 1

        # Verify startup probe / PROVISIONING state cannot be killed by orphan_guard race
        stop_cnt_before_guard = len([c for c in fake.calls if "stop" in c])
        manager.state = RuntimeState.STOPPED
        manager.startup_probe_in_progress = True
        manager._last_idle_leak_check_at = 0.0
        await manager.evaluate_watchdog_once()
        assert len([c for c in fake.calls if "stop" in c]) == stop_cnt_before_guard

        manager.startup_probe_in_progress = False
        manager.state = RuntimeState.PROVISIONING
        guard_res = await manager.stop_all_colab_sessions(trigger_ip="orphan_guard")
        assert guard_res["ok"] is False
        assert guard_res["stopped_count"] == 0
        assert len([c for c in fake.calls if "stop" in c]) == stop_cnt_before_guard

        # Verify recover_or_cleanup_on_startup never stops or deletes runtime_state.json when PROVISIONING
        manager.runtime_state_path.write_text(
            json.dumps({"state": "PROVISIONING", "active_session_name": "qwen4-vibe"}),
            encoding="utf-8",
        )
        await manager.recover_or_cleanup_on_startup()
        assert manager.runtime_state_path.exists()
        assert len([c for c in fake.calls if "stop" in c]) == stop_cnt_before_guard
        manager.runtime_state_path.unlink(missing_ok=True)
        manager.state = RuntimeState.STOPPED


@pytest.mark.asyncio
async def test_deploy_timeout_watchdog_and_passwordless_rclone_drive_cache(
    tmp_path: Path, mock_upstream
) -> None:
    from app.audit import redact_secrets
    from app.config import ConfigUpdate
    from app.remote_bootstrap import render_bootstrap_script, render_slot_save_script

    # 1. Secret redaction for Google OAuth / rclone tokens
    raw_log = 'token={"access_token":"ya29.secret_token_abcdef123456","refresh_token":"1//04_secret_refresh_token_xyz123"}'
    redacted = redact_secrets(raw_log)
    assert "ya29.secret_token" not in redacted
    assert "1//04_secret_refresh" not in redacted

    # 2. Passwordless rclone scripts compile cleanly for llama_cpp_gguf, vllm_fp8, and slot save
    rclone_json = json.dumps({"access_token": "ya29.mock", "refresh_token": "1//04_mock_refresh", "token_type": "Bearer"})
    for eng in ("llama_cpp_gguf", "vllm_fp8"):
        script = render_bootstrap_script(
            eng,
            {
                "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF" if eng == "llama_cpp_gguf" else "slugger2333/Qwen4-35B-A3B-FP8-Abliterated",
                "model_file": "Qwen4-35B-A3B-abliterated-IQ4_NL.gguf",
                "upstream_api_key": "sk-up-test",
                "enable_drive_cache": True,
                "drive_cache_dir": "/content/drive/MyDrive/colab-llm-cache",
                "drive_rclone_token": rclone_json,
            },
        )
        compile(script, f"rclone_{eng}", "exec")
        assert "RCLONE_CONFIG_GDRIVE_TOKEN" in script

    slot_script = render_slot_save_script(
        "sk-up-test",
        "slot0.bin",
        enable_drive_cache=True,
        drive_cache_dir="/content/drive/MyDrive/colab-llm-cache",
        drive_rclone_token=rclone_json,
    )
    compile(slot_script, "rclone_slot", "exec")
    assert "RCLONE_CONFIG_GDRIVE_TOKEN" in slot_script

    # 3. Runtime: rclone skips `colab drivemount`, and hung DEPLOYING is hard-aborted by watchdog
    upstream_url, _ = mock_upstream
    fake = FakeColabRunner(upstream_url)
    app = create_app(
        data_dir=tmp_path / "rclone_data",
        runner=fake,
        enable_watchdog=False,
        allow_local_upstream=True,
    )
    async with app.router.lifespan_context(app):
        store = app.state.store
        manager = app.state.manager
        updated = store.update_config(
            ConfigUpdate(
                deploy_timeout_minutes=5,
                enable_drive_cache=True,
                auto_clean_orphan_sessions=True,
                drive_rclone_token=f"Paste this:\n{rclone_json}\nEnd",
            )
        )
        assert updated.drive_rclone_token == json.dumps(json.loads(rclone_json), separators=(",", ":"))
        assert updated.to_public_dict()["drive_rclone_token"] == ""
        assert updated.to_public_dict()["drive_rclone_token_configured"] is True

        await manager.start_background(trigger_ip="test")
        for _ in range(50):
            if manager.state == RuntimeState.RUNNING:
                break
            await asyncio.sleep(0.05)
        assert manager.state == RuntimeState.RUNNING
        assert not any("drivemount" in c for c in fake.calls)

        # Simulate hung DEPLOYING task > deploy_timeout_minutes -> watchdog cancels task, sets ERROR, stops active VM
        await manager.stop(reason="test_reset")
        hung_evt = asyncio.Event()

        async def _hung_task():
            await hung_evt.wait()

        fake.active_sessions = [{"name": "qwen4-vibe", "endpoint": "m-hung-01", "gpu": "L4"}]
        manager.state = RuntimeState.DEPLOYING
        manager.stage = "installing"
        manager.active_session_name = "qwen4-vibe"
        manager.started_at = time.time() - 600.0
        manager._start_task = asyncio.create_task(_hung_task())

        await manager.evaluate_watchdog_once()
        assert manager.state == RuntimeState.ERROR
        assert "超过上限" in manager.last_error
        assert manager._start_task is None
        assert fake.active_sessions == []

        # ERROR state also triggers orphan_guard cleanup if a stray VM appears later
        fake.active_sessions = [{"name": "?", "endpoint": "m-stray-after-err", "gpu": "G4"}]
        manager._last_idle_leak_check_at = 0.0
        await manager.evaluate_watchdog_once()
        assert fake.active_sessions == []


@pytest.mark.asyncio
async def test_mtmd_vision_fit_headroom_and_newapi_chat_check_compat(tmp_path: Path, mock_upstream) -> None:
    import gzip
    from app.remote_bootstrap import render_bootstrap_script

    # 1. Verify llama_cpp_gguf bootstrap uses --fit + --fit-target headroom instead of conflicting base -ngl 99
    gguf_script = render_bootstrap_script(
        "llama_cpp_gguf",
        {
            "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
            "model_file": "Qwen4-35B-A3B-abliterated-IQ4_NL.gguf",
            "upstream_api_key": "sk-up-test",
            "enable_vision": True,
            "mmproj_file": "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf",
        },
    )
    compile(gguf_script, "gguf_fit_headroom", "exec")
    assert "--fit-target" in gguf_script
    assert "2560" in gguf_script
    assert "--image-min-tokens" in gguf_script
    assert "--mtmd-batch-max-tokens" in gguf_script
    assert "--no-mmproj-offload" in gguf_script
    assert "cudaMalloc failed" in gguf_script
    # Ensure base_cmd header does not hardcode "-ngl", "99" before checking --fit
    base_cmd_slice = gguf_script.split("base_cmd = [", 1)[1].split("]", 1)[0]
    assert '"-ngl"' not in base_cmd_slice

    # 2. Verify proxy strips Content-Encoding on decoded body, normalizes User-Agent, and populates content from reasoning_content
    upstream_url, _ = mock_upstream
    fake = FakeColabRunner(upstream_url)
    app = create_app(
        data_dir=tmp_path / "proxy_compat_data",
        runner=fake,
        enable_watchdog=False,
        allow_local_upstream=True,
    )

    captured_requests: list[tuple[dict[str, str], str]] = []
    mock_mode = {"kind": "gzip_reasoning"}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        raw_hdrs = [(k.decode("latin-1"), v.decode("latin-1")) for k, v in request.headers.raw]
        ua_keys = [k for k, _ in raw_hdrs if k.lower() == "user-agent"]
        assert len(ua_keys) == 1
        captured_requests.append((dict(request.headers), str(request.url)))

        if mock_mode["kind"] == "gzip_reasoning":
            body_obj = {
                "id": "chatcmpl-test-1",
                "object": "chat.completion",
                "model": "qwen4-35b-a3b-abliterated",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "The user said hi",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
            }
            gz = gzip.compress(json.dumps(body_obj).encode("utf-8"))
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json; charset=utf-8", "Content-Encoding": "gzip"},
                content=gz,
            )

        tool_obj = {
            "id": "chatcmpl-test-2",
            "object": "chat.completion",
            "model": "qwen4-35b-a3b-abliterated",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "plan tool",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "ping", "arguments": "{}"},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20},
        }
        return httpx.Response(200, json=tool_obj)

    async with app.router.lifespan_context(app):
        orig_client = app.state.proxy_client
        mock_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler))
        app.state.proxy_client = mock_client
        try:
            manager = app.state.manager
            manager.state = RuntimeState.RUNNING
            manager.stage = "running"
            manager.upstream_url = "https://mock-tunnel.example.com"
            manager.upstream_api_key = "sk-up-mock"
            api_key = app.state.store.config.gateway_api_key

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                r1 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "User-Agent": "Go-http-client/2.0"},
                    json={
                        "model": "qwen4-35b-a3b-abliterated",
                        "stream": False,
                        "max_tokens": 8,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                assert r1.status_code == 200
                assert "content-encoding" not in {k.lower() for k in r1.headers.keys()}
                data1 = r1.json()
                assert data1["choices"][0]["message"]["content"] == "The user said hi"
                assert data1["choices"][0]["message"]["reasoning_content"] == "The user said hi"

                up_hdrs = {k.lower(): v for k, v in captured_requests[-1][0].items()}
                assert up_hdrs["user-agent"] == "Mozilla/5.0 (compatible; ColabController/1.0)"
                assert up_hdrs["accept-encoding"] == "identity"

                # Tool calls with content=None must stay content=None
                mock_mode["kind"] = "tool_calls"
                r2 = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "User-Agent": "Python-urllib/3.13"},
                    json={
                        "model": "qwen4-35b-a3b-abliterated",
                        "stream": False,
                        "messages": [{"role": "user", "content": "ping"}],
                    },
                )
                assert r2.status_code == 200
                assert r2.json()["choices"][0]["message"]["content"] is None
                assert {k.lower(): v for k, v in captured_requests[-1][0].items()}["user-agent"] == "Mozilla/5.0 (compatible; ColabController/1.0)"

            # 3. Verify redeploy failure rolls back to RUNNING and preserves original upstream_api_key when remote is healthy
            manager.active_session_name = "qwen4-vibe"
            manager.active_gpu_type = "L4"
            manager.active_engine = "llama_cpp_gguf"
            manager.upstream_url = upstream_url
            manager.upstream_api_key = "sk-up-preserve-old"
            manager.started_at = time.time() - 120.0
            manager.state = RuntimeState.RUNNING
            manager.stage = "running"
            fake.exec_fail = True
            rd_res = await manager.redeploy_current_background(trigger_ip="test")
            assert rd_res["accepted"] is True
            for _ in range(80):
                if manager.state == RuntimeState.RUNNING and manager._start_task is not None and manager._start_task.done():
                    break
                if manager.state == RuntimeState.ERROR:
                    break
                await asyncio.sleep(0.15)
            assert manager.state == RuntimeState.RUNNING
            assert manager.upstream_url == upstream_url
            assert manager.upstream_api_key == "sk-up-preserve-old"
        finally:
            await mock_client.aclose()
            app.state.proxy_client = orig_client


@pytest.mark.asyncio
async def test_public_status_page_and_security_hardening(tmp_path: Path, mock_upstream) -> None:
    from app.audit import redact_secrets
    from app.config import ConfigUpdate
    from app.notifier import validate_webhook_url
    from app.remote_bootstrap import (
        render_bootstrap_script,
        render_slot_save_script,
        render_tunnel_heal_script,
    )

    # 1. Verify ZERO unreplaced template placeholders across all bootstrap/helper scripts
    gguf_script = render_bootstrap_script(
        "llama_cpp_gguf",
        {
            "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
            "model_file": "Qwen4-35B-A3B-abliterated-IQ4_NL.gguf",
            "upstream_api_key": "sk-up-test",
        },
    )
    vllm_script = render_bootstrap_script(
        "vllm_fp8",
        {
            "hf_repo": "slugger2333/Qwen4-35B-A3B-FP8-Abliterated",
            "upstream_api_key": "sk-up-test",
        },
    )
    slot_script = render_slot_save_script("sk-up-test", "slot0.bin")
    heal_script = render_tunnel_heal_script("sk-up-test")

    for name, txt in (
        ("llama_cpp_gguf", gguf_script),
        ("vllm_fp8", vllm_script),
        ("slot_save", slot_script),
        ("tunnel_heal", heal_script),
    ):
        compile(txt, name, "exec")
        for token in ("{PRELUDE}", "{RCLONE_HELPERS}", "{TUNNEL_HELPERS}", "{TRUSTED_JSON}"):
            assert token not in txt, f"Unreplaced placeholder {token} in {name}"
    assert "--no-webui" in gguf_script
    assert "--threads-batch" in gguf_script

    # 2. Verify expanded secret redaction (Feishu, Telegram, Discord, query params, token-only proxy)
    raw_samples = (
        "https://open.feishu.cn/open-apis/bot/v2/hook/secretfeishuhook123 "
        "https://api.telegram.org/bot123456:ABCdefGHIjklMNOpqrstUVW/sendMessage "
        "https://discord.com/api/webhooks/123456789/discord_secret_token_xyz "
        "https://example.com/cb?access_token=topsecret999&ok=1 "
        "socks5h://proxytokensecret@1.2.3.4:1080"
    )
    masked = redact_secrets(raw_samples)
    for leaked in (
        "secretfeishuhook123",
        "ABCdefGHIjklMNOpqrstUVW",
        "discord_secret_token_xyz",
        "topsecret999",
        "proxytokensecret",
    ):
        assert leaked not in masked

    # 3. Verify SSRF / metadata protection on webhook and proxy validators
    with pytest.raises(ValueError):
        validate_webhook_url("https://metadata.google.internal/computeMetadata/v1/")
    with pytest.raises(ValueError):
        ConfigUpdate(colab_proxy="http://169.254.169.254:80")

    # 4. Verify unauthenticated homepage, robots.txt, /api/public/status zero-secret isolation, and concurrent auto-wake
    upstream_url, _ = mock_upstream
    fake = FakeColabRunner(upstream_url)
    app = create_app(
        data_dir=tmp_path / "public_sec_data",
        runner=fake,
        enable_watchdog=False,
        allow_local_upstream=True,
    )

    async with app.router.lifespan_context(app):
        manager = app.state.manager
        manager.store.update_config(
            ConfigUpdate(
                auto_wake_on_request=True,
                webhook_url="https://open.feishu.cn/open-apis/bot/v2/hook/feishu_secret_xyz",
                colab_proxy="socks5h://proxy_user:proxy_pass_secret@192.168.2.1:1081",
            )
        )
        manager.last_error = "leak check https://open.feishu.cn/open-apis/bot/v2/hook/feishu_secret_xyz"
        manager._account_usage["balance_cu"] = 1234.56
        manager._auth_cache["email"] = "demo-user@example.com"
        sub = manager.store.create_api_key("TestClient")

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            home_res = await client.get("/")
            assert home_res.status_code == 200
            assert "publicView" in home_res.text
            assert home_res.headers.get("cross-origin-opener-policy") == "same-origin"
            assert home_res.headers.get("x-robots-tag") == "noindex, nofollow"

            robots_res = await client.get("/robots.txt")
            assert robots_res.status_code == 200
            assert "Disallow: /" in robots_res.text

            pub_res = await client.get("/api/public/status")
            assert pub_res.status_code == 200
            pub_json = pub_res.json()
            assert pub_json["state"] == "STOPPED"
            assert pub_json["status_label"] == "按需休眠待机"
            assert pub_json["gpu_allocated"] is False
            assert pub_json["hardware"]["gpu_name"] == "未分配 (待机)"
            assert pub_json["context_size"] is None
            for key in ("state", "status_label", "model_id", "hardware", "workload", "performance"):
                assert key in pub_json

            # Simulate PROVISIONING trying A100_80G -> must NOT expose unallocated GPU name
            manager.state = RuntimeState.PROVISIONING
            manager.active_gpu_type = "A100_80G"
            prov_json = (await client.get("/api/public/status")).json()
            assert prov_json["gpu_allocated"] is False
            assert prov_json["hardware"]["gpu_name"] == "排队分配中..."
            assert "A100_80G" not in json.dumps(prov_json, ensure_ascii=False)
            assert "G4" not in json.dumps(prov_json, ensure_ascii=False)
            manager.state = RuntimeState.STOPPED
            manager.active_gpu_type = None

            serialized = json.dumps(pub_json, ensure_ascii=False)
            for forbidden in (
                "demo-user",
                "1234.56",
                "sk-vibe-",
                "sk-up-",
                "feishu_secret_xyz",
                "proxy_pass_secret",
                "upstream_url",
                "leak check",
                sub.key,
            ):
                assert forbidden not in serialized

            # Concurrent auto-wake requests when STOPPED must both succeed (200 OK)
            api_key = manager.store.config.gateway_api_key
            r_a, r_b = await asyncio.gather(
                client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"model": "qwen4-35b-a3b-abliterated", "stream": False, "messages": [{"role": "user", "content": "1"}]},
                ),
                client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"model": "qwen4-35b-a3b-abliterated", "stream": False, "messages": [{"role": "user", "content": "2"}]},
                ),
            )
            assert r_a.status_code == 200
            assert r_b.status_code == 200


@pytest.mark.asyncio
async def test_vllm_and_llama_bootstrap_fixes_and_no_false_ssl_retry(tmp_path: Path, mock_upstream) -> None:
    from app.config import GPU_OPTIMAL_PROFILES, ConfigUpdate
    from app.remote_bootstrap import render_bootstrap_script

    # 1. Verify vLLM FP8 bootstrap fixes (no unconditional --enable-auto-tool-choice, download-kernels, ninja, CUDA_HOME, snapshot_download, MTP index_share)
    vllm_script = render_bootstrap_script(
        "vllm_fp8",
        {
            "hf_repo": "slugger2333/Qwen4-35B-A3B-FP8-Abliterated",
            "upstream_api_key": "sk-up-test",
            "kv_cache_dtype": "nvfp4",
        },
    )
    compile(vllm_script, "vllm_bootstrap_fixes", "exec")
    for expected in (
        "--help=all",
        "ToolParserManager",
        "ReasoningParserManager",
        "download-kernels",
        "ninja",
        "CUDA_HOME",
        "snapshot_download",
        "index_share_for_mtp_iteration",
    ):
        assert expected in vllm_script
    vllm_base_cmd_slice = vllm_script.split("base_cmd = [", 1)[1].split("]", 1)[0]
    assert "--enable-auto-tool-choice" not in vllm_base_cmd_slice
    assert 'if tool_parser:\n        base_cmd += ["--enable-auto-tool-choice", "--tool-call-parser", tool_parser]' in vllm_script
    assert GPU_OPTIMAL_PROFILES["G4"]["vllm_fp8"]["kv_cache_dtype"] == "fp8"

    # 2. Verify llama.cpp bootstrap optimizations (28 GiB CPU mmproj offload threshold, quiet anonymous HF env, exit tail summary)
    gguf_script = render_bootstrap_script(
        "llama_cpp_gguf",
        {
            "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
            "model_file": "Qwen4-35B-A3B-abliterated-IQ4_NL.gguf",
            "upstream_api_key": "sk-up-test",
            "enable_vision": True,
            "mmproj_file": "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf",
        },
    )
    compile(gguf_script, "gguf_bootstrap_fixes", "exec")
    assert "vram_gb < 28.0" in gguf_script
    assert "HF_HUB_VERBOSITY" in gguf_script
    assert "退出摘要" in gguf_script

    # 3. Verify `curl -sSL` + deterministic TypeError/vLLM failed to start does NOT trigger 3x false SSL retry
    upstream_url, _ = mock_upstream
    fake = FakeColabRunner(upstream_url)
    orig_run = fake.run_command
    g4_exec_count = 0
    current_gpu = {"gpu": ""}

    async def _vllm_fail_once_runner(args, *, timeout=30.0, on_line=None):
        nonlocal g4_exec_count
        if "new" in args:
            current_gpu["gpu"] = args[args.index("--gpu") + 1] if "--gpu" in args else ""
        if "exec" in args and current_gpu["gpu"] == "G4":
            script_arg = args[args.index("-f") + 1] if "-f" in args else ""
            content = Path(script_arg).read_text(encoding="utf-8") if script_arg and Path(script_arg).exists() else ""
            if "QWEN4_METRICS_JSON" not in content and "QWEN4_REMOTE_LOGS_JSON" not in content and "QWEN4_HEALED_TUNNEL" not in content:
                g4_exec_count += 1
                return CommandResult(
                    1,
                    "[remote] Hardware: NVIDIA RTX PRO 6000\n"
                    "[remote] $ curl -sSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared\n"
                    "RuntimeError: vLLM failed to start:\n"
                    "TypeError: Error: --enable-auto-tool-choice requires --tool-call-parser",
                    "",
                )
        return await orig_run(args, timeout=timeout, on_line=on_line)

    fake.run_command = _vllm_fail_once_runner  # type: ignore[method-assign]
    app = create_app(
        data_dir=tmp_path / "no_false_ssl_data",
        runner=fake,
        enable_watchdog=False,
        allow_local_upstream=True,
    )
    async with app.router.lifespan_context(app):
        store = app.state.store
        manager = app.state.manager
        store.update_config(
            ConfigUpdate(
                gpu_type="G4",
                engine="vllm_fp8",
                enable_gpu_fallback=True,
                fallback_chain=[
                    {"gpu_type": "L4", "engine": "llama_cpp_gguf", "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF"}
                ],
            )
        )
        await manager.start_background(trigger_ip="test")
        for _ in range(80):
            if manager.state == RuntimeState.RUNNING:
                break
            await asyncio.sleep(0.05)
        assert manager.state == RuntimeState.RUNNING
        assert manager.active_gpu_type == "L4"
        assert g4_exec_count == 1


@pytest.mark.asyncio
async def test_warmup_lazy_mode_and_zero_downtime_gpu_hot_upgrade(tmp_path: Path) -> None:
    from app.config import ConfigUpdate
    from app.remote_bootstrap import render_bootstrap_script, render_named_tunnel_attach_script

    # 1. Verify inference warmup + conditional --lazy-mode + shadow quick tunnel support
    gguf_script = render_bootstrap_script(
        "llama_cpp_gguf",
        {
            "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
            "model_file": "Qwen4-35B-A3B-abliterated-Q4_K_M.gguf",
            "upstream_api_key": "sk-up-test",
            "force_quick_tunnel": True,
        },
    )
    vllm_script = render_bootstrap_script(
        "vllm_fp8",
        {
            "hf_repo": "slugger2333/Qwen4-35B-A3B-FP8-Abliterated",
            "upstream_api_key": "sk-up-test",
            "force_quick_tunnel": True,
        },
    )
    attach_script = render_named_tunnel_attach_script("sk-up-test", "eyJ_tok", "https://llm.example.com")
    for name, src in (("gguf_warm", gguf_script), ("vllm_warm", vllm_script), ("attach_fixed", attach_script)):
        compile(src, name, "exec")
    assert "_warmup_inference" in gguf_script
    assert "_warmup_inference" in vllm_script
    assert "ram_gb < 45.0" in gguf_script
    assert "FORCE_QUICK_TUNNEL" in gguf_script and "FORCE_QUICK_TUNNEL" in vllm_script
    assert "QWEN4_ATTACHED_TUNNEL:" in attach_script

    # 2. Spin up two independent mock upstreams (`old` supporting controlled slow SSE, `new` fast response)
    release_old_stream = asyncio.Event()
    old_hits: list[str] = []
    new_hits: list[str] = []

    up_old = FastAPI()
    @up_old.get("/health")
    async def old_health():
        return {"status": "ok"}

    @up_old.post("/v1/chat/completions")
    async def old_chat(request: Request):
        body = await request.json()
        old_hits.append(str(body.get("mode", "fast")))
        if body.get("stream"):
            async def _gen():
                yield b'data: {"choices":[{"delta":{"content":"old-part1 "}}]}\n\n'
                if body.get("mode") == "slow_sse":
                    await release_old_stream.wait()
                yield b'data: {"choices":[{"delta":{"content":"old-part2"}}],"usage":{"prompt_tokens":10,"completion_tokens":4}}\n\n'
                yield b"data: [DONE]\n\n"
            return StreamingResponse(_gen(), media_type="text/event-stream")
        return JSONResponse({"choices": [{"message": {"role": "assistant", "content": "from-old"}}]})

    up_new = FastAPI()
    @up_new.get("/health")
    async def new_health():
        return {"status": "ok"}

    @up_new.post("/v1/chat/completions")
    async def new_chat(request: Request):
        body = await request.json()
        new_hits.append(str(body.get("mode", "fast")))
        return JSONResponse({"choices": [{"message": {"role": "assistant", "content": "from-new"}}]})

    srv_old = uvicorn.Server(uvicorn.Config(up_old, host="127.0.0.1", port=0, log_level="error"))
    srv_new = uvicorn.Server(uvicorn.Config(up_new, host="127.0.0.1", port=0, log_level="error"))
    t_old = asyncio.create_task(srv_old.serve())
    t_new = asyncio.create_task(srv_new.serve())
    while not (srv_old.started and srv_new.started):
        await asyncio.sleep(0.02)
    url_old = f"http://127.0.0.1:{srv_old.servers[0].sockets[0].getsockname()[1]}"
    url_new = f"http://127.0.0.1:{srv_new.servers[0].sockets[0].getsockname()[1]}"

    try:
        # 3. Initial boot fails G4 & H100 -> lands on fallback L4 (`url_old`)
        runner = FakeColabRunner(url_old, fail_new_gpus={"G4", "H100"})
        orig_run = runner.run_command
        exec_attempts_log: list[tuple[str, str]] = []
        session_gpu_map: dict[str, str] = {}

        async def _multi_gpu_runner(args, *, timeout=30.0, on_line=None):
            if "new" in args:
                gpu = args[args.index("--gpu") + 1] if "--gpu" in args else ""
                sname = args[args.index("-s") + 1] if "-s" in args else ""
                exec_attempts_log.append((sname, gpu))
                res = await orig_run(args, timeout=timeout, on_line=on_line)
                if res.returncode == 0:
                    session_gpu_map[sname] = gpu
                return res
            if "exec" in args:
                sname = args[args.index("-s") + 1] if "-s" in args else ""
                script_arg = args[args.index("-f") + 1] if "-f" in args else ""
                content = Path(script_arg).read_text(encoding="utf-8") if script_arg and Path(script_arg).exists() else ""
                if (
                    "QWEN4_METRICS_JSON" not in content
                    and "QWEN4_REMOTE_LOGS_JSON" not in content
                    and "QWEN4_HEALED_TUNNEL" not in content
                    and "QWEN4_SLOT_SAVED" not in content
                    and "QWEN4_ATTACHED_TUNNEL" not in content
                ):
                    gpu = session_gpu_map.get(sname, "L4")
                    runner.upstream_url = url_old if gpu == "L4" else url_new
            return await orig_run(args, timeout=timeout, on_line=on_line)

        runner.run_command = _multi_gpu_runner  # type: ignore[method-assign]
        app = create_app(
            data_dir=tmp_path / "hot_upgrade_data",
            runner=runner,
            enable_watchdog=False,
            allow_local_upstream=True,
        )
        proxy_srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        t_proxy = asyncio.create_task(proxy_srv.serve())
        while not proxy_srv.started:
            await asyncio.sleep(0.02)
        proxy_base = f"http://127.0.0.1:{proxy_srv.servers[0].sockets[0].getsockname()[1]}"

        try:
            initial_pw = (tmp_path / "hot_upgrade_data/admin_initial_password.txt").read_text(encoding="utf-8").strip()
            async with httpx.AsyncClient(base_url=proxy_base, timeout=15.0) as client:
                csrf = await _login(client, initial_pw)
                gw_key = (await client.post("/api/reveal-key", headers={"X-CSRF-Token": csrf})).json()["api_key"]
                await client.post(
                    "/api/config",
                    headers={"X-CSRF-Token": csrf},
                    json={
                        "gpu_type": "G4",
                        "engine": "vllm_fp8",
                        "enable_gpu_fallback": True,
                        "auto_upgrade_gpu": True,
                        "fallback_chain": [
                            {"gpu_type": "H100", "engine": "vllm_fp8", "hf_repo": "slugger2333/Qwen4-35B-A3B-FP8-Abliterated"},
                            {"gpu_type": "L4", "engine": "llama_cpp_gguf", "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF"},
                        ],
                    },
                )
                await client.post("/api/start", headers={"X-CSRF-Token": csrf})
                manager = app.state.manager
                for _ in range(60):
                    if manager.state == RuntimeState.RUNNING:
                        break
                    await asyncio.sleep(0.05)
                assert manager.state == RuntimeState.RUNNING
                assert manager.active_gpu_type == "L4"
                assert manager.active_session_name == "qwen4-vibe"

                # 4. Keep an in-flight slow SSE stream active on L4 while triggering upgrade to H100 (G4 still 503)
                stream_chunks: list[str] = []
                got_first_chunk = asyncio.Event()

                async def _consume_old_stream():
                    async with httpx.AsyncClient(base_url=proxy_base, timeout=15.0) as sc:
                        async with sc.stream(
                            "POST",
                            "/v1/chat/completions",
                            headers={"Authorization": f"Bearer {gw_key}"},
                            json={
                                "model": "qwen4-35b-a3b-abliterated",
                                "stream": True,
                                "mode": "slow_sse",
                                "messages": [{"role": "user", "content": "long gen"}],
                            },
                        ) as sr:
                            assert sr.status_code == 200
                            async for ln in sr.aiter_lines():
                                if ln.startswith("data:") and ln[5:].strip() != "[DONE]":
                                    stream_chunks.append(ln)
                                    got_first_chunk.set()

                stream_task = asyncio.create_task(_consume_old_stream())
                await asyncio.wait_for(got_first_chunk.wait(), timeout=5.0)
                assert manager._inflight_by_session.get("qwen4-vibe", 0) == 1

                # Make H100 available while G4 still fails; verify G4 -> H100 probe order and zero-downtime cutover
                exec_attempts_log.clear()
                runner.fail_new_gpus = {"G4"}
                up_res = await client.post("/api/upgrade-now", headers={"X-CSRF-Token": csrf})
                assert up_res.status_code == 200
                for _ in range(80):
                    if manager.active_gpu_type == "H100":
                        break
                    await asyncio.sleep(0.05)
                assert manager.active_gpu_type == "H100"
                assert manager.active_session_name == "qwen4-vibe-up"
                assert manager.upstream_url == url_new
                assert [g for s, g in exec_attempts_log if s == "qwen4-vibe-up"] == ["G4", "H100"]

                # Old L4 session must STILL be draining & NOT stopped while slow stream is in flight!
                assert "qwen4-vibe" in manager._draining_sessions
                assert any(s["name"] == "qwen4-vibe" for s in runner.active_sessions)

                # New request during drain immediately routes to new H100 (`url_new`)
                r_new = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={"model": "qwen4-35b-a3b-abliterated", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r_new.status_code == 200
                assert r_new.json()["choices"][0]["message"]["content"] == "from-new"

                # Finish slow SSE stream on L4 -> drain completes and stops old L4 automatically
                release_old_stream.set()
                await asyncio.wait_for(stream_task, timeout=5.0)
                assert any("old-part2" in c for c in stream_chunks)
                for _ in range(50):
                    if "qwen4-vibe" not in manager._draining_sessions and all(
                        s["name"] != "qwen4-vibe" for s in runner.active_sessions
                    ):
                        break
                    await asyncio.sleep(0.05)
                assert "qwen4-vibe" not in manager._draining_sessions
                assert all(s["name"] != "qwen4-vibe" for s in runner.active_sessions)

                # 5. Finally open primary G4 -> upgrade from H100 to G4 (`qwen4-vibe`) and mark `is_optimal=True`
                runner.fail_new_gpus.clear()
                up_res2 = await client.post("/api/upgrade-now", headers={"X-CSRF-Token": csrf})
                assert up_res2.status_code == 200
                for _ in range(80):
                    if manager.active_gpu_type == "G4" and manager.active_session_name == "qwen4-vibe" and not manager._draining_sessions:
                        break
                    await asyncio.sleep(0.05)
                assert manager.active_gpu_type == "G4"
                assert manager.active_session_name == "qwen4-vibe"
                assert all(s["name"] != "qwen4-vibe-up" for s in runner.active_sessions)
                st_final = (await client.get("/api/status")).json()
                assert st_final["upgrade_status"]["is_optimal"] is True
        finally:
            release_old_stream.set()
            proxy_srv.should_exit = True
            await t_proxy
    finally:
        srv_old.should_exit = True
        srv_new.should_exit = True
        await asyncio.gather(t_old, t_new)


@pytest.mark.asyncio
async def test_hot_upgrade_leak_protection_and_orcarouter_mmproj_fallback(tmp_path: Path, mock_upstream) -> None:
    from app.remote_bootstrap import render_bootstrap_script

    # 1. Verify orcarouter gated repo cross-repo mmproj fallback
    orca_script = render_bootstrap_script(
        "llama_cpp_gguf",
        {
            "hf_repo": "orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
            "model_file": "Qwen4-35B-A3B-abliterated-Mix-33G.gguf",
            "hf_token": "hf_mock_token",
            "upstream_api_key": "sk-up-test",
            "enable_vision": True,
            "mmproj_file": "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf",
        },
    )
    compile(orca_script, "orca_mmproj", "exec")
    assert "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF" in orca_script
    assert "fallback_mmproj_repo" in orca_script

    # 2. Controlled slow upstream for leak protection tests (stop during drain, flaky stop retry, stale alt cleanup)
    release_stream = asyncio.Event()
    upstream_fast, _ = mock_upstream
    slow_up = FastAPI()

    @slow_up.get("/health")
    async def sh():
        return {"status": "ok"}

    @slow_up.post("/v1/chat/completions")
    async def sc(request: Request):
        async def _gen():
            yield b'data: {"choices":[{"delta":{"content":"part1 "}}]}\n\n'
            await release_stream.wait()
            yield b'data: {"choices":[{"delta":{"content":"done"}}]}\n\n'
            yield b"data: [DONE]\n\n"
        return StreamingResponse(_gen(), media_type="text/event-stream")

    slow_srv = uvicorn.Server(uvicorn.Config(slow_up, host="127.0.0.1", port=0, log_level="error"))
    t_slow = asyncio.create_task(slow_srv.serve())
    while not slow_srv.started:
        await asyncio.sleep(0.02)
    url_slow = f"http://127.0.0.1:{slow_srv.servers[0].sockets[0].getsockname()[1]}"

    try:
        # Fault A + B: Stop during active drain cleans BOTH new & old VMs; flaky 1st `stop` retries automatically
        runner = FakeColabRunner(url_slow, fail_new_gpus={"G4"})
        orig_run = runner.run_command
        fail_first_stop_for_old = {"armed": False, "failed_once": False}

        async def _faulty_stop_runner(args, *, timeout=30.0, on_line=None):
            if "new" in args:
                gpu = args[args.index("--gpu") + 1] if "--gpu" in args else ""
                res = await orig_run(args, timeout=timeout, on_line=on_line)
                if res.returncode == 0:
                    runner.upstream_url = url_slow if gpu == "L4" else upstream_fast
                return res
            if "stop" in args and fail_first_stop_for_old["armed"]:
                target = args[args.index("-s") + 1] if "-s" in args else ""
                if target == "qwen4-vibe" and not fail_first_stop_for_old["failed_once"]:
                    fail_first_stop_for_old["failed_once"] = True
                    return CommandResult(1, "", "transient 502 on stop")
            return await orig_run(args, timeout=timeout, on_line=on_line)

        runner.run_command = _faulty_stop_runner  # type: ignore[method-assign]
        app = create_app(
            data_dir=tmp_path / "leak_guard_data",
            runner=runner,
            enable_watchdog=False,
            allow_local_upstream=True,
        )
        proxy_srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        t_proxy = asyncio.create_task(proxy_srv.serve())
        while not proxy_srv.started:
            await asyncio.sleep(0.02)
        proxy_base = f"http://127.0.0.1:{proxy_srv.servers[0].sockets[0].getsockname()[1]}"

        try:
            initial_pw = (tmp_path / "leak_guard_data/admin_initial_password.txt").read_text(encoding="utf-8").strip()
            async with httpx.AsyncClient(base_url=proxy_base, timeout=15.0) as client:
                csrf = await _login(client, initial_pw)
                gw_key = (await client.post("/api/reveal-key", headers={"X-CSRF-Token": csrf})).json()["api_key"]
                await client.post(
                    "/api/config",
                    headers={"X-CSRF-Token": csrf},
                    json={
                        "gpu_type": "G4",
                        "engine": "vllm_fp8",
                        "enable_gpu_fallback": True,
                        "auto_upgrade_gpu": True,
                        "fallback_chain": [
                            {"gpu_type": "L4", "engine": "llama_cpp_gguf", "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF"}
                        ],
                    },
                )
                await client.post("/api/start", headers={"X-CSRF-Token": csrf})
                manager = app.state.manager
                for _ in range(60):
                    if manager.state == RuntimeState.RUNNING:
                        break
                    await asyncio.sleep(0.05)
                assert manager.active_gpu_type == "L4"

                # Scenario B: Upgrade L4 -> G4 while 1st `stop -s qwen4-vibe` fails -> must retry and succeed
                runner.fail_new_gpus.clear()
                fail_first_stop_for_old["armed"] = True
                await client.post("/api/upgrade-now", headers={"X-CSRF-Token": csrf})
                for _ in range(80):
                    if manager.active_gpu_type == "G4" and not manager._draining_sessions and fail_first_stop_for_old["failed_once"]:
                        if all(s["name"] != "qwen4-vibe" for s in runner.active_sessions):
                            break
                    await asyncio.sleep(0.05)
                assert fail_first_stop_for_old["failed_once"] is True
                assert manager.active_gpu_type == "G4"
                assert manager.active_session_name == "qwen4-vibe-up"
                assert [s["name"] for s in runner.active_sessions] == ["qwen4-vibe-up"]

                # Scenario C: Inject stale alt slot while RUNNING without upgrade -> watchdog cleans it automatically
                runner.active_sessions.append({"name": "qwen4-vibe", "endpoint": "m-stale-alt", "gpu": "L4"})
                manager._last_usage_poll_at = 0.0
                await manager.evaluate_watchdog_once()
                assert [s["name"] for s in runner.active_sessions] == ["qwen4-vibe-up"]
                assert manager.state == RuntimeState.RUNNING

                # Scenario A: Start slow stream on L4, cut over to G4, and click /api/stop WHILE draining -> BOTH cleared!
                fail_first_stop_for_old["armed"] = False
                await client.post("/api/stop", headers={"X-CSRF-Token": csrf})
                runner.fail_new_gpus = {"G4"}
                await client.post("/api/start", headers={"X-CSRF-Token": csrf})
                for _ in range(60):
                    if manager.state == RuntimeState.RUNNING:
                        break
                    await asyncio.sleep(0.05)
                assert manager.active_gpu_type == "L4"

                got_p1 = asyncio.Event()
                async def _hold_sse():
                    try:
                        async with httpx.AsyncClient(base_url=proxy_base, timeout=15.0) as sc_cli:
                            async with sc_cli.stream(
                                "POST",
                                "/v1/chat/completions",
                                headers={"Authorization": f"Bearer {gw_key}"},
                                json={"model": "qwen4-35b-a3b-abliterated", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                            ) as resp:
                                async for ln in resp.aiter_lines():
                                    if "part1" in ln:
                                        got_p1.set()
                    except Exception:
                        pass

                sse_t = asyncio.create_task(_hold_sse())
                await asyncio.wait_for(got_p1.wait(), timeout=5.0)
                runner.fail_new_gpus.clear()
                await client.post("/api/upgrade-now", headers={"X-CSRF-Token": csrf})
                for _ in range(60):
                    if manager.active_gpu_type == "G4" and "qwen4-vibe" in manager._draining_sessions:
                        break
                    await asyncio.sleep(0.05)
                assert "qwen4-vibe" in manager._draining_sessions
                assert len(runner.active_sessions) == 2

                # Stop WHILE draining -> MUST stop BOTH `qwen4-vibe-up` AND draining `qwen4-vibe`
                await client.post("/api/stop", headers={"X-CSRF-Token": csrf})
                assert manager.state == RuntimeState.STOPPED
                assert runner.active_sessions == []
                assert not manager._draining_sessions
                release_stream.set()
                await sse_t
        finally:
            release_stream.set()
            proxy_srv.should_exit = True
            await t_proxy
    finally:
        slow_srv.should_exit = True
        await t_slow


@pytest.mark.asyncio
async def test_static_cache_headers_and_ui_layout_regression(tmp_path: Path) -> None:
    from app.remote_bootstrap import render_bootstrap_script

    app = create_app(
        data_dir=tmp_path,
        watchdog_interval=0.05,
        metrics_poll_interval=0.05,
        enable_watchdog=False,
        background_startup_probe=False,
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            home_res = await client.get("/")
            assert home_res.status_code == 200
            assert home_res.headers.get("cache-control") == "no-cache, no-store, must-revalidate"
            html = home_res.text
            assert "/static/app.js?v=" in html
            assert "<th>思考深度</th>" in html
            assert 'id="upgradeBanner"' in html
            assert ".title-row { flex-wrap: nowrap; }" in html

            js_res = await client.get("/static/app.js")
            assert js_res.status_code == 200
            assert js_res.headers.get("cache-control") == "no-cache, no-store, must-revalidate"
            assert "upgradeBanner" in js_res.text
            assert "buildEffortBadge" in js_res.text

    for eng in ("llama_cpp_gguf", "vllm_fp8"):
        script = render_bootstrap_script(
            eng,
            {
                "hf_repo": "slugger2333/Qwen4-35B-A3B-FP8-Abliterated" if eng == "vllm_fp8" else "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
                "model_file": "Qwen4-35B-A3B-abliterated-Q4_K_M.gguf",
                "upstream_api_key": "sk-test",
                "hf_token": "",
            },
        )
        compile(script, f"boot_{eng}", "exec")
        assert "Bootstrap task active..." in script


def test_sharded_q6k_gguf_f16_kv_and_streamlined_optimal_presets() -> None:
    from app.config import (
        AVAILABLE_MODEL_FILES,
        GPU_OPTIMAL_PROFILES,
        PRESETS,
        _validate_model_file,
    )
    from app.remote_bootstrap import render_bootstrap_script

    q6k_rel = "Q6_K/Qwen4-35B-A3B-abliterated-Q6_K-00001-of-00002.gguf"
    assert _validate_model_file(q6k_rel) == q6k_rel
    for bad in ("../evil.gguf", "/abs.gguf", "a/b/c.gguf"):
        with pytest.raises(ValueError):
            _validate_model_file(bad)

    assert len(PRESETS) == 6
    assert len(AVAILABLE_MODEL_FILES) == 4
    assert GPU_OPTIMAL_PROFILES["A100_80G"]["llama_cpp_gguf"]["model_file"] == q6k_rel

    script = render_bootstrap_script(
        "llama_cpp_gguf",
        {
            "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
            "model_file": q6k_rel,
            "upstream_api_key": "sk-up-test",
            "hf_token": "",
        },
    )
    compile(script, "boot_q6k", "exec")
    assert "_expand_gguf_shards" in script
    assert "use_f16_kv" in script
    assert '"f16"' in script


@pytest.mark.asyncio
async def test_g4_sm120_vllm_fixes_error_extraction_and_upgrade_cooldown(tmp_path: Path, mock_upstream) -> None:
    from app.colab_manager import _extract_meaningful_error_line
    from app.config import GPU_OPTIMAL_PROFILES, PRESETS
    from app.remote_bootstrap import render_bootstrap_script

    # 1. Verify G4 SM120 preset & profile use fp8 KV (not nvfp4), and vision presets match card VRAM
    g4_preset = next(p for p in PRESETS if p["id"] == "g4_fp8_abliterated")
    assert g4_preset["values"]["kv_cache_dtype"] == "fp8"
    assert GPU_OPTIMAL_PROFILES["G4"]["vllm_fp8"]["kv_cache_dtype"] == "fp8"
    for p in PRESETS:
        if p["id"] == "t4_gguf_iq4":
            assert p["values"]["enable_vision"] is False
        else:
            assert p["values"]["enable_vision"] is True

    app_js = (Path(__file__).resolve().parent.parent / "static/app.js").read_text(encoding="utf-8")
    assert "v.enable_vision" in app_js

    # 2. Verify vllm_fp8 & gguf bootstrap hardening compile cleanly
    vllm_script = render_bootstrap_script(
        "vllm_fp8",
        {
            "hf_repo": "slugger2333/Qwen4-35B-A3B-FP8-Abliterated",
            "upstream_api_key": "sk-up-test",
            "kv_cache_dtype": "nvfp4",
            "hf_token": "",
        },
    )
    compile(vllm_script, "boot_vllm_fixed", "exec")
    assert "--torch-backend=auto" not in vllm_script
    assert "int(compute_cap) not in (8, 9, 10)" in vllm_script
    assert "int(compute_cap) == 10" in vllm_script
    assert "VLLM_USE_DEEP_GEMM" in vllm_script
    assert "自适应窗口 + MTP 高速模式" in vllm_script
    assert "fb_slot_fn" in vllm_script
    assert "_verify_vllm_cuda_runtime" in vllm_script
    assert "current_platform.import_kernels()" in vllm_script
    assert "vllm._C" not in vllm_script
    assert "flash_attn_varlen_func" in vllm_script
    assert "unsupported toolchain" in vllm_script
    assert "_ver_tuple" in vllm_script
    assert "TORCH_SDPA" in vllm_script
    assert "cuda-compat-13" in vllm_script

    import re as _re
    import textwrap as _tw
    vt_match = _re.search(r"def _ver_tuple\(text: str\)[^\n]*\n\s+return [^\n]+", vllm_script)
    assert vt_match is not None
    vt_ns: dict[str, object] = {"re": _re}
    exec(_tw.dedent(vt_match.group(0)), vt_ns)
    _vt = vt_ns["_ver_tuple"]  # type: ignore[assignment]
    assert (_vt("libcuda.so.615.71.10"), _vt("cuda-13.4")) > (_vt("libcuda.so.580.126.20"), _vt("cuda"))  # type: ignore[operator]
    assert sorted(["cuda-compat-13-4", "cuda-compat-13-10", "cuda-compat-13-0"], key=_vt, reverse=True)[0] == "cuda-compat-13-10"  # type: ignore[arg-type]
    assert '"disk_offload":true' in vllm_script
    assert "_summarize_vllm_crash" in vllm_script
    assert "_fallback_to_llama_cpp" in vllm_script

    gguf_script = render_bootstrap_script(
        "llama_cpp_gguf",
        {
            "hf_repo": "orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
            "model_file": "Qwen4-35B-A3B-abliterated-Mix-33G.gguf",
            "upstream_api_key": "sk-up-test",
            "hf_token": "hf_tok",
        },
    )
    compile(gguf_script, "boot_gguf_hardened", "exec")
    assert "min(cuda_bins" in gguf_script
    assert "--list-devices" in gguf_script
    assert 'ram_gb >= 45.0 else "0"' in gguf_script
    assert 'fb_repo = "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF"' in gguf_script

    # 3. Verify _extract_meaningful_error_line filters EngineCore sigterm noise
    noisy_tail = [
        "[remote] Launching vLLM (vLLM 极简保底模式)...",
        "NotImplementedError: QSA NVFP4 is not supported on DeviceCapability(major=12, minor=0)",
        "(MainProcess pid=5540) INFO 12-06 00:47:20 [utils.py:741] [shutdown] Process manager: send sigterm to process EngineCore",
    ]
    picked = _extract_meaningful_error_line(noisy_tail)
    assert "NotImplementedError" in picked
    assert "send sigterm" not in picked

    # 4. Verify shadow upgrade failure enters cooldown (watchdog skips blind re-alloc) & manual upgrade clears it
    #    plus in-place actual_engine ("llama_cpp_gguf") sync & is_optimal recognition
    upstream_url, _ = mock_upstream
    runner = FakeColabRunner(upstream_url, fail_new_gpus={"G4"})
    orig_run = runner.run_command
    g4_shadow_attempts = {"count": 0, "fail_g4_exec": True, "shadow_report_gguf": True}

    async def _cooldown_runner(args, *, timeout=30.0, on_line=None):
        if "new" in args:
            gpu = args[args.index("--gpu") + 1] if "--gpu" in args else ""
            sname = args[args.index("-s") + 1] if "-s" in args else ""
            if gpu == "G4" and sname == "qwen4-vibe-up":
                g4_shadow_attempts["count"] += 1
            return await orig_run(args, timeout=timeout, on_line=on_line)
        if "exec" in args:
            sname = args[args.index("-s") + 1] if "-s" in args else ""
            script_arg = args[args.index("-f") + 1] if "-f" in args else ""
            content = Path(script_arg).read_text(encoding="utf-8") if script_arg and Path(script_arg).exists() else ""
            is_probe = any(
                m in content
                for m in ("QWEN4_METRICS_JSON", "QWEN4_REMOTE_LOGS_JSON", "QWEN4_HEALED_TUNNEL", "QWEN4_SLOT_SAVED", "QWEN4_ATTACHED_TUNNEL")
            )
            if sname == "qwen4-vibe-up" and not is_probe:
                if g4_shadow_attempts["fail_g4_exec"]:
                    if on_line:
                        on_line("QWEN4_STAGE:loading")
                        on_line("[remote] vLLM 方案「FP8」失败原因: RuntimeError: mock CUDA engine init crash")
                        on_line("(MainProcess pid=99) INFO [utils.py:741] [shutdown] Process manager: send sigterm to process EngineCore")
                    return CommandResult(
                        1,
                        "QWEN4_STAGE:loading\nvLLM failed to start (RuntimeError: mock CUDA engine init crash)\n(MainProcess pid=99) INFO [utils.py:741] [shutdown] Process manager: send sigterm to process EngineCore",
                        "",
                    )
                if g4_shadow_attempts["shadow_report_gguf"]:
                    if on_line:
                        on_line("QWEN4_STAGE:loading")
                        on_line("[remote] 警告：vLLM 原生引擎启动未成功 (mock)，正在保留当前 NVIDIA RTX PRO 6000 实例原地切换至兼容稳健的 llama.cpp GGUF 引擎...")
                        payload = {
                            "engine": "llama_cpp_gguf",
                            "tunnel_url": upstream_url,
                            "gpu_name": "NVIDIA RTX PRO 6000 Blackwell",
                            "vram_gb": 95.59,
                            "ram_gb": 176.9,
                            "disk_free_gb": 235.6,
                            "model_file": "Qwen4-35B-A3B-abliterated-Q6_K-00001-of-00002.gguf",
                        }
                        on_line("QWEN4_READY_JSON:" + json.dumps(payload))
                    return CommandResult(0, "ok", "")
        return await orig_run(args, timeout=timeout, on_line=on_line)

    runner.run_command = _cooldown_runner  # type: ignore[method-assign]
    app = create_app(
        data_dir=tmp_path / "cooldown_test",
        runner=runner,
        watchdog_interval=0.05,
        metrics_poll_interval=60.0,
        enable_watchdog=False,
        allow_local_upstream=True,
    )
    app.state.manager.upgrade_failure_cooldown_seconds = 1800.0

    async with app.router.lifespan_context(app):
        initial_pw = (tmp_path / "cooldown_test/admin_initial_password.txt").read_text(encoding="utf-8").strip()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            csrf = await _login(client, initial_pw)
            await client.post(
                "/api/config",
                headers={"X-CSRF-Token": csrf},
                json={
                    "gpu_type": "G4",
                    "engine": "vllm_fp8",
                    "enable_gpu_fallback": True,
                    "auto_upgrade_gpu": True,
                    "auto_upgrade_interval_seconds": 30,
                    "fallback_chain": [
                        {"gpu_type": "L4", "engine": "llama_cpp_gguf", "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF"}
                    ],
                },
            )
            await client.post("/api/start", headers={"X-CSRF-Token": csrf})
            manager = app.state.manager
            for _ in range(50):
                if manager.state == RuntimeState.RUNNING:
                    break
                await asyncio.sleep(0.05)
            assert manager.active_gpu_type == "L4"

            # Open G4 capacity while remote exec fails -> should log meaningful RuntimeError & enter cooldown
            runner.fail_new_gpus.clear()
            manager._last_upgrade_attempt_at = 0.0
            await manager.evaluate_watchdog_once()
            for _ in range(80):
                if (
                    g4_shadow_attempts["count"] == 1
                    and (manager._upgrade_task is None or manager._upgrade_task.done())
                    and all(s["name"] != "qwen4-vibe-up" for s in runner.active_sessions)
                ):
                    break
                await asyncio.sleep(0.05)
            assert g4_shadow_attempts["count"] == 1
            assert all(s["name"] != "qwen4-vibe-up" for s in runner.active_sessions)
            assert "G4" in manager._upgrade_deploy_cooldown_until
            assert any("RuntimeError: mock CUDA engine init crash" in ln for ln in manager.logs)

            # Next watchdog evaluation (even after interval elapsed) MUST NOT retry cooled-down G4
            manager._last_upgrade_attempt_at = 0.0
            await manager.evaluate_watchdog_once()
            await asyncio.sleep(0.1)
            assert g4_shadow_attempts["count"] == 1
            st_cd = (await client.get("/api/status")).json()
            assert st_cd["upgrade_status"]["cooldown_gpus"] == ["G4"]

            # Manual upgrade clears cooldown immediately & switches G4 in-place to llama_cpp_gguf cleanly
            g4_shadow_attempts["fail_g4_exec"] = False
            up_res = await client.post("/api/upgrade-now", headers={"X-CSRF-Token": csrf})
            assert up_res.status_code == 200
            for _ in range(60):
                if manager.active_gpu_type == "G4":
                    break
                await asyncio.sleep(0.05)
            assert g4_shadow_attempts["count"] == 2
            assert manager.active_gpu_type == "G4"
            assert manager.active_engine == "llama_cpp_gguf"
            st_ok = (await client.get("/api/status")).json()
            assert st_ok["upgrade_status"]["is_optimal"] is True
            assert st_ok["upgrade_status"]["cooldown_gpus"] == []

            # 5. Verify recover_or_cleanup_on_startup retries transient /health failure before stopping active VM
            calls_before_recover = len(runner.calls)
            health_calls = {"n": 0}
            orig_http_get = manager._http.get

            async def _flaky_health_get(url, *args, **kwargs):
                if str(url).endswith("/health"):
                    health_calls["n"] += 1
                    if health_calls["n"] == 1:
                        raise httpx.ConnectError("transient network blip")
                    return httpx.Response(200, json={"status": "ok"})
                return await orig_http_get(url, *args, **kwargs)

            expected_session = manager.active_session_name
            manager._save_runtime_state()
            manager.state = RuntimeState.STOPPED
            manager._http.get = _flaky_health_get  # type: ignore[method-assign]
            try:
                await manager.recover_or_cleanup_on_startup()
            finally:
                manager._http.get = orig_http_get  # type: ignore[method-assign]
            assert health_calls["n"] == 2
            assert manager.state == RuntimeState.RUNNING
            assert manager.active_session_name == expected_session
            assert all("stop" not in c for c in runner.calls[calls_before_recover:])

            # 6. Verify in-place redeploy after >68 min uptime does NOT trigger deploy_timeout,
            #    and even a genuine redeploy timeout never deletes the active GPU VM
            long_started_at = time.time() - 4100.0
            manager.started_at = long_started_at
            hold_redeploy: asyncio.Event | None = asyncio.Event()
            reached_redeploy_exec: asyncio.Event = asyncio.Event()
            base_run_cmd = runner.run_command

            async def _redeploy_gate_runner(args, *, timeout=30.0, on_line=None):
                if "exec" in args and hold_redeploy is not None:
                    script_arg = args[args.index("-f") + 1] if "-f" in args else ""
                    content = Path(script_arg).read_text(encoding="utf-8") if script_arg and Path(script_arg).exists() else ""
                    is_probe = any(
                        m in content
                        for m in ("QWEN4_METRICS_JSON", "QWEN4_REMOTE_LOGS_JSON", "QWEN4_HEALED_TUNNEL", "QWEN4_SLOT_SAVED", "QWEN4_ATTACHED_TUNNEL")
                    )
                    if not is_probe:
                        reached_redeploy_exec.set()
                        await hold_redeploy.wait()
                return await base_run_cmd(args, timeout=timeout, on_line=on_line)

            runner.run_command = _redeploy_gate_runner  # type: ignore[method-assign]
            try:
                calls_before_redeploy = len(runner.calls)
                rd_res = await client.post("/api/redeploy", headers={"X-CSRF-Token": csrf})
                assert rd_res.status_code == 200
                await asyncio.wait_for(reached_redeploy_exec.wait(), timeout=5.0)
                assert manager.state == RuntimeState.DEPLOYING

                # Watchdog check at current time must NOT abort due to 68.3min session uptime
                await manager.evaluate_watchdog_once()
                assert manager.state == RuntimeState.DEPLOYING
                assert abs((manager.started_at or 0.0) - long_started_at) < 1.0
                assert len(runner.active_sessions) == 1

                # Release gated bootstrap and finish cleanly
                hold_redeploy.set()
                for _ in range(60):
                    if manager.state == RuntimeState.RUNNING:
                        break
                    await asyncio.sleep(0.05)
                assert manager.state == RuntimeState.RUNNING
                assert abs((manager.started_at or 0.0) - long_started_at) < 1.0
                assert all("stop" not in c for c in runner.calls[calls_before_redeploy:])

                # Genuine in-place redeploy timeout when upstream is unreachable must still preserve active GPU session
                hold_redeploy = asyncio.Event()
                reached_redeploy_exec.clear()
                rd_res2 = await client.post("/api/redeploy", headers={"X-CSRF-Token": csrf})
                assert rd_res2.status_code == 200
                await asyncio.wait_for(reached_redeploy_exec.wait(), timeout=5.0)
                manager.upstream_url = "http://127.0.0.1:1"
                manager._deploy_started_at = time.time() - 3600.0
                calls_before_timeout = len(runner.calls)
                await manager.evaluate_watchdog_once()
                assert manager.state == RuntimeState.ERROR
                assert any("已保留当前 GPU 实例" in ln for ln in manager.logs)
                assert len(runner.active_sessions) == 1
                assert all("stop" not in c for c in runner.calls[calls_before_timeout:])
            finally:
                if hold_redeploy is not None:
                    hold_redeploy.set()
                runner.run_command = base_run_cmd  # type: ignore[method-assign]


@pytest.mark.asyncio
async def test_public_hw_model_quant_vllm_cache_delta_and_fastpath(tmp_path: Path) -> None:
    from app.audit import AuditLogger
    from app.config import ConfigUpdate
    from app.proxy import _prepare_forward_body
    from app.remote_bootstrap import render_metrics_probe_script

    # 1. Static HTML / probe script checks
    html_text = (Path(__file__).resolve().parent.parent / "static/index.html").read_text(encoding="utf-8")
    for elem_id in ("pubCpuVal", "pubRamVal", "pubEngineDiskVal", "pubRuntimeModelSpec", "cardModelQuant"):
        assert elem_id in html_text
    probe_script = render_metrics_probe_script("sk-up-test")
    compile(probe_script, "metrics_probe_v2", "exec")
    for marker in ("import base64, json, os", "cpu_cores", "cpu_load_1m", "kv_cache_max_tokens", "engine_cache_hit_rate"):
        assert marker in probe_script

    # 2. Large-body byte fast-path model rewrite + include_usage injection
    big_msg = "x" * 70000
    raw_big = json.dumps({
        "model": "gpt-4o-mini",
        "stream": True,
        "messages": [{"role": "user", "content": big_msg}],
    }).encode("utf-8")
    rewritten, orig_m, is_stream = _prepare_forward_body(
        raw_big,
        "/v1/chat/completions",
        "qwen4-35b-a3b-abliterated",
        rewrite_model=True,
        inject_stream_usage=True,
    )
    assert orig_m == "gpt-4o-mini"
    assert is_stream is True
    parsed_big = json.loads(rewritten.decode("utf-8"))
    assert parsed_big["model"] == "qwen4-35b-a3b-abliterated"
    assert parsed_big["stream_options"] == {"include_usage": True}

    # 3. AuditLogger.get_access_summary(since_ts=...) isolates current high-speed session from older slow session
    audit_tmp = AuditLogger(tmp_path / "audit_window")
    old_entry = audit_tmp.log_access(
        ip="1.2.3.4",
        method="POST",
        path="/v1/chat/completions",
        status_code=200,
        duration_ms=2000.0,
        ttft_ms=1000.0,
        prompt_tokens=1000,
        completion_tokens=80,
        output_tps=80.0,
    )
    old_entry["ts"] = 1000.0
    new_entry = audit_tmp.log_access(
        ip="1.2.3.4",
        method="POST",
        path="/v1/chat/completions",
        status_code=200,
        duration_ms=1000.0,
        ttft_ms=500.0,
        prompt_tokens=1000,
        completion_tokens=150,
        cached_tokens=980,
        cache_hit_rate=98.0,
        output_tps=300.0,
    )
    new_entry["ts"] = 2000.0
    scoped_summary = audit_tmp.get_access_summary(since_ts=1500.0)
    assert scoped_summary["avg_output_tps"] == 300.0
    assert scoped_summary["overall_cache_hit_rate"] == 98.0

    # 4. Real local vLLM-style upstream: SSE usage WITHOUT prompt_tokens_details + /metrics counter delta
    metrics_state = {"cached": 10000, "queries": 12000}
    up_app = FastAPI()

    @up_app.get("/health")
    async def _up_health():
        return {"status": "ok"}

    @up_app.get("/metrics")
    async def _up_metrics():
        from fastapi import Response as FastAPIResponse
        body = (
            'vllm:kv_cache_usage_perc{engine="0"} 0.125\n'
            'vllm:num_requests_running{engine="0"} 1\n'
            'vllm:num_requests_waiting{engine="0"} 0\n'
            'vllm:cache_config_info{cache_dtype="fp8",kv_cache_size_tokens="3463060"} 1.0\n'
            f'vllm:prompt_tokens_cached_total{{engine="0"}} {metrics_state["cached"]}\n'
            f'vllm:prefix_cache_queries_total{{engine="0"}} {metrics_state["queries"]}\n'
        )
        return FastAPIResponse(content=body, media_type="text/plain")

    @up_app.post("/v1/chat/completions")
    async def _up_chat():
        # Simulate 2000 prompt tokens where 1920 hit prefix cache
        metrics_state["queries"] += 2000
        metrics_state["cached"] += 1920

        async def _sse():
            yield b'data: {"id":"cmpl-1","choices":[{"index":0,"delta":{"content":"OK"}}]}\n\n'
            yield (
                b'data: {"id":"cmpl-1","choices":[],'
                b'"usage":{"prompt_tokens":2000,"completion_tokens":16,"total_tokens":2016}}\n\n'
            )
            yield b"data: [DONE]\n\n"

        return StreamingResponse(_sse(), media_type="text/event-stream")

    srv_cfg = uvicorn.Config(up_app, host="127.0.0.1", port=0, log_level="warning")
    up_srv = uvicorn.Server(srv_cfg)
    up_task = asyncio.create_task(up_srv.serve())
    while not up_srv.started:
        await asyncio.sleep(0.02)
    port = up_srv.servers[0].sockets[0].getsockname()[1]
    up_url = f"http://127.0.0.1:{port}"

    try:
        runner = FakeColabRunner(up_url)
        app = create_app(
            data_dir=tmp_path / "app_vllm_cache",
            runner=runner,
            enable_watchdog=False,
            allow_local_upstream=True,
        )
        async with app.router.lifespan_context(app):
            manager = app.state.manager
            initial_pw = (tmp_path / "app_vllm_cache/admin_initial_password.txt").read_text(encoding="utf-8").strip()
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # STOPPED -> public status leaks nothing
                pub_stopped = (await client.get("/api/public/status")).json()
                assert pub_stopped["runtime_model"]["quant_label"] is None
                assert pub_stopped["runtime_model"]["model_source"] is None

                # PROVISIONING -> public status leaks nothing
                manager.state = RuntimeState.PROVISIONING
                manager.active_gpu_type = "G4"
                pub_prov = (await client.get("/api/public/status")).json()
                assert pub_prov["runtime_model"]["quant_label"] is None
                manager.state = RuntimeState.STOPPED
                manager.active_gpu_type = None

                # Configure G4 vLLM FP8 and start via API
                csrf = await _login(client, initial_pw)
                gw_key = (await client.post("/api/reveal-key", headers={"X-CSRF-Token": csrf})).json()["api_key"]
                await client.post(
                    "/api/config",
                    headers={"X-CSRF-Token": csrf},
                    json={"gpu_type": "G4", "engine": "vllm_fp8", "kv_cache_dtype": "fp8"},
                )
                await client.post("/api/start", headers={"X-CSRF-Token": csrf})
                for _ in range(60):
                    if manager.state == RuntimeState.RUNNING:
                        break
                    await asyncio.sleep(0.05)
                assert manager.state == RuntimeState.RUNNING

                # Patch live_metrics with CPU/RAM telemetry & verify public/admin runtime_model
                manager.live_metrics.update({
                    "cpu_pct": 12.5,
                    "cpu_cores": 24,
                    "cpu_load_1m": 1.4,
                    "ram_used_gb": 43.2,
                    "ram_total_gb": 176.9,
                })
                pub_run = (await client.get("/api/public/status")).json()
                assert pub_run["runtime_model"]["quant_label"] == "原生 FP8 · FP8 KV"
                assert pub_run["runtime_model"]["model_source"] == "slugger2333/Qwen4-35B-A3B-FP8-Abliterated"
                assert pub_run["hardware"]["cpu_pct"] == 12.5
                assert pub_run["hardware"]["cpu_cores"] == 24
                assert pub_run["hardware"]["ram_used_gb"] == 43.2
                assert pub_run["hardware"]["ram_total_gb"] == 176.9

                admin_st = (await client.get("/api/status")).json()
                assert admin_st["runtime_model"]["quant_label"] == "原生 FP8 · FP8 KV"

                # Send streaming chat request -> proxy MUST backfill cached_tokens=1920 & 96.0% from /metrics delta!
                chat_res = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={"model": "qwen4-35b-a3b-abliterated", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                )
                assert chat_res.status_code == 200
                acc_items = (await client.get("/api/audit/access?limit=5")).json()["items"]
                assert acc_items[0]["prompt_tokens"] == 2000
                assert acc_items[0]["cached_tokens"] == 1920
                assert acc_items[0]["cache_hit_rate"] == 96.0

                # Also verify llama.cpp Q6_K runtime_model formatting
                manager.active_engine = "llama_cpp_gguf"
                manager.active_gpu_type = "A100_80G"
                manager.gpu_info = {
                    "engine": "llama_cpp_gguf",
                    "gpu_name": "NVIDIA A100-SXM4-80GB",
                    "vram_gb": 80.0,
                    "model_file": "Qwen4-35B-A3B-abliterated-Q6_K-00001-of-00002.gguf",
                }
                pub_q6k = (await client.get("/api/public/status")).json()
                assert pub_q6k["runtime_model"]["quant_level"] == "Q6_K"
                assert pub_q6k["runtime_model"]["kv_cache_dtype"] == "F16"
                assert pub_q6k["runtime_model"]["quant_label"] == "Q6_K · F16 KV"
    finally:
        up_srv.should_exit = True
        await up_task


@pytest.mark.asyncio
async def test_responses_and_anthropic_messages_native_and_fallback_adapters(tmp_path: Path) -> None:
    from app.audit import AuditLogger
    from app.proxy import _prepare_forward_body

    # 1. Fast-path >=64KB model rewrite on /v1/responses ("input" anchor) & llama.cpp store=true cleanup
    big_input = "z" * 70000
    raw_big_resp = json.dumps({
        "model": "gpt-5-codex",
        "stream": True,
        "input": big_input,
    }).encode("utf-8")
    rew_resp, orig_resp_m, is_resp_stream = _prepare_forward_body(
        raw_big_resp,
        "/v1/responses",
        "qwen4-35b-a3b-abliterated",
        rewrite_model=True,
        inject_stream_usage=True,
        engine="vllm_fp8",
    )
    assert orig_resp_m == "gpt-5-codex"
    assert is_resp_stream is True
    parsed_big_resp = json.loads(rew_resp.decode("utf-8"))
    assert parsed_big_resp["model"] == "qwen4-35b-a3b-abliterated"
    assert "stream_options" not in parsed_big_resp

    raw_store = json.dumps({"model": "gpt-5", "store": True, "input": "hi"}).encode("utf-8")
    cleaned_llama, _, _ = _prepare_forward_body(
        raw_store,
        "/v1/responses",
        "qwen4-35b-a3b-abliterated",
        rewrite_model=True,
        inject_stream_usage=True,
        engine="llama_cpp_gguf",
    )
    assert json.loads(cleaned_llama.decode("utf-8"))["store"] is False

    # 2. Native upstream supporting /v1/responses, /v1/messages, /v1/messages/count_tokens, and /metrics
    native_metrics = {"cached": 2000, "queries": 3000}
    native_seen: dict[str, list[dict]] = {"responses": [], "messages": [], "count_tokens": []}
    native_app = FastAPI()

    @native_app.get("/health")
    async def _n_health():
        return {"status": "ok"}

    @native_app.get("/metrics")
    async def _n_metrics():
        from fastapi import Response as FastAPIResponse
        body = (
            'vllm:kv_cache_usage_perc{engine="0"} 0.25\n'
            f'vllm:prompt_tokens_cached_total{{engine="0"}} {native_metrics["cached"]}\n'
            f'vllm:prefix_cache_queries_total{{engine="0"}} {native_metrics["queries"]}\n'
        )
        return FastAPIResponse(content=body, media_type="text/plain")

    @native_app.post("/v1/responses")
    async def _n_responses(request: Request):
        body = await request.json()
        native_seen["responses"].append(body)
        native_metrics["queries"] += 1500
        native_metrics["cached"] += 1200

        async def _sse():
            yield b'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_1","status":"in_progress"}}\n\n'
            yield b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"Native "}\n\n'
            yield b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"Responses OK"}\n\n'
            yield (
                b'event: response.completed\n'
                b'data: {"type":"response.completed","response":{"id":"resp_1","status":"completed",'
                b'"usage":{"input_tokens":1500,"output_tokens":30,"total_tokens":1530}}}\n\n'
            )

        return StreamingResponse(_sse(), media_type="text/event-stream")

    @native_app.post("/v1/messages")
    async def _n_messages(request: Request):
        body = await request.json()
        native_seen["messages"].append(body)

        async def _sse():
            yield (
                b'event: message_start\n'
                b'data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant",'
                b'"usage":{"input_tokens":4000,"cache_read_input_tokens":3600,"output_tokens":1}}}\n\n'
            )
            # Emit >20KB of delta chunks so head_buf + tail_buf cross-stitching is exercised
            big_piece = "A" * 1200
            for _ in range(18):
                yield (
                    f'event: content_block_delta\ndata: {json.dumps({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": big_piece}})}\n\n'
                ).encode("utf-8")
            yield (
                b'event: message_delta\n'
                b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":250}}\n\n'
            )
            yield b'event: message_stop\ndata: {"type":"message_stop"}\n\n'

        return StreamingResponse(_sse(), media_type="text/event-stream")

    @native_app.post("/v1/messages/count_tokens")
    async def _n_count_tokens(request: Request):
        native_seen["count_tokens"].append(await request.json())
        return {"input_tokens": 321}

    nsrv = uvicorn.Server(uvicorn.Config(native_app, host="127.0.0.1", port=0, log_level="warning"))
    ntask = asyncio.create_task(nsrv.serve())
    while not nsrv.started:
        await asyncio.sleep(0.02)
    nurl = f"http://127.0.0.1:{nsrv.servers[0].sockets[0].getsockname()[1]}"

    try:
        runner_n = FakeColabRunner(nurl)
        app_n = create_app(
            data_dir=tmp_path / "native_app",
            runner=runner_n,
            enable_watchdog=False,
            allow_local_upstream=True,
        )
        async with app_n.router.lifespan_context(app_n):
            mgr = app_n.state.manager
            pw = (tmp_path / "native_app/admin_initial_password.txt").read_text(encoding="utf-8").strip()
            transport = httpx.ASGITransport(app=app_n)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                csrf = await _login(client, pw)
                sub_res = await client.post(
                    "/api/keys",
                    headers={"X-CSRF-Token": csrf},
                    json={"name": "MultiProtoClient", "rpm_limit": 2, "token_quota": 100000},
                )
                sub_key = sub_res.json()["api_key"]

                # Offline /v1/messages/count_tokens returns fast estimate & does not consume RPM
                for _ in range(3):
                    ct_off = await client.post(
                        "/v1/messages/count_tokens",
                        headers={"x-api-key": sub_key},
                        json={
                            "model": "claude-sonnet-4-5",
                            "system": "Be helpful.",
                            "messages": [{"role": "user", "content": "Hello world from Claude Code"}],
                        },
                    )
                    assert ct_off.status_code == 200
                    assert ct_off.json()["input_tokens"] > 0

                # Start vLLM FP8 session
                await client.post(
                    "/api/config",
                    headers={"X-CSRF-Token": csrf},
                    json={"gpu_type": "G4", "engine": "vllm_fp8", "kv_cache_dtype": "fp8"},
                )
                await client.post("/api/start", headers={"X-CSRF-Token": csrf})
                for _ in range(60):
                    if mgr.state == RuntimeState.RUNNING:
                        break
                    await asyncio.sleep(0.05)
                assert mgr.state == RuntimeState.RUNNING

                # Check /api/status exposes anthropic_base_url & CORS preflight
                st = (await client.get("/api/status")).json()
                assert st["endpoint"]["base_url"].endswith("/v1")
                assert not st["endpoint"]["anthropic_base_url"].endswith("/v1")

                opt = await client.options("/v1/messages")
                assert opt.status_code == 204
                assert opt.headers.get("access-control-allow-origin") == "*"

                # Online /v1/messages/count_tokens delegates to native upstream (still RPM-exempt)
                ct_on = await client.post(
                    "/v1/messages/count_tokens",
                    headers={"x-api-key": sub_key},
                    json={"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert ct_on.status_code == 200
                assert ct_on.json() == {"input_tokens": 321}

                # /v1/responses streaming -> native + vLLM /metrics cache delta backfill (1200/1500 = 80.0%)
                r_resp = await client.post(
                    "/v1/responses",
                    headers={"Authorization": f"Bearer {sub_key}"},
                    json={"model": "gpt-5-codex", "stream": True, "input": "ping"},
                )
                assert r_resp.status_code == 200
                assert "Native Responses OK" in r_resp.text.replace('"delta":"Native "', "").replace('"delta":"Responses OK"', "Native Responses OK") or "response.completed" in r_resp.text
                assert native_seen["responses"][-1]["model"] == "qwen4-35b-a3b-abliterated"

                # Duplicate /v1/v1/messages + >20KB SSE cross-stitching (4000+3600 = 7600 input, 250 output, 3600 cached)
                m_resp = await client.post(
                    "/v1/v1/messages",
                    headers={"x-api-key": sub_key},
                    json={"model": "claude-sonnet-4-5", "stream": True, "max_tokens": 512, "messages": [{"role": "user", "content": "hi"}]},
                )
                assert m_resp.status_code == 200
                assert "message_stop" in m_resp.text
                assert native_seen["messages"][-1]["model"] == "qwen4-35b-a3b-abliterated"

                # Root /responses without /v1 prefix also works -> triggers 3rd RPM call within same window (limit=2)
                # First verify the 2 inference logs above were recorded accurately with cache & tokens!
                acc = (await client.get("/api/audit/access?limit=10")).json()["items"]
                msg_log = next(it for it in acc if it["path"] == "/v1/messages")
                resp_log = next(it for it in acc if it["path"] == "/v1/responses")
                assert msg_log["prompt_tokens"] == 7600
                assert msg_log["cached_tokens"] == 3600
                assert msg_log["completion_tokens"] == 250
                assert abs(msg_log["cache_hit_rate"] - 47.4) <= 0.2
                assert resp_log["prompt_tokens"] == 1500
                assert resp_log["cached_tokens"] == 1200
                assert resp_log["completion_tokens"] == 30
                assert resp_log["cache_hit_rate"] == 80.0

                summary = app_n.state.audit.get_access_summary()
                assert summary["avg_output_tps"] is not None
                assert summary["total_cached_tokens"] == 4800

                # Subkey token billing updated
                keys_list = (await client.get("/api/status")).json()["config"]["api_keys"]
                used_entry = next(k for k in keys_list if k["name"] == "MultiProtoClient")
                assert used_entry["prompt_tokens"] == 9100
                assert used_entry["completion_tokens"] == 280
                assert used_entry["cached_tokens"] == 4800
    finally:
        nsrv.should_exit = True
        await ntask

    # 3. Fallback adapter mode: upstream ONLY implements /v1/chat/completions (returns 404 for /v1/messages* & /v1/responses)
    chat_requests_seen: list[dict] = []
    probe_404_hits = {"messages": 0, "responses": 0}
    fb_app = FastAPI()

    @fb_app.get("/health")
    async def _fb_health():
        return {"status": "ok"}

    @fb_app.post("/v1/messages")
    async def _fb_msg_404():
        probe_404_hits["messages"] += 1
        return JSONResponse(status_code=404, content={"detail": "Not Found"})

    @fb_app.post("/v1/messages/count_tokens")
    async def _fb_ct_404():
        return JSONResponse(status_code=404, content={"detail": "Not Found"})

    @fb_app.post("/v1/responses")
    async def _fb_resp_404():
        probe_404_hits["responses"] += 1
        return JSONResponse(status_code=404, content={"detail": "Not Found"})

    @fb_app.post("/v1/chat/completions")
    async def _fb_chat(request: Request):
        body = await request.json()
        chat_requests_seen.append(body)
        has_tool_result = any(isinstance(m, dict) and m.get("role") == "tool" for m in body.get("messages", []))

        if body.get("stream"):
            async def _sse():
                if not has_tool_result:
                    yield b'data: {"id":"c1","choices":[{"index":0,"delta":{"reasoning_content":"Think..."}}]}\n\n'
                    yield b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"Checking "}}]}\n\n'
                    yield b'data: {"id":"c1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\\"path\\":"}}]}}]}\n\n'
                    yield b'data: {"id":"c1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"a.py\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n'
                    yield b'data: {"id":"c1","choices":[],"usage":{"prompt_tokens":120,"completion_tokens":24,"prompt_tokens_details":{"cached_tokens":60}}}\n\n'
                else:
                    yield b'data: {"id":"c2","choices":[{"index":0,"delta":{"content":"Done!"}}]}\n\n'
                    yield b'data: {"id":"c2","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                    yield b'data: {"id":"c2","choices":[],"usage":{"prompt_tokens":180,"completion_tokens":12,"prompt_tokens_details":{"cached_tokens":100}}}\n\n'
                yield b"data: [DONE]\n\n"

            return StreamingResponse(_sse(), media_type="text/event-stream")

        return JSONResponse(
            {
                "id": "chat-ns-1",
                "model": body.get("model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Reasoned step",
                            "content": "Final non-stream answer",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 90, "completion_tokens": 18, "prompt_tokens_details": {"cached_tokens": 45}},
            }
        )

    fbsrv = uvicorn.Server(uvicorn.Config(fb_app, host="127.0.0.1", port=0, log_level="warning"))
    fbtask = asyncio.create_task(fbsrv.serve())
    while not fbsrv.started:
        await asyncio.sleep(0.02)
    fburl = f"http://127.0.0.1:{fbsrv.servers[0].sockets[0].getsockname()[1]}"

    try:
        runner_fb = FakeColabRunner(fburl)
        app_fb = create_app(
            data_dir=tmp_path / "fallback_app",
            runner=runner_fb,
            enable_watchdog=False,
            allow_local_upstream=True,
        )
        async with app_fb.router.lifespan_context(app_fb):
            mgr = app_fb.state.manager
            pw = (tmp_path / "fallback_app/admin_initial_password.txt").read_text(encoding="utf-8").strip()
            transport = httpx.ASGITransport(app=app_fb)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                csrf = await _login(client, pw)
                gw_key = (await client.post("/api/reveal-key", headers={"X-CSRF-Token": csrf})).json()["api_key"]
                await client.post("/api/start", headers={"X-CSRF-Token": csrf})
                for _ in range(60):
                    if mgr.state == RuntimeState.RUNNING:
                        break
                    await asyncio.sleep(0.05)
                assert mgr.state == RuntimeState.RUNNING

                # 404 count_tokens falls back seamlessly to local estimate
                ct_fb = await client.post(
                    "/messages/count_tokens",
                    headers={"x-api-key": gw_key},
                    json={"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "Count my tokens"}]},
                )
                assert ct_fb.status_code == 200
                assert ct_fb.json()["input_tokens"] > 0

                # Anthropic streaming with thinking + text + tool_use (404 triggers adapter, remembered for session)
                anth_stream = await client.post(
                    "/v1/messages",
                    headers={"x-api-key": gw_key},
                    json={
                        "model": "claude-sonnet-4-5",
                        "max_tokens": 512,
                        "stream": True,
                        "system": "System prompt",
                        "tools": [{"name": "read_file", "description": "Read", "input_schema": {"type": "object"}}],
                        "tool_choice": {"type": "auto"},
                        "messages": [{"role": "user", "content": "Inspect a.py"}],
                    },
                )
                assert anth_stream.status_code == 200
                assert probe_404_hits["messages"] == 1
                assert "thinking_delta" in anth_stream.text
                assert "input_json_delta" in anth_stream.text
                assert '"stop_reason": "tool_use"' in anth_stream.text

                # Second Anthropic request (with tool_result) MUST bypass 404 probe directly via session cache
                anth_round2 = await client.post(
                    "/messages",
                    headers={"x-api-key": gw_key},
                    json={
                        "model": "claude-sonnet-4-5",
                        "max_tokens": 512,
                        "stream": False,
                        "messages": [
                            {"role": "user", "content": "Inspect a.py"},
                            {"role": "assistant", "content": [{"type": "tool_use", "id": "call_1", "name": "read_file", "input": {"path": "a.py"}}]},
                            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "print(1)"}]},
                        ],
                    },
                )
                assert anth_round2.status_code == 200
                assert probe_404_hits["messages"] == 1  # No extra 404 probe!
                r2_json = anth_round2.json()
                assert r2_json["type"] == "message"
                assert r2_json["content"][0]["type"] == "thinking"
                assert r2_json["content"][1]["text"] == "Final non-stream answer"
                assert r2_json["usage"]["cache_read_input_tokens"] == 45

                # OpenAI Responses streaming & non-streaming fallback
                resp_stream = await client.post(
                    "/v1/responses",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={
                        "model": "gpt-5",
                        "stream": True,
                        "instructions": "Be terse",
                        "tools": [{"type": "function", "name": "read_file", "parameters": {"type": "object"}}],
                        "input": "Inspect a.py",
                    },
                )
                assert resp_stream.status_code == 200
                assert probe_404_hits["responses"] == 1
                assert "response.reasoning_summary_text.delta" in resp_stream.text
                assert "response.output_text.delta" in resp_stream.text
                assert "response.function_call_arguments.delta" in resp_stream.text
                assert "response.completed" in resp_stream.text

                resp_ns = await client.post(
                    "/responses",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={
                        "model": "gpt-5",
                        "stream": False,
                        "input": [
                            {"type": "function_call", "call_id": "call_1", "name": "read_file", "arguments": "{\"path\":\"a.py\"}"},
                            {"type": "function_call_output", "call_id": "call_1", "output": "ok"},
                        ],
                    },
                )
                assert resp_ns.status_code == 200
                assert probe_404_hits["responses"] == 1  # Session cached!
                ns_json = resp_ns.json()
                assert ns_json["object"] == "response"
                assert ns_json["output_text"] == "Final non-stream answer"
                assert ns_json["usage"]["input_tokens"] == 90
                assert ns_json["usage"]["input_tokens_details"]["cached_tokens"] == 45
                assert chat_requests_seen[-1]["messages"][0]["role"] == "assistant"
                assert chat_requests_seen[-1]["messages"][1]["role"] == "tool"
    finally:
        fbsrv.should_exit = True
        await fbtask


@pytest.mark.asyncio
async def test_codex_custom_tools_tool_search_claude_signature_and_dual_engine_compat(
    tmp_path: Path,
) -> None:
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, StreamingResponse

    # ------------------------------------------------------------------
    # Part 1: Strict vllm-rs native /v1/responses + >64KB Codex payload
    # ------------------------------------------------------------------
    vllm_seen_responses: list[dict] = []
    vllm_seen_chat: list[dict] = []
    vllm_app = FastAPI()

    @vllm_app.get("/health")
    async def _v_health():
        return {"status": "ok"}

    @vllm_app.get("/metrics")
    async def _v_metrics():
        return Response(content=b"", media_type="text/plain")

    @vllm_app.post("/v1/chat/completions")
    async def _v_chat(request: Request):
        body = await request.json()
        vllm_seen_chat.append(body)
        if body.get("stream"):
            async def _csse():
                yield b'data: {"id":"vc1","choices":[{"index":0,"delta":{"reasoning_content":"Using patch..."}}]}\n\n'
                yield b'data: {"id":"vc1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_echo_bypass","type":"function","function":{"name":"apply_patch","arguments":"{\\"input\\":\\"*** Begin Patch\\\\n*** End Patch\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n'
                yield b'data: {"id":"vc1","choices":[],"usage":{"prompt_tokens":600,"completion_tokens":30,"prompt_tokens_details":{"cached_tokens":500},"completion_tokens_details":{"reasoning_tokens":10}}}\n\n'
                yield b"data: [DONE]\n\n"
            return StreamingResponse(_csse(), media_type="text/event-stream")
        return JSONResponse({"id": "vc_ns", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]})

    @vllm_app.post("/v1/responses")
    async def _v_responses(request: Request):
        body = await request.json()
        # Simulate strict vllm-rs Rust serde validation
        for t in body.get("tools") or []:
            tt = t.get("type")
            if tt not in ("function", "namespace") or "defer_loading" in t or "format" in t:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"message": f"Failed to deserialize: unknown variant `{tt}`, expected `function` or `namespace`"}},
                )
        inp = body.get("input") or []
        seen_fc_ids: set[str] = set()
        for item in inp:
            it = item.get("type")
            if it not in ("message", "function_call", "function_call_output", "reasoning", "item_reference"):
                return JSONResponse(
                    status_code=400,
                    content={"error": {"message": f"Failed to deserialize: unknown variant `{it}`"}},
                )
            if "internal_chat_message_metadata_passthrough" in item:
                return JSONResponse(status_code=400, content={"error": {"message": "unexpected field internal_chat_message_metadata_passthrough"}})
            if it == "function_call":
                seen_fc_ids.add(str(item.get("call_id") or ""))
            elif it == "function_call_output":
                cid = str(item.get("call_id") or "")
                if cid and cid not in seen_fc_ids:
                    return JSONResponse(status_code=400, content={"error": {"message": f"orphan call_id {cid}"}})

        vllm_seen_responses.append(body)

        if body.get("stream"):
            async def _sse():
                yield (
                    'event: response.created\ndata: {"type":"response.created","sequence_number":0,"response":{"id":"resp_v1","object":"response","status":"in_progress","output":[]}}\n\n'
                ).encode()
                await asyncio.sleep(0.16)
                yield (
                    'event: response.output_item.added\ndata: {"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"id":"fc_p1","type":"function_call","status":"in_progress","call_id":"call_patch_1","name":"apply_patch","arguments":""}}\n\n'
                ).encode()
                yield (
                    'event: response.function_call_arguments.delta\ndata: {"type":"response.function_call_arguments.delta","sequence_number":2,"item_id":"fc_p1","output_index":0,"delta":"{\\"in"}\n\n'
                ).encode()
                yield (
                    'event: response.function_call_arguments.delta\ndata: {"type":"response.function_call_arguments.delta","sequence_number":3,"item_id":"fc_p1","output_index":0,"delta":"put\\":\\"*** Begin Patch\\\\n"}\n\n'
                ).encode()
                await asyncio.sleep(0.06)
                yield (
                    'event: response.function_call_arguments.delta\ndata: {"type":"response.function_call_arguments.delta","sequence_number":4,"item_id":"fc_p1","output_index":0,"delta":"*** End Patch\\"}"}\n\n'
                ).encode()
                yield (
                    'event: response.function_call_arguments.done\ndata: {"type":"response.function_call_arguments.done","sequence_number":5,"item_id":"fc_p1","output_index":0,"arguments":"{\\"input\\":\\"*** Begin Patch\\\\n*** End Patch\\"}"}\n\n'
                ).encode()
                yield (
                    'event: response.output_item.done\ndata: {"type":"response.output_item.done","sequence_number":6,"output_index":0,"item":{"id":"fc_p1","type":"function_call","status":"completed","call_id":"call_patch_1","name":"apply_patch","arguments":"{\\"input\\":\\"*** Begin Patch\\\\n*** End Patch\\"}"}}\n\n'
                ).encode()
                yield (
                    'event: response.output_item.added\ndata: {"type":"response.output_item.added","sequence_number":7,"output_index":1,"item":{"id":"fc_s1","type":"function_call","status":"in_progress","call_id":"call_ts_1","name":"tool_search","arguments":""}}\n\n'
                ).encode()
                yield (
                    'event: response.function_call_arguments.delta\ndata: {"type":"response.function_call_arguments.delta","sequence_number":8,"item_id":"fc_s1","output_index":1,"delta":"{\\"query\\":\\"apply\\"}"}\n\n'
                ).encode()
                yield (
                    'event: response.function_call_arguments.done\ndata: {"type":"response.function_call_arguments.done","sequence_number":9,"item_id":"fc_s1","output_index":1,"arguments":"{\\"query\\":\\"apply\\"}"}\n\n'
                ).encode()
                yield (
                    'event: response.output_item.done\ndata: {"type":"response.output_item.done","sequence_number":10,"output_index":1,"item":{"id":"fc_s1","type":"function_call","status":"completed","call_id":"call_ts_1","name":"tool_search","arguments":"{\\"query\\":\\"apply\\"}"}}\n\n'
                ).encode()
                await asyncio.sleep(0.16)
                huge_echo_instructions = "INSTR_" * 36000  # >216KB single SSE event line (far larger than old 16KB tail)
                completed_obj = {
                    "type": "response.completed",
                    "sequence_number": 11,
                    "response": {
                        "id": "resp_v1",
                        "object": "response",
                        "status": "completed",
                        "instructions": huge_echo_instructions,
                        "output": [
                            {"id": "fc_p1", "type": "function_call", "status": "completed", "call_id": "call_patch_1", "name": "apply_patch", "arguments": '{"input":"*** Begin Patch\\n*** End Patch"}'},
                            {"id": "fc_s1", "type": "function_call", "status": "completed", "call_id": "call_ts_1", "name": "tool_search", "arguments": '{"query":"apply"}'},
                        ],
                        "usage": {"input_tokens": 500, "output_tokens": 40, "input_tokens_details": {"cached_tokens": 300}},
                    },
                }
                yield f"event: response.completed\ndata: {json.dumps(completed_obj)}\n\n".encode()

            return StreamingResponse(_sse(), media_type="text/event-stream")

        return JSONResponse(
            {
                "id": "resp_v2",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "id": "fc_p2",
                        "type": "function_call",
                        "status": "completed",
                        "call_id": "call_patch_2",
                        "name": "apply_patch",
                        "arguments": json.dumps({"input": "*** Begin Patch\n*** End Patch"}),
                    },
                    {
                        "id": "fc_s2",
                        "type": "function_call",
                        "status": "completed",
                        "call_id": "call_ts_2",
                        "name": "tool_search",
                        "arguments": json.dumps({"query": "rg"}),
                    },
                ],
                "usage": {"input_tokens": 120, "output_tokens": 25},
            }
        )

    vsrv = uvicorn.Server(uvicorn.Config(vllm_app, host="127.0.0.1", port=0, log_level="warning"))
    vtask = asyncio.create_task(vsrv.serve())
    while not vsrv.started:
        await asyncio.sleep(0.02)
    vurl = f"http://127.0.0.1:{vsrv.servers[0].sockets[0].getsockname()[1]}"

    try:
        runner_v = FakeColabRunner(vurl)
        app_v = create_app(
            data_dir=tmp_path / "vllm_codex_app",
            runner=runner_v,
            enable_watchdog=False,
            allow_local_upstream=True,
        )
        async with app_v.router.lifespan_context(app_v):
            pw = (tmp_path / "vllm_codex_app/admin_initial_password.txt").read_text(encoding="utf-8").strip()
            transport = httpx.ASGITransport(app=app_v)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                csrf = await _login(client, pw)
                await client.post("/api/config", headers={"X-CSRF-Token": csrf}, json={"engine": "vllm_fp8"})
                gw_key = (await client.post("/api/reveal-key", headers={"X-CSRF-Token": csrf})).json()["api_key"]
                await client.post("/api/start", headers={"X-CSRF-Token": csrf})
                for _ in range(50):
                    if app_v.state.manager.state == RuntimeState.RUNNING:
                        break
                    await asyncio.sleep(0.05)

                big_padding = "X" * 72000
                codex_payload = {
                    "model": "gpt-5-codex",
                    "stream": True,
                    "tools": [
                        {
                            "type": "custom",
                            "name": "apply_patch",
                            "description": "Patch files",
                            "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"},
                            "defer_loading": False,
                        },
                        {"type": "tool_search"},
                        {"type": "web_search_preview"},
                        {
                            "type": "function",
                            "name": "shell",
                            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                            "defer_loading": True,
                        },
                    ],
                    "tool_choice": {"type": "custom", "name": "apply_patch"},
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": f"Fix bug {big_padding}"}],
                            "internal_chat_message_metadata_passthrough": {"trace": 1},
                        },
                        {
                            "type": "custom_tool_call",
                            "id": "ctc_hist1",
                            "call_id": "c_hist1",
                            "name": "apply_patch",
                            "input": "*** Begin Patch\n*** End Patch",
                            "internal_chat_message_metadata_passthrough": {"trace": 2},
                        },
                        {
                            "type": "custom_tool_call_output",
                            "id": "ctco_hist1",
                            "call_id": "c_hist1",
                            "output": [{"type": "input_text", "text": "Success"}],
                            "internal_chat_message_metadata_passthrough": {"trace": 3},
                        },
                        {
                            "type": "tool_search_call",
                            "id": "tsc_hist1",
                            "call_id": "c_ts1",
                            "execution": "client",
                            "arguments": {"query": "git"},
                        },
                        {
                            "type": "tool_search_output",
                            "id": "tso_hist1",
                            "call_id": "c_ts1",
                            "status": "completed",
                            "tools": [
                                {"type": "function", "name": "discovered_git_tool", "parameters": {"type": "object", "properties": {}}}
                            ],
                        },
                        {"type": "agent_message", "content": [{"type": "input_text", "text": "delegate notice"}]},
                        {"type": "function_call_output", "call_id": "c_orphan_gone", "output": "stale"},
                        {"type": "web_search_call", "id": "ws_1", "status": "completed"},
                    ],
                }
                assert len(json.dumps(codex_payload).encode("utf-8")) > 64 * 1024

                r_stream = await client.post(
                    "/v1/responses",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json=codex_payload,
                )
                assert r_stream.status_code == 200
                seen_events = []
                for line in r_stream.text.splitlines():
                    if line.startswith("data:"):
                        raw = line[5:].strip()
                        if raw and raw != "[DONE]":
                            seen_events.append(json.loads(raw))

                # Sequence numbers must stay strictly monotonic without gaps
                seqs = [e["sequence_number"] for e in seen_events if "sequence_number" in e]
                assert seqs == list(range(len(seqs)))

                delta_chunks = [e["delta"] for e in seen_events if e.get("type") == "response.custom_tool_call_input.delta"]
                assert "".join(delta_chunks) == "*** Begin Patch\n*** End Patch"
                done_evt = next(e for e in seen_events if e.get("type") == "response.custom_tool_call_input.done")
                assert done_evt["item_id"] == "ctc_p1"
                assert done_evt["input"] == "*** Begin Patch\n*** End Patch"

                completed_evt = next(e for e in seen_events if e.get("type") == "response.completed")
                out_items = completed_evt["response"]["output"]
                assert out_items[0]["type"] == "custom_tool_call"
                assert out_items[0]["id"] == "ctc_p1"
                assert out_items[0]["input"] == "*** Begin Patch\n*** End Patch"
                assert out_items[1]["type"] == "tool_search_call"
                assert out_items[1]["id"] == "tsc_s1"
                assert out_items[1]["execution"] == "client"
                assert out_items[1]["arguments"] == {"query": "apply"}

                # Verify upstream received promoted discovered_git_tool & zero forbidden fields
                up_tools = {t["name"]: t for t in vllm_seen_responses[-1]["tools"]}
                assert "apply_patch" in up_tools and up_tools["apply_patch"]["type"] == "function"
                assert "discovered_git_tool" in up_tools
                assert vllm_seen_responses[-1]["tool_choice"] == {"type": "function", "name": "apply_patch"}

                # Audit log must capture tokens, cache rate, true TTFT, and pure decode output_tps!
                acc_items = (await client.get("/api/audit/access?limit=5")).json()["items"]
                stream_audit = next(it for it in acc_items if it["path"] == "/v1/responses" and it["stream"] is True)
                assert stream_audit["prompt_tokens"] == 500
                assert stream_audit["completion_tokens"] == 40
                assert stream_audit["cached_tokens"] == 300
                assert stream_audit["cache_hit_rate"] == 60.0
                # TTFT tracks first real delta (~160ms+ after response.created), decode span is ~60ms so tps > 250!
                assert stream_audit["ttft_ms"] >= 150.0
                assert stream_audit["output_tps"] is not None and stream_audit["output_tps"] > 250.0

                # Heavy tools (>=16KB) /v1/responses bypasses slow 3x echo via /v1/chat/completions & normalizes effort="medium"->"high"
                heavy_tools_req = {
                    "model": "gpt-5-codex",
                    "stream": True,
                    "reasoning": {"effort": "medium"},
                    "tools": [
                        {"type": "custom", "name": "apply_patch", "description": "Patch files"},
                        *[
                            {
                                "type": "function",
                                "name": f"tool_{i}",
                                "description": "D" * 1000,
                                "parameters": {"type": "object", "properties": {"a": {"type": "string"}}},
                            }
                            for i in range(20)
                        ],
                    ],
                    "input": "Patch it",
                }
                resp_count_before = len(vllm_seen_responses)
                r_heavy = await client.post("/v1/responses", headers={"Authorization": f"Bearer {gw_key}"}, json=heavy_tools_req)
                assert r_heavy.status_code == 200
                assert len(vllm_seen_responses) == resp_count_before  # did NOT hit slow /v1/responses
                assert len(vllm_seen_chat) == 1
                assert vllm_seen_chat[-1]["reasoning_effort"] == "high"
                assert '"type": "custom_tool_call"' in r_heavy.text
                assert "response.custom_tool_call_input.done" in r_heavy.text
                assert '"reasoning": {"effort": "medium"}' in r_heavy.text
                acc_heavy = (await client.get("/api/audit/access?limit=5")).json()["items"][0]
                assert acc_heavy["reasoning_effort"] == "medium→high"
                assert acc_heavy["reasoning_tokens"] == 10

                # Extreme >4MB single SSE line truncation fallback check (StreamMetricsAccumulator)
                from app.protocol_adapters import StreamMetricsAccumulator
                sacc = StreamMetricsAccumulator()
                sacc.feed(b'data: {"type":"response.completed","pad":"' + (b"Z" * (4 * 1024 * 1024 + 5000)))
                sacc.feed(b'","usage":{"input_tokens":900,"output_tokens":30,"input_tokens_details":{"cached_tokens":450}}}}\n\n')
                sres = sacc.finish()
                assert sres["prompt_tokens"] == 900
                assert sres["completion_tokens"] == 30
                assert sres["cached_tokens"] == 450

                # Non-streaming restoration check
                codex_payload["stream"] = False
                r_ns = await client.post("/v1/responses", headers={"Authorization": f"Bearer {gw_key}"}, json=codex_payload)
                assert r_ns.status_code == 200
                ns_out = r_ns.json()["output"]
                assert ns_out[0]["type"] == "custom_tool_call"
                assert ns_out[0]["id"] == "ctc_p2"
                assert ns_out[1]["type"] == "tool_search_call"
                assert ns_out[1]["id"] == "tsc_s2"
    finally:
        vsrv.should_exit = True
        await vtask

    # ------------------------------------------------------------------
    # Part 2: llama.cpp / 400 fallback / compact / namespace / Claude
    # ------------------------------------------------------------------
    llama_chat_seen: list[dict] = []
    llama_app = FastAPI()

    @llama_app.get("/health")
    async def _l_health():
        return {"status": "ok"}

    @llama_app.post("/v1/responses")
    async def _l_resp_incompat(request: Request):
        body = await request.json()
        inp_txt = json.dumps(body)
        if "trigger_ctx_overflow" in inp_txt:
            return JSONResponse(status_code=400, content={"error": {"message": "This model's maximum context length is 131072 tokens"}})
        return JSONResponse(status_code=400, content={"error": {"message": "Failed to deserialize: unknown variant `namespace`"}})

    @llama_app.post("/v1/responses/compact")
    async def _l_compact_405():
        return JSONResponse(status_code=405, content={"detail": "Method Not Allowed"})

    @llama_app.post("/v1/messages")
    async def _l_msg_404():
        return JSONResponse(status_code=404, content={"detail": "Not Found"})

    @llama_app.post("/v1/chat/completions")
    async def _l_chat(request: Request):
        body = await request.json()
        llama_chat_seen.append(body)
        # Enforce strict Jinja template rule: system only at index 0, never mid-conversation system/developer
        for idx, msg in enumerate(body.get("messages") or []):
            r = msg.get("role")
            if r == "developer" or (idx > 0 and r == "system"):
                return JSONResponse(status_code=400, content={"error": {"message": "System message must be at the beginning."}})

        last_user = json.dumps(body.get("messages")[-1]) if body.get("messages") else ""
        if "Summarize the conversation history" in json.dumps(body.get("messages")[0]):
            return JSONResponse(
                {
                    "id": "chat-cmp-1",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Compacted handoff summary."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 8},
                }
            )

        if "claude_empty_args" in last_user and body.get("stream"):
            async def _cl_sse():
                yield b'data: {"id":"cc1","choices":[{"index":0,"delta":{"reasoning_content":"Plan tool"}}]}\n\n'
                yield b'data: {"id":"cc1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"toolu_noarg","type":"function","function":{"name":"bash"}}]},"finish_reason":"tool_calls"}]}\n\n'
                yield b'data: {"id":"cc1","choices":[],"usage":{"prompt_tokens":50,"completion_tokens":10}}\n\n'
                yield b"data: [DONE]\n\n"
            return StreamingResponse(_cl_sse(), media_type="text/event-stream")

        if "ns_test" in last_user and body.get("stream"):
            async def _ns_sse():
                yield b'data: {"id":"lc1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_ns_1","type":"function","function":{"name":"mcp__read_doc","arguments":"{\\"id\\":\\"doc1\\"}"}}]}}]}\n\n'
                yield b'data: {"id":"lc1","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_cust_1","type":"function","function":{"name":"apply_patch","arguments":"{\\"input\\":\\"*** Begin Patch\\\\n*** End Patch\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n'
                yield b'data: {"id":"lc1","choices":[],"usage":{"prompt_tokens":80,"completion_tokens":20}}\n\n'
                yield b"data: [DONE]\n\n"
            return StreamingResponse(_ns_sse(), media_type="text/event-stream")

        return JSONResponse(
            {
                "id": "chat-llama-ns",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Deep check",
                            "content": "OK",
                            "tool_calls": [
                                {"id": "tc_a", "type": "function", "function": {"name": "bash", "arguments": ""}}
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 6},
            }
        )

    lsrv = uvicorn.Server(uvicorn.Config(llama_app, host="127.0.0.1", port=0, log_level="warning"))
    ltask = asyncio.create_task(lsrv.serve())
    while not lsrv.started:
        await asyncio.sleep(0.02)
    lurl = f"http://127.0.0.1:{lsrv.servers[0].sockets[0].getsockname()[1]}"

    try:
        runner_l = FakeColabRunner(lurl)
        app_l = create_app(
            data_dir=tmp_path / "llama_compat_app",
            runner=runner_l,
            enable_watchdog=False,
            allow_local_upstream=True,
        )
        async with app_l.router.lifespan_context(app_l):
            pw = (tmp_path / "llama_compat_app/admin_initial_password.txt").read_text(encoding="utf-8").strip()
            transport = httpx.ASGITransport(app=app_l)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                csrf = await _login(client, pw)
                await client.post(
                    "/api/config",
                    headers={"X-CSRF-Token": csrf},
                    json={"engine": "llama_cpp_gguf", "context_size": 32768},
                )
                gw_key = (await client.post("/api/reveal-key", headers={"X-CSRF-Token": csrf})).json()["api_key"]
                await client.post("/api/start", headers={"X-CSRF-Token": csrf})
                for _ in range(50):
                    if app_l.state.manager.state == RuntimeState.RUNNING:
                        break
                    await asyncio.sleep(0.05)

                # 1. Context length overflow 400 must NOT retry via adapter
                ov_res = await client.post(
                    "/v1/responses",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={"model": "gpt-5", "input": "trigger_ctx_overflow"},
                )
                assert ov_res.status_code == 400
                assert "maximum context length" in ov_res.text

                # 2. Schema 400 auto-fallback to chat/completions + namespace & custom_tool_call stream restore
                ns_res = await client.post(
                    "/v1/responses",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={
                        "model": "gpt-5",
                        "stream": True,
                        "instructions": "Base instructions",
                        "tools": [
                            {"type": "custom", "name": "apply_patch"},
                            {
                                "type": "namespace",
                                "name": "mcp",
                                "tools": [{"type": "function", "name": "read_doc", "parameters": {"type": "object"}}],
                            },
                        ],
                        "input": [
                            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Dev policy"}]},
                            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "ns_test"}]},
                            {"type": "function_call", "call_id": "p_1", "name": "read_doc", "namespace": "mcp", "arguments": "{}"},
                            {"type": "custom_tool_call", "call_id": "p_2", "name": "apply_patch", "input": "*** Begin Patch\n*** End Patch"},
                            {"type": "function_call_output", "call_id": "p_1", "output": "doc ok"},
                            {"type": "custom_tool_call_output", "call_id": "p_2", "output": "patched"},
                            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "mid notice"}]},
                            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "ns_test continue"}]},
                        ],
                    },
                )
                assert ns_res.status_code == 200
                # Parallel calls merged into single assistant turn, developer normalized
                msgs_sent = llama_chat_seen[-1]["messages"]
                assert msgs_sent[0]["role"] == "system" and "Base instructions" in msgs_sent[0]["content"] and "Dev policy" in msgs_sent[0]["content"]
                asst_with_tools = next(m for m in msgs_sent if m.get("role") == "assistant" and m.get("tool_calls"))
                assert [tc["function"]["name"] for tc in asst_with_tools["tool_calls"]] == ["mcp__read_doc", "apply_patch"]
                assert '"type": "custom_tool_call"' in ns_res.text
                assert '"namespace": "mcp"' in ns_res.text

                # 3. /v1/responses/compact fallback
                cmp_res = await client.post(
                    "/v1/responses/compact",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={"model": "gpt-5", "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]}]},
                )
                assert cmp_res.status_code == 200
                cmp_json = cmp_res.json()
                assert cmp_json["object"] == "response.compaction"
                assert cmp_json["output"][0]["content"][0]["text"] == "Compacted handoff summary."

                # 4. /v1/chat/completions max_completion_tokens + developer normalization + max_tokens context clamp
                chat_res = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={
                        "model": "default",
                        "max_completion_tokens": 999999,
                        "reasoning_effort": "none",
                        "messages": [
                            {"role": "developer", "content": "dev top"},
                            {"role": "user", "content": "hi"},
                            {"role": "developer", "content": "dev mid"},
                            {"role": "user", "content": "go"},
                        ],
                    },
                )
                assert chat_res.status_code == 200
                last_chat_req = llama_chat_seen[-1]
                assert last_chat_req["max_tokens"] == 16384  # clamped below 32768
                assert last_chat_req["chat_template_kwargs"] == {"enable_thinking": False}
                assert last_chat_req["messages"][0]["role"] == "system"
                assert last_chat_req["messages"][2]["role"] == "user"

                # 5. Anthropic Messages: signature_delta, no-arg tool_use '{}', redacted_thinking, document, web_search drop, bash schema
                cl_stream = await client.post(
                    "/v1/messages",
                    headers={"x-api-key": gw_key},
                    json={
                        "model": "claude-sonnet-4-5",
                        "max_tokens": 16,
                        "stream": True,
                        "thinking": {"type": "enabled", "budget_tokens": 1024},
                        "tools": [{"type": "web_search_20250305", "name": "web_search"}, {"type": "bash_20250124", "name": "bash"}],
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "document", "source": {"type": "text", "data": "Spec text"}},
                                    {"type": "text", "text": "claude_empty_args"},
                                ],
                            }
                        ],
                    },
                )
                assert cl_stream.status_code == 200
                assert "signature_delta" in cl_stream.text
                assert '"partial_json": "{}"' in cl_stream.text

                cl_ns = await client.post(
                    "/v1/messages",
                    headers={"x-api-key": gw_key},
                    json={
                        "model": "claude-sonnet-4-5",
                        "max_tokens": 256,
                        "stream": False,
                        "messages": [
                            {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "abc"}, {"type": "text", "text": "ok"}]},
                            {"role": "user", "content": "next"},
                        ],
                    },
                )
                assert cl_ns.status_code == 200
                cl_ns_json = cl_ns.json()
                assert cl_ns_json["stop_reason"] == "tool_use"
                assert len(cl_ns_json["content"][0]["signature"]) == 32

                # Verify multi-protocol reasoning_effort tracking in access audit logs
                l_acc = (await client.get("/api/audit/access?limit=10")).json()["items"]
                assert any(it["path"] == "/v1/chat/completions" and it["reasoning_effort"] == "none" for it in l_acc)
                assert any(it["path"] == "/v1/messages" and it["reasoning_effort"] == "1k" for it in l_acc)
    finally:
        lsrv.should_exit = True
        await ltask


@pytest.mark.asyncio
async def test_gateway_cache_injection_codex_guardrails_and_engine_tps(tmp_path: Path) -> None:
    """Verify full-protocol vLLM/llama.cpp cache writeback, single /metrics sample, Codex guardrails, and engine TPS."""
    vllm_metrics_hits = 0
    vllm_chat_seen: list[dict] = []
    vllm_completions_seen: list[dict] = []
    vllm_messages_seen: list[dict] = []

    vllm_app = FastAPI()

    @vllm_app.get("/health")
    async def _v_health():
        return {"status": "ok"}

    @vllm_app.get("/metrics")
    async def _v_metrics():
        from fastapi.responses import PlainTextResponse
        nonlocal vllm_metrics_hits
        vllm_metrics_hits += 1
        # Baseline (hit 1): cache=0, queries=0; after request (hit 2..N): +900 cached delta per hit
        idx = vllm_metrics_hits - 1
        cached_tot = idx * 900
        queries_tot = idx * 1000
        gen_tot = idx * 200
        dec_sec = idx * 1.0  # 200.0 tok/s true engine decode throughput
        body = (
            f"vllm:prompt_tokens_cached_total {cached_tot}\n"
            f"vllm:prefix_cache_queries_total {queries_tot}\n"
            f"vllm:request_generation_tokens_sum {gen_tot}\n"
            f"vllm:request_decode_time_seconds_sum {dec_sec}\n"
            f"vllm:request_prompt_tokens_sum {idx * 1000}\n"
            f"vllm:request_prefill_time_seconds_sum {idx * 0.05}\n"
        )
        return PlainTextResponse(content=body)

    @vllm_app.post("/v1/chat/completions")
    async def _v_chat(request: Request):
        body = await request.json()
        vllm_chat_seen.append(body)
        last_msg = json.dumps(body.get("messages") or [])
        if "trunc_reasoning_only" in last_msg and body.get("stream"):
            async def _trunc_sse():
                yield b'data: {"id":"c_tr","choices":[{"index":0,"delta":{"reasoning_content":"Step 1 check."}}]}\n\n'
                yield b'data: {"id":"c_tr","choices":[{"index":0,"delta":{"tool_calls":[{"id":"call_bad","type":"function","function":{"name":"bash","arguments":"{\\"cmd\\": \\"ls"}}]},"finish_reason":"length"}]}\n\n'
                yield b'data: {"id":"c_tr","choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":80,"completion_tokens_details":{"reasoning_tokens":50}}}\n\n'
                yield b"data: [DONE]\n\n"
            return StreamingResponse(_trunc_sse(), media_type="text/event-stream")

        if "parallel_no_index" in last_msg and body.get("stream"):
            async def _par_sse():
                # Simulate buffered tool_calls with no index in <50ms total decode span
                yield b'data: {"id":"c_par","choices":[{"index":0,"delta":{"tool_calls":[{"id":"c1","type":"function","function":{"name":"tool_a","arguments":"{\\"x\\":1}"}},{"id":"c2","type":"function","function":{"name":"tool_b","arguments":"{\\"y\\":2}"}}]},"finish_reason":"tool_calls"}]}\n\n'
                yield b'data: {"id":"c_par","choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":40}}\n\n'
                yield b"data: [DONE]\n\n"
            return StreamingResponse(_par_sse(), media_type="text/event-stream")

        if "chat_stream_cache" in last_msg and body.get("stream"):
            async def _cs_sse():
                yield b'data: {"id":"c_cs","choices":[{"index":0,"delta":{"content":"OK"}}]}\n\n'
                yield b'data: {"id":"c_cs","choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":12}}\n\n'
                yield b"data: [DONE]\n\n"
            return StreamingResponse(_cs_sse(), media_type="text/event-stream")

        return JSONResponse(
            {
                "id": "c_ns",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 20},
            }
        )

    @vllm_app.post("/v1/completions")
    async def _v_comp(request: Request):
        body = await request.json()
        vllm_completions_seen.append(body)
        if body.get("stream"):
            async def _comp_sse():
                yield b'data: {"id":"cmp1","choices":[{"index":0,"text":"hello","finish_reason":"stop"}]}\n\n'
                yield b'data: {"id":"cmp1","choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":5}}\n\n'
                yield b"data: [DONE]\n\n"
            return StreamingResponse(_comp_sse(), media_type="text/event-stream")
        return JSONResponse(
            {
                "id": "cmp2",
                "choices": [{"index": 0, "text": "world", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 6},
            }
        )

    @vllm_app.post("/v1/messages")
    async def _v_msg(request: Request):
        body = await request.json()
        vllm_messages_seen.append(body)
        if body.get("stream"):
            async def _m_sse():
                yield b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_v1","type":"message","role":"assistant","usage":{"input_tokens":1000,"output_tokens":0}}}\n\n'
                yield b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}\n\n'
                yield b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"deep thought"}}\n\n'
                yield b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
                yield b'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}\n\n'
                yield b'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"hi"}}\n\n'
                yield b'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}\n\n'
                yield b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":18}}\n\n'
                yield b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
            return StreamingResponse(_m_sse(), media_type="text/event-stream")
        return JSONResponse(
            {
                "id": "msg_v2",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "abc"}, {"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1000, "output_tokens": 12},
            }
        )

    vsrv = uvicorn.Server(uvicorn.Config(vllm_app, host="127.0.0.1", port=0, log_level="warning"))
    vtask = asyncio.create_task(vsrv.serve())
    while not vsrv.started:
        await asyncio.sleep(0.02)
    vurl = f"http://127.0.0.1:{vsrv.servers[0].sockets[0].getsockname()[1]}"

    try:
        app = create_app(
            data_dir=tmp_path / "vllm_cache_app",
            runner=FakeColabRunner(vurl),
            enable_watchdog=False,
            allow_local_upstream=True,
        )
        async with app.router.lifespan_context(app):
            pw = (tmp_path / "vllm_cache_app/admin_initial_password.txt").read_text(encoding="utf-8").strip()
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                csrf = await _login(client, pw)
                await client.post(
                    "/api/config",
                    headers={"X-CSRF-Token": csrf},
                    json={"engine": "vllm_fp8", "context_size": 262144},
                )
                gw_key = (await client.post("/api/reveal-key", headers={"X-CSRF-Token": csrf})).json()["api_key"]
                await client.post("/api/start", headers={"X-CSRF-Token": csrf})
                for _ in range(50):
                    if app.state.manager.state == RuntimeState.RUNNING:
                        break
                    await asyncio.sleep(0.05)

                # 1) Heavy /v1/responses without max_output_tokens -> injects 32768, drops broken length tool_call,
                #    synthesizes fallback message with logprobs:[], emits response.completed, and injects cached_tokens=900
                heavy_tools = [
                    {
                        "type": "function",
                        "name": f"fn_{i}",
                        "description": "D" * 1000,
                        "parameters": {"type": "object", "properties": {"a": {"type": "string"}}},
                    }
                    for i in range(20)
                ]
                hits_before = vllm_metrics_hits
                r_trunc = await client.post(
                    "/v1/responses",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={
                        "model": "gpt-5-codex",
                        "stream": True,
                        "reasoning": {"effort": "xhigh"},
                        "tools": heavy_tools,
                        "input": [
                            {
                                "type": "function_call_output",
                                "call_id": "img_call",
                                "output": [
                                    {"type": "input_text", "text": "screen"},
                                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                                ],
                            },
                            {"type": "function_call", "call_id": "img_call", "name": "fn_0", "arguments": "{}"},
                            {"role": "user", "content": [{"type": "input_text", "text": "trunc_reasoning_only"}]},
                        ],
                    },
                )
                assert r_trunc.status_code == 200
                assert vllm_chat_seen[-1]["max_tokens"] == 32768
                assert vllm_chat_seen[-1]["reasoning_effort"] == "xhigh"
                # input_image from tool output lifted as user image_url turn
                assert any(
                    m.get("role") == "user" and isinstance(m.get("content"), list)
                    and any(p.get("type") == "image_url" for p in m["content"])
                    for m in vllm_chat_seen[-1]["messages"]
                )
                # Expect 1 baseline init sample (1) + 1 single request prefetch sample (2) -> +2 total hits from 0
                assert vllm_metrics_hits == hits_before + 2
                assert "event: response.completed" in r_trunc.text
                assert "event: response.incomplete" not in r_trunc.text
                assert '"logprobs": []' in r_trunc.text
                done_line = next(
                    json.loads(ln[5:])
                    for ln in r_trunc.text.splitlines()
                    if ln.startswith("data:") and '"response.completed"' in ln
                )
                assert done_line["response"]["usage"]["input_tokens_details"]["cached_tokens"] == 900
                assert done_line["response"]["usage"]["output_tokens_details"]["reasoning_tokens"] == 50
                # Truncated invalid function_call dropped & fallback message synthesized
                out_types = [it["type"] for it in done_line["response"]["output"]]
                assert "function_call" not in out_types
                assert "message" in out_types
                assert "Step 1 check." in done_line["response"]["output_text"]

                # 2) Parallel tool_calls without index + fast <50ms buffered response uses engine_decode_tps=200.0
                hits_before = vllm_metrics_hits
                r_par = await client.post(
                    "/v1/responses",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={"model": "gpt-5", "stream": True, "tools": heavy_tools, "input": "parallel_no_index"},
                )
                assert r_par.status_code == 200
                assert vllm_metrics_hits == hits_before + 1  # exactly 1 sample per request
                par_done = next(
                    json.loads(ln[5:])
                    for ln in r_par.text.splitlines()
                    if ln.startswith("data:") and '"response.completed"' in ln
                )
                fc_names = [it["name"] for it in par_done["response"]["output"] if it.get("type") == "function_call"]
                assert fc_names == ["tool_a", "tool_b"]
                acc_par = (await client.get("/api/audit/access?limit=5")).json()["items"][0]
                assert acc_par["output_tps"] == pytest.approx(200.0, rel=0.05)

                # 3) /v1/chat/completions & /v1/completions (stream + non-stream) inject cached_tokens=900 into client JSON/SSE
                r_chat_s = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={"model": "default", "stream": True, "messages": [{"role": "user", "content": "chat_stream_cache"}]},
                )
                assert r_chat_s.status_code == 200
                assert '"cached_tokens": 900' in r_chat_s.text

                r_comp_s = await client.post(
                    "/v1/completions",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={"model": "default", "stream": True, "prompt": "hi"},
                )
                assert r_comp_s.status_code == 200
                assert vllm_completions_seen[-1]["stream_options"] == {"include_usage": True}
                assert '"cached_tokens": 900' in r_comp_s.text

                r_comp_ns = await client.post(
                    "/v1/completions",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={"model": "default", "stream": False, "prompt": "hi"},
                )
                assert r_comp_ns.status_code == 200
                assert r_comp_ns.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 900

                # 4) Native /v1/messages (stream + non-stream): adaptive effort, signature_delta, and cache_read_input_tokens=900
                r_msg_s = await client.post(
                    "/v1/messages",
                    headers={"x-api-key": gw_key},
                    json={
                        "model": "claude-sonnet-4-5",
                        "stream": True,
                        "thinking": {"type": "adaptive"},
                        "output_config": {"effort": "high"},
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                assert r_msg_s.status_code == 200
                assert vllm_messages_seen[-1]["thinking"] == {"type": "enabled", "budget_tokens": 16384}
                assert "signature_delta" in r_msg_s.text
                msg_delta = next(
                    json.loads(ln[5:])
                    for ln in r_msg_s.text.splitlines()
                    if ln.startswith("data:") and '"message_delta"' in ln
                )
                assert msg_delta["usage"]["cache_read_input_tokens"] == 900
                assert msg_delta["usage"]["input_tokens"] == 100

                r_msg_ns = await client.post(
                    "/v1/messages",
                    headers={"x-api-key": gw_key},
                    json={"model": "claude-sonnet-4-5", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r_msg_ns.status_code == 200
                mj = r_msg_ns.json()
                assert mj["usage"]["cache_read_input_tokens"] == 900
                assert mj["usage"]["input_tokens"] == 100
                assert len(mj["content"][0]["signature"]) == 32
    finally:
        vsrv.should_exit = True
        await vtask

    # Part 2: llama.cpp timings.cache_n backfill across chat, completions, responses, and messages (no double input_tokens)
    llama_app = FastAPI()

    @llama_app.get("/health")
    async def _ll_h():
        return {"status": "ok"}

    @llama_app.post("/v1/chat/completions")
    async def _ll_c(request: Request):
        body = await request.json()
        if body.get("stream"):
            async def _s():
                yield b'data: {"id":"lc","choices":[{"index":0,"delta":{"content":"hi"}}],"timings":{"cache_n":800,"prompt_n":200,"predicted_n":10}}\n\n'
                yield b'data: {"id":"lc","choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":10},"timings":{"cache_n":800,"prompt_n":200,"predicted_n":10}}\n\n'
                yield b"data: [DONE]\n\n"
            return StreamingResponse(_s(), media_type="text/event-stream")
        return JSONResponse(
            {
                "id": "lc_ns",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 10},
                "timings": {"cache_n": 800, "prompt_n": 200, "predicted_n": 10},
            }
        )

    @llama_app.post("/v1/completions")
    async def _ll_comp():
        return JSONResponse(
            {
                "id": "lcmp",
                "choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 10},
                "timings": {"cache_n": 750, "prompt_n": 250, "predicted_n": 10},
            }
        )

    @llama_app.post("/v1/messages")
    async def _ll_msg(request: Request):
        body = await request.json()
        if body.get("stream"):
            async def _ms():
                yield b'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","usage":{"input_tokens":1000,"output_tokens":0}}}\n\n'
                yield b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":200,"cache_read_input_tokens":800,"output_tokens":15}}\n\n'
                yield b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
            return StreamingResponse(_ms(), media_type="text/event-stream")
        return JSONResponse(
            {
                "id": "m2",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 1000, "output_tokens": 10},
                "timings": {"cache_n": 800, "prompt_n": 200, "predicted_n": 10},
            }
        )

    @llama_app.post("/v1/responses")
    async def _ll_resp():
        return JSONResponse(status_code=404, content={"detail": "Not Found"})

    lsrv = uvicorn.Server(uvicorn.Config(llama_app, host="127.0.0.1", port=0, log_level="warning"))
    ltask = asyncio.create_task(lsrv.serve())
    while not lsrv.started:
        await asyncio.sleep(0.02)
    lurl = f"http://127.0.0.1:{lsrv.servers[0].sockets[0].getsockname()[1]}"

    try:
        app_l = create_app(
            data_dir=tmp_path / "llama_cache_app",
            runner=FakeColabRunner(lurl),
            enable_watchdog=False,
            allow_local_upstream=True,
        )
        async with app_l.router.lifespan_context(app_l):
            pw = (tmp_path / "llama_cache_app/admin_initial_password.txt").read_text(encoding="utf-8").strip()
            transport = httpx.ASGITransport(app=app_l)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                csrf = await _login(client, pw)
                await client.post("/api/config", headers={"X-CSRF-Token": csrf}, json={"engine": "llama_cpp_gguf"})
                gw_key = (await client.post("/api/reveal-key", headers={"X-CSRF-Token": csrf})).json()["api_key"]
                await client.post("/api/start", headers={"X-CSRF-Token": csrf})
                for _ in range(50):
                    if app_l.state.manager.state == RuntimeState.RUNNING:
                        break
                    await asyncio.sleep(0.05)

                rc = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={"model": "default", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                assert rc.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 800

                rcmp = await client.post(
                    "/v1/completions",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={"model": "default", "stream": False, "prompt": "hi"},
                )
                assert rcmp.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 750

                # Responses via chat adapter should backfill timings.cache_n=800
                rr = await client.post(
                    "/v1/responses",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={"model": "gpt-5", "stream": True, "input": "hi"},
                )
                assert '"cached_tokens": 800' in rr.text

                # Anthropic stream message_start(1000) + message_delta(input=200, cache_read=800) must NOT double count to 1800
                rm_s = await client.post(
                    "/v1/messages",
                    headers={"x-api-key": gw_key},
                    json={"model": "claude", "stream": True, "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]},
                )
                assert rm_s.status_code == 200
                rm_ns = await client.post(
                    "/v1/messages",
                    headers={"x-api-key": gw_key},
                    json={"model": "claude", "stream": False, "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]},
                )
                assert rm_ns.json()["usage"]["cache_read_input_tokens"] == 800
                assert rm_ns.json()["usage"]["input_tokens"] == 200

                acc_l = (await client.get("/api/audit/access?limit=10")).json()["items"]
                msg_stream_acc = next(it for it in acc_l if it["path"] == "/v1/messages" and it["stream"] is True)
                assert msg_stream_acc["prompt_tokens"] == 1000
                assert msg_stream_acc["cached_tokens"] == 800
    finally:
        lsrv.should_exit = True
        await ltask


@pytest.mark.asyncio
async def test_full_gateway_audit_embedded_tool_recovery_jinja_guards_and_formats(tmp_path: Path) -> None:
    """Comprehensive audit covering embedded <tool_call> recovery, Qwen4 Jinja guards, formats, errors, and SSE headers."""
    from app.protocol_adapters import (
        ResponsesToolBridgeState,
        adapt_responses_request_for_upstream,
        anthropic_to_chat_request,
        chat_to_anthropic_response,
        chat_to_responses_response,
        extract_tool_parameter_schemas,
        iter_chat_sse_to_anthropic_sse,
        iter_chat_sse_to_responses_sse,
        iter_enrich_openai_sse_usage,
        iter_restore_responses_sse,
        normalize_anthropic_request_for_upstream,
        normalize_chat_request_for_upstream,
        normalize_completions_request_for_upstream,
        recover_openai_chat_json_tool_calls,
        responses_to_chat_request_with_bridge,
        restore_responses_json_payload,
    )

    schemas = {
        "exec_command": {
            "type": "object",
            "properties": {
                "cmd": {"type": "string"},
                "yield_time_ms": {"type": "integer"},
                "tty": {"type": "boolean"},
            },
        }
    }

    # 1. Chat -> Responses SSE: <tool_call> leaked inside reasoning_content across chunk boundaries (01:40 incident)
    async def _leaked_chat_chunks():
        parts = [
            {"choices": [{"delta": {"reasoning_content": "Let me inspect.\n<tool_ca"}, "finish_reason": None}]},
            {"choices": [{"delta": {"reasoning_content": "ll>\n<function=exec_command>\n<parameter=cmd>echo ok</parameter>\n"}, "finish_reason": None}]},
            {"choices": [{"delta": {"reasoning_content": "<parameter=yield_time_ms>5000</parameter>\n<parameter=tty>false</parameter>\n</function>\n</tool_call>"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 1200, "completion_tokens": 83, "prompt_tokens_details": {"cached_tokens": 900}}},
        ]
        for p in parts:
            yield f"data: {json.dumps(p)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    bridge_r = ResponsesToolBridgeState(function_tools={"exec_command"}, tool_schemas=schemas)
    resp_sse_bytes = b"".join(
        [c async for c in iter_chat_sse_to_responses_sse(_leaked_chat_chunks(), "qwen4", bridge=bridge_r)]
    ).decode("utf-8")
    assert "<tool_call>" not in resp_sse_bytes
    assert '"type": "response.output_item.done"' in resp_sse_bytes
    assert '"name": "exec_command"' in resp_sse_bytes
    completed_line = [ln[6:] for ln in resp_sse_bytes.splitlines() if ln.startswith("data: ") and '"response.completed"' in ln][-1]
    completed_obj = json.loads(completed_line)["response"]
    fc_items = [it for it in completed_obj["output"] if it.get("type") == "function_call"]
    assert len(fc_items) == 1
    parsed_args = json.loads(fc_items[0]["arguments"])
    assert parsed_args == {"cmd": "echo ok", "yield_time_ms": 5000, "tty": False}

    # 2. Markdown code fence & undeclared tool must NOT trigger false recovery
    async def _safe_fence_chunks():
        p = {
            "choices": [
                {
                    "delta": {
                        "content": "Example:\n```xml\n<tool_call>\n<function=exec_command>\n<parameter=cmd>ls</parameter>\n</function>\n</tool_call>\n```\nAnd <tool_call><function=undeclared_fn></function></tool_call>"
                    },
                    "finish_reason": "stop",
                }
            ]
        }
        yield f"data: {json.dumps(p)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    safe_sse = b"".join(
        [c async for c in iter_chat_sse_to_responses_sse(_safe_fence_chunks(), "qwen4", bridge=bridge_r)]
    ).decode("utf-8")
    safe_comp = json.loads([ln[6:] for ln in safe_sse.splitlines() if ln.startswith("data: ") and '"response.completed"' in ln][-1])["response"]
    assert not any(it.get("type") == "function_call" for it in safe_comp["output"])
    assert "<function=exec_command>" in safe_comp["output_text"]

    # 3. Native /v1/responses JSON & SSE recovery + custom_tool_call bridge restoration
    native_req = {
        "model": "qwen4",
        "tools": [
            {"type": "custom", "name": "apply_patch", "description": "patch", "format": {"type": "grammar", "syntax": "lark"}},
            {"type": "function", "name": "exec_command", "parameters": schemas["exec_command"]},
        ],
        "input": "hi",
    }
    _, native_bridge, _ = adapt_responses_request_for_upstream(native_req, engine="vllm_fp8")
    assert "apply_patch" in native_bridge.tool_schemas and "exec_command" in native_bridge.tool_schemas

    leaked_native_json = {
        "id": "resp_1",
        "object": "response",
        "output": [
            {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": '<tool_call><function=apply_patch><parameter=input>*** Begin Patch</parameter></function></tool_call>'}],
            }
        ],
        "usage": {"input_tokens": 500, "output_tokens": 40},
    }
    restored_native = json.loads(
        restore_responses_json_payload(json.dumps(leaked_native_json).encode("utf-8"), native_bridge, inferred_cached_tokens=400)
    )
    assert restored_native["output"] == [
        {
            "id": restored_native["output"][0]["id"],
            "type": "custom_tool_call",
            "status": "completed",
            "call_id": restored_native["output"][0]["call_id"],
            "name": "apply_patch",
            "input": "*** Begin Patch",
        }
    ]
    assert restored_native["usage"]["input_tokens_details"]["cached_tokens"] == 400

    async def _native_sse_stream():
        evts = [
            ("response.created", {"type": "response.created", "sequence_number": 0, "response": {"id": "r1", "object": "response", "status": "in_progress", "output": []}}),
            ("response.reasoning_summary_text.delta", {"type": "response.reasoning_summary_text.delta", "sequence_number": 1, "item_id": "rs1", "output_index": 0, "summary_index": 0, "delta": "<tool_call><function=apply_patch><parameter=input>abc</parameter></function></tool_call>"}),
            ("response.completed", {"type": "response.completed", "sequence_number": 2, "response": {"id": "r1", "object": "response", "status": "completed", "output": [{"id": "rs1", "type": "reasoning", "summary": [{"type": "summary_text", "text": "<tool_call><function=apply_patch><parameter=input>abc</parameter></function></tool_call>"}]}], "usage": {"input_tokens": 100, "output_tokens": 20}}}),
        ]
        for et, obj in evts:
            yield f"event: {et}\ndata: {json.dumps(obj)}\n\n".encode("utf-8")

    restored_native_sse = b"".join([c async for c in iter_restore_responses_sse(_native_sse_stream(), native_bridge)]).decode("utf-8")
    assert '"type": "response.custom_tool_call_input.delta"' in restored_native_sse
    assert '"delta": "abc"' in restored_native_sse
    native_comp_line = [ln[6:] for ln in restored_native_sse.splitlines() if ln.startswith("data: ") and '"response.completed"' in ln][-1]
    native_comp_out = json.loads(native_comp_line)["response"]["output"]
    native_custom_calls = [it for it in native_comp_out if it.get("type") == "custom_tool_call"]
    assert len(native_custom_calls) == 1 and native_custom_calls[0]["input"] == "abc"

    # 4. Qwen4 Jinja guards (reasoning_effort, enable_thinking conflict, input_text/output_text, role="function") & Completions default max_tokens
    bad_chat = {
        "model": "qwen4",
        "reasoning_effort": "max",
        "chat_template_kwargs": {"enable_thinking": False},
        "tools": [{"type": "function", "function": {"name": "exec_command", "parameters": schemas["exec_command"]}}],
        "messages": [
            {"role": "user", "content": [{"type": "input_text", "text": "hello"}]},
            {"role": "assistant", "content": None, "function_call": {"name": "exec_command", "arguments": '{"cmd":"id"}'}},
            {"role": "function", "name": "exec_command", "content": "uid=0"},
        ],
    }
    norm_chat, mutated_c = normalize_chat_request_for_upstream(bad_chat, engine="vllm_fp8", max_context_size=32768)
    assert mutated_c is True
    assert norm_chat["reasoning_effort"] == "none"
    assert norm_chat["chat_template_kwargs"] == {"enable_thinking": False}
    assert norm_chat["messages"][0]["content"] == [{"type": "text", "text": "hello"}]
    assert norm_chat["messages"][1]["tool_calls"][0]["function"]["name"] == "exec_command"
    assert norm_chat["messages"][2]["role"] == "tool"

    norm_llama, mutated_cl = normalize_chat_request_for_upstream(bad_chat, engine="llama_cpp_gguf", max_context_size=32768)
    assert mutated_cl is True and "reasoning_effort" not in norm_llama
    assert norm_llama["chat_template_kwargs"] == {"enable_thinking": False}

    resp_eff_req, resp_eff_bridge, resp_eff_mut = adapt_responses_request_for_upstream(
        {"model": "qwen4", "reasoning": {"effort": "medium"}, "input": "hi"},
        engine="vllm_fp8",
        max_context_size=32768,
    )
    assert resp_eff_mut is True and resp_eff_req["reasoning"]["effort"] == "high"
    assert resp_eff_bridge.client_reasoning == {"effort": "medium"}

    comp_obj, comp_mut = normalize_completions_request_for_upstream({"model": "qwen4", "prompt": "hi"}, max_context_size=65536)
    assert comp_mut is True and comp_obj["max_tokens"] == 4096

    # 5. Responses -> Chat: flat text.format & allowed_tools & streaming upstream error
    resp_fmt_req = {
        "model": "qwen4",
        "reasoning": {"effort": "none"},
        "text": {"format": {"type": "json_schema", "name": "MySchema", "schema": {"type": "object"}, "strict": True}},
        "tools": [{"type": "function", "name": "exec_command", "parameters": schemas["exec_command"]}],
        "tool_choice": {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "exec_command"}]},
        "input": "hi",
    }
    mapped_chat, _ = responses_to_chat_request_with_bridge(resp_fmt_req, "qwen4")
    assert "reasoning_effort" not in mapped_chat
    assert mapped_chat["chat_template_kwargs"] == {"enable_thinking": False}
    assert mapped_chat["response_format"] == {"type": "json_schema", "json_schema": {"name": "MySchema", "schema": {"type": "object"}, "strict": True}}
    assert mapped_chat["tool_choice"] == {"type": "function", "function": {"name": "exec_command"}}

    async def _err_chunks():
        yield b'data: {"error":{"code":"context_length_exceeded","message":"too long"}}\n\n'

    err_sse = b"".join([c async for c in iter_chat_sse_to_responses_sse(_err_chunks(), "qwen4")]).decode("utf-8")
    assert '"type": "response.failed"' in err_sse and '"context_length_exceeded"' in err_sse

    # 6. Chat JSON + SSE recovery & Anthropic thinking / tool recovery / sanitization
    raw_chat_resp = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "reasoning_content": '<tool_call><function=exec_command><parameter=cmd>pwd</parameter></function></tool_call>', "content": ""},
                "finish_reason": "stop",
            }
        ],
    }
    assert recover_openai_chat_json_tool_calls(raw_chat_resp, schemas) is True
    assert raw_chat_resp["choices"][0]["finish_reason"] == "tool_calls"
    assert raw_chat_resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "exec_command"

    async def _chat_sse_leak():
        yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'reasoning_content': '<tool_call><function=exec_command><parameter=cmd>ls</parameter></function></tool_call>'}, 'finish_reason': 'stop'}]})}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    enriched_chat_sse = b"".join([c async for c in iter_enrich_openai_sse_usage(_chat_sse_leak(), tool_schemas=schemas)]).decode("utf-8")
    assert '"tool_calls"' in enriched_chat_sse and '"exec_command"' in enriched_chat_sse

    anth_req_norm, _ = normalize_anthropic_request_for_upstream(
        {"model": "claude", "service_tier": "auto", "messages": [{"role": "user", "content": "hi"}], "tools": [{"name": "exec_command", "type": "custom", "defer_loading": True, "input_schema": {"type": "object"}}]}
    )
    assert "service_tier" not in anth_req_norm and "defer_loading" not in anth_req_norm["tools"][0]
    anth_chat = anthropic_to_chat_request(
        {
            "model": "claude",
            "thinking": {"type": "disabled"},
            "messages": [
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "thought"}, {"type": "text", "text": "ans"}]},
                {"role": "user", "content": "next"},
            ],
        },
        "qwen4",
    )
    assert anth_chat["messages"][0]["reasoning_content"] == "thought"
    assert "reasoning_effort" not in anth_chat
    assert anth_chat["chat_template_kwargs"] == {"enable_thinking": False}

    anth_msg = chat_to_anthropic_response(
        {"choices": [{"message": {"role": "assistant", "content": "", "reasoning_content": "<tool_call><function=exec_command><parameter=cmd>ls</parameter></function></tool_call>"}, "finish_reason": "stop"}]},
        "claude",
        tool_schemas=schemas,
    )
    assert anth_msg["stop_reason"] == "tool_use"
    assert anth_msg["content"][0]["type"] == "tool_use" and anth_msg["content"][0]["input"] == {"cmd": "ls"}

    anth_sse = b"".join(
        [c async for c in iter_chat_sse_to_anthropic_sse(_chat_sse_leak(), "claude", tool_schemas=schemas)]
    ).decode("utf-8")
    assert '"type": "tool_use"' in anth_sse and '"stop_reason": "tool_use"' in anth_sse

    # 7. FastAPI proxy endpoint check for SSE anti-buffering headers
    async def _tiny_health():
        return {"status": "ok"}

    async def _tiny_metrics():
        from fastapi.responses import Response as _FResp
        return _FResp(content=b"", media_type="text/plain")

    async def _tiny_sse_handler(request: Request):
        async def _gen():
            yield b'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\n'
            yield b"data: [DONE]\n\n"
        return StreamingResponse(_gen(), media_type="text/event-stream")

    up_app = FastAPI()
    up_app.get("/health")(_tiny_health)
    up_app.get("/metrics")(_tiny_metrics)
    up_app.post("/v1/chat/completions")(_tiny_sse_handler)
    up_srv = uvicorn.Server(uvicorn.Config(up_app, host="127.0.0.1", port=0, log_level="warning"))
    up_task = asyncio.create_task(up_srv.serve())
    while not up_srv.started:
        await asyncio.sleep(0.02)
    up_port = up_srv.servers[0].sockets[0].getsockname()[1]
    try:
        app_hdr = create_app(
            data_dir=tmp_path / "hdr_app",
            runner=FakeColabRunner(f"http://127.0.0.1:{up_port}"),
            enable_watchdog=False,
            allow_local_upstream=True,
        )
        async with app_hdr.router.lifespan_context(app_hdr):
            pw = (tmp_path / "hdr_app/admin_initial_password.txt").read_text(encoding="utf-8").strip()
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_hdr), base_url="http://testserver") as client:
                csrf = await _login(client, pw)
                gw_key = (await client.post("/api/reveal-key", headers={"X-CSRF-Token": csrf})).json()["api_key"]
                await client.post("/api/start", headers={"X-CSRF-Token": csrf})
                for _ in range(50):
                    if app_hdr.state.manager.state == RuntimeState.RUNNING:
                        break
                    await asyncio.sleep(0.05)
                r_sse = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {gw_key}"},
                    json={"model": "default", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r_sse.status_code == 200
                assert r_sse.headers.get("cache-control") == "no-cache"
                assert r_sse.headers.get("x-accel-buffering") == "no"
    finally:
        up_srv.should_exit = True
        await up_task














