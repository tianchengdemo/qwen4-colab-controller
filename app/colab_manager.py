from __future__ import annotations

import asyncio
import json
import os
import random
import re
import secrets
import shutil
import signal
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Protocol

import anyio
import httpx

from app.audit import AuditLogger, redact_secrets
from app.config import (
    GPU_OPTIMAL_PROFILES,
    PRESETS,
    AppConfig,
    ConfigStore,
    ConfigUpdate,
    FallbackTarget,
    mask_secret,
)
from app.notifier import WebhookNotifier
from app.remote_bootstrap import (
    build_llama_slot_filename,
    render_bootstrap_script,
    render_engine_log_tail_script,
    render_metrics_probe_script,
    render_named_tunnel_attach_script,
    render_slot_save_script,
    render_tunnel_heal_script,
)

_GPU_TIER_ORDER: dict[str, int] = {
    "G4": 5,
    "H100": 5,
    "A100_80G": 4,
    "A100_40G": 3,
    "A100": 3,
    "L4": 2,
    "T4": 1,
}

_TRYCLOUDFLARE_RE = re.compile(r"^https://[a-zA-Z0-9-]+\.trycloudflare\.com/?$")
_LOCAL_UPSTREAM_RE = re.compile(r"^http://127\.0\.0\.1:\d{1,5}/?$")
_SESSION_LINE_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s*\|\s*Hardware:\s*(?P<hardware>[^|]+?)\s*\|\s*Shape:\s*(?P<shape>[^|]+?)\s*\|\s*Variant:\s*(?P<variant>[^|]+?)(?:\s*\|\s*Status:\s*(?P<status>.+))?$"
)


class RuntimeState(str, Enum):
    STOPPED = "STOPPED"
    PROVISIONING = "PROVISIONING"
    DEPLOYING = "DEPLOYING"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    ERROR = "ERROR"


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


class ColabRunner(Protocol):
    """Abstraction over `google-colab-cli` for production and unit testing."""

    def find_binary(self) -> str | None: ...

    async def run_command(
        self,
        args: list[str],
        *,
        timeout: float | None = 30.0,
        on_line: Callable[[str], None] | None = None,
    ) -> CommandResult: ...


def _terminate_process_group(proc: asyncio.subprocess.Process) -> None:
    """Kill the subprocess and its detached process group to reap hung daemon/non-daemon threads."""
    if proc.returncode is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


class SubprocessColabRunner:
    """Runs the real `google-colab-cli` binary safely with stdin=DEVNULL."""

    def __init__(self) -> None:
        self.proxy: str = ""

    def set_proxy(self, proxy: str) -> None:
        self.proxy = (proxy or "").strip()

    def find_binary(self) -> str | None:
        found = shutil.which("colab")
        if found:
            return found
        candidate = Path.home() / ".local/bin/colab"
        if candidate.exists() and os.access(candidate, os.X_OK):
            return str(candidate)
        return None

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        local_bin = str(Path.home() / ".local/bin")
        if local_bin not in env.get("PATH", ""):
            env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
        env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
        env.setdefault("COLAB_CLI_RETRY_BACKOFF", "3")
        env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "60")
        env.setdefault("REQUEST_TIMEOUT", "60")
        if self.proxy:
            for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                env[key] = self.proxy
        return env

    async def run_command(
        self,
        args: list[str],
        *,
        timeout: float | None = 30.0,
        on_line: Callable[[str], None] | None = None,
    ) -> CommandResult:
        binary = self.find_binary()
        if not binary:
            return CommandResult(127, "", "colab CLI not found in PATH or ~/.local/bin/colab")

        env = self._build_env()

        proc = await asyncio.create_subprocess_exec(
            binary,
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )

        lines: list[str] = []
        crash_detected = False
        saw_traceback = False
        crash_hung = False

        async def _read_stream() -> None:
            nonlocal crash_detected, saw_traceback, crash_hung
            assert proc.stdout is not None
            while True:
                if crash_detected:
                    try:
                        raw = await asyncio.wait_for(proc.stdout.readline(), timeout=2.5)
                    except asyncio.TimeoutError:
                        crash_hung = True
                        break
                else:
                    raw = await proc.stdout.readline()
                if not raw:
                    break
                text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                lines.append(text)
                if on_line is not None:
                    on_line(text)
                if "Traceback (most recent call last)" in text:
                    saw_traceback = True
                if (
                    "RuntimeError: Connection was lost." in text
                    or "WebSocketConnectionClosedException" in text
                    or "Kernel died before" in text
                    or (saw_traceback and "colab_cli/commands/" in text)
                ):
                    crash_detected = True

        try:
            await asyncio.wait_for(_read_stream(), timeout=timeout)
            if crash_hung:
                _terminate_process_group(proc)
                await proc.wait()
                return CommandResult(1, "\n".join(lines), "colab CLI crashed and hung on background thread")
            rc = await asyncio.wait_for(proc.wait(), timeout=10.0)
        except asyncio.TimeoutError:
            _terminate_process_group(proc)
            await proc.wait()
            return CommandResult(124, "\n".join(lines), f"Command timed out after {timeout}s")
        except asyncio.CancelledError:
            _terminate_process_group(proc)
            await proc.wait()
            raise
        finally:
            if proc.returncode is None:
                _terminate_process_group(proc)
                await proc.wait()

        return CommandResult(rc, "\n".join(lines), "")

    async def bind_remote_endpoint(
        self, endpoint: str, session_name: str, *, auth_mode: str = "oauth2"
    ) -> CommandResult:
        """Bind an existing server-side Colab assignment endpoint to a local CLI session name."""
        binary = self.find_binary()
        if not binary:
            return CommandResult(127, "", "colab CLI not found")

        py_exe = sys.executable
        try:
            first_line = Path(binary).read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
            if first_line.startswith("#!"):
                candidate = first_line[2:].strip().split()[0]
                if Path(candidate).exists() and os.access(candidate, os.X_OK):
                    py_exe = candidate
        except Exception:
            pass

        env = self._build_env()
        env["_BIND_ENDPOINT"] = endpoint
        env["_BIND_NAME"] = session_name
        env["_BIND_AUTH"] = auth_mode
        bind_code = (
            "import os, sys\n"
            "from colab_cli.auth import AuthProvider\n"
            "from colab_cli.common import state\n"
            "from colab_cli.state import SessionState\n"
            "state.auth_provider = AuthProvider.ADC if os.environ['_BIND_AUTH'] == 'adc' else AuthProvider.OAUTH2\n"
            "ep = os.environ['_BIND_ENDPOINT']\n"
            "name = os.environ['_BIND_NAME']\n"
            "match = next((a for a in state.client.list_assignments() if a.endpoint == ep), None)\n"
            "if match is None:\n"
            "    print(f'Endpoint {ep} not found', file=sys.stderr)\n"
            "    sys.exit(1)\n"
            "s = SessionState(\n"
            "    name=name,\n"
            "    token=match.runtime_proxy_info.token,\n"
            "    url=match.runtime_proxy_info.url,\n"
            "    endpoint=match.endpoint,\n"
            "    token_expires_at=match.runtime_proxy_info.expires_at(),\n"
            "    variant=match.variant.name,\n"
            "    accelerator=match.accelerator.value,\n"
            "    machine_shape=match.machine_shape.name,\n"
            ")\n"
            "state.store.add(s)\n"
            "print('ADOPTED_OK')\n"
        )
        proc = await asyncio.create_subprocess_exec(
            py_exe,
            "-c",
            bind_code,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
        )
        try:
            out_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=20.0)
            out_text = out_bytes.decode("utf-8", errors="replace").strip()
            return CommandResult(proc.returncode or 0, out_text, "")
        except asyncio.TimeoutError:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()
            return CommandResult(124, "", "Bind session timed out")
        except asyncio.CancelledError:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()
            raise


def parse_usage_output(text: str) -> dict[str, Any]:
    """Parse `colab usage` output for real balance, live rate, and active assignments."""
    balance_cu: float | None = None
    live_usage_rate: float | None = None
    active_assignments: int | None = None

    m_bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", text, re.IGNORECASE)
    if m_bal:
        balance_cu = float(m_bal.group(1))

    m_rate = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", text, re.IGNORECASE)
    if m_rate:
        live_usage_rate = float(m_rate.group(1))

    m_assign = re.search(r"Active assignments:\s*([0-9]+)", text, re.IGNORECASE)
    if m_assign:
        active_assignments = int(m_assign.group(1))

    return {
        "balance_cu": balance_cu,
        "live_usage_rate": live_usage_rate,
        "active_assignments": active_assignments,
    }


def parse_whoami_email(text: str) -> str:
    m_email = re.search(r"Email:\s*([^\s]+@[^\s]+)", text, re.IGNORECASE)
    if m_email:
        return m_email.group(1).strip()
    m_any = re.search(r"([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)", text)
    return m_any.group(1).strip() if m_any else ""


def build_colab_web_url(endpoint: str) -> str:
    """Build direct Colab browser URL attaching to an active runtime endpoint."""
    clean = endpoint.strip()
    if not clean or not re.match(r"^[a-zA-Z0-9_.-]+$", clean):
        return ""
    return (
        f"https://colab.research.google.com/notebooks/empty.ipynb"
        f"?dbu=%2Ftun%2Fm%2F{clean}"
        f"#datalabBackendUrl=https://colab.research.google.com/tun/m/{clean}"
    )


def parse_sessions_output(text: str) -> list[dict[str, str]]:
    """Parse `colab sessions` lines into structured session records."""
    items: list[dict[str, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or "no active sessions" in line.lower():
            continue
        m = _SESSION_LINE_RE.match(line)
        if m:
            ep = m.group("endpoint").strip()
            items.append(
                {
                    "name": m.group("name").strip(),
                    "endpoint": ep,
                    "hardware": m.group("hardware").strip(),
                    "shape": m.group("shape").strip(),
                    "variant": m.group("variant").strip(),
                    "status": (m.group("status") or "").strip(),
                    "web_url": build_colab_web_url(ep),
                }
            )
    return items


def _resolve_cli_gpu(gpu_type: str, high_ram: bool) -> tuple[str, bool]:
    """Map UI GPU choice to `colab new --gpu` & `--high-mem` flags.

    G4, H100, and L4 are fixed high-memory accelerators; passing `--high-mem`
    (`shape=hm`) can trigger HTTP 400 from the Colab backend, so disable it.
    """
    if gpu_type == "A100_80G":
        return "A100", True
    if gpu_type in ("A100_40G", "A100"):
        return "A100", high_ram
    if gpu_type in ("G4", "H100", "L4"):
        return gpu_type, False
    return gpu_type, high_ram


def _extract_meaningful_error_line(lines: list[str]) -> str:
    """Pick the most informative failure line from remote stdout/stderr, skipping shutdown noise."""
    if not lines:
        return ""
    noise_markers = (
        "send sigterm to process enginecore",
        "process manager: send sigterm",
        "[shutdown]",
        "shutting down",
        "bootstrap task active...",
        "process enginecore_dp",
    )
    filtered = [ln for ln in lines if ln and not any(m in ln.lower() for m in noise_markers)]
    search_pool = filtered or lines
    priority_markers = (
        "失败原因:",
        "vllm failed to start (",
        "NotImplementedError:",
        "RuntimeError:",
        "ValueError:",
        "ImportError:",
        "OutOfMemoryError:",
        "CUDA error",
        "Error:",
        "Exception:",
    )
    for ln in reversed(search_pool):
        if any(m in ln for m in priority_markers):
            return ln
    return search_pool[-1]


class ColabManager:
    """Manages Colab VM lifecycle, GPU fallback chain, live telemetry, and idle auto-stop."""

    def __init__(
        self,
        store: ConfigStore,
        runner: ColabRunner | None = None,
        *,
        audit: AuditLogger | None = None,
        watchdog_interval: float = 5.0,
        health_check_interval: float = 30.0,
        metrics_poll_interval: float = 15.0,
        upgrade_failure_cooldown_seconds: float = 1800.0,
        allow_local_upstream: bool = False,
        notifier: WebhookNotifier | None = None,
    ) -> None:
        self.store = store
        self.runner: ColabRunner = runner or SubprocessColabRunner()
        self.audit = audit
        self.watchdog_interval = watchdog_interval
        self.health_check_interval = health_check_interval
        self.metrics_poll_interval = metrics_poll_interval
        self.upgrade_failure_cooldown_seconds = float(upgrade_failure_cooldown_seconds)
        self.allow_local_upstream = allow_local_upstream
        self.notifier = notifier or WebhookNotifier()

        self.runtime_state_path = self.store.data_dir / "runtime_state.json"

        self.state: RuntimeState = RuntimeState.STOPPED
        self.stage: str = "idle"
        self.started_at: float | None = None
        self.last_activity_at: float | None = None
        self.active_requests: int = 0
        self.active_session_name: str | None = None
        self.active_gpu_type: str | None = None
        self.active_engine: str | None = None
        self.active_model_alias: str | None = None
        self.upstream_url: str | None = None
        self.upstream_api_key: str | None = None
        self.gpu_info: dict[str, Any] = {}
        self.live_metrics: dict[str, Any] = {}
        self.last_error: str = ""
        self.logs: deque[str] = deque(maxlen=600)

        self._lock = asyncio.Lock()
        self._auth_lock = asyncio.Lock()
        self._metrics_lock = asyncio.Lock()
        self._start_task: asyncio.Task[None] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._upgrade_task: asyncio.Task[None] | None = None
        self._drain_tasks: set[asyncio.Task[None]] = set()
        self._inflight_by_session: dict[str, int] = {}
        self._draining_sessions: set[str] = set()
        self.upgrading_session_name: str | None = None
        self.upgrading_target_gpu: str | None = None
        self.upgrade_stage: str = ""
        self._upgrade_started_at: float | None = None
        self._last_upgrade_attempt_at: float = 0.0
        self._upgrade_deploy_cooldown_until: dict[str, float] = {}
        self._last_health_check_at: float = 0.0
        self._last_metrics_check_at: float = 0.0
        self._last_usage_poll_at: float = 0.0
        self._last_state_flush_at: float = 0.0
        self._last_idle_leak_check_at: float = 0.0
        self._alerted_stray_endpoints: set[str] = set()
        self._engine_heal_count: int = 0
        self._auto_recovery_count: int = 0
        self.auto_resume_interrupted_deploy: bool = False
        self.startup_probe_in_progress: bool = False
        self._state_entered_at: float = time.time()
        self._deploy_started_at: float | None = None
        self._in_place_redeploying: bool = False
        self._last_scheduled_start_date: str = ""
        self._last_scheduled_stop_date: str = ""
        self._consecutive_health_failures: int = 0
        self._vllm_metrics_lock = asyncio.Lock()
        self._vllm_cache_baseline: dict[str, Any] = self._empty_vllm_cache_baseline()
        self._auth_cache: dict[str, Any] = {
            "checked_at": 0.0,
            "cli_installed": False,
            "cli_path": None,
            "authenticated": False,
            "email": "",
            "detail": "尚未检测",
        }
        self._account_usage: dict[str, Any] = {
            "balance_cu": None,
            "live_usage_rate": None,
            "active_assignments": None,
            "updated_at": 0.0,
        }
        self._sessions_cache: dict[str, Any] = {
            "items": [],
            "updated_at": 0.0,
        }
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(10.0),
            headers={"User-Agent": "Mozilla/5.0 (compatible; ColabController/1.0)"},
        )
        self._cleanup_stale_temp_scripts()

    def _cleanup_stale_temp_scripts(self) -> None:
        """Remove any leftover temp remote scripts containing secrets from prior crashes."""
        dirs = [Path("/dev/shm"), self.store.data_dir]
        for directory in dirs:
            if not directory.is_dir():
                continue
            patterns = ("qwen4_exec_*.py",) if directory == Path("/dev/shm") else ("qwen4_exec_*.py", "tmp*.py")
            for pat in patterns:
                for p in directory.glob(pat):
                    if p.is_file():
                        try:
                            p.unlink()
                        except OSError:
                            pass

    def _write_temp_script(self, content: str) -> Path:
        """Write a sensitive temporary bootstrap script to tmpfs (/dev/shm) with 0600 mode when available."""
        shm = Path("/dev/shm")
        target_dir = shm if (shm.is_dir() and os.access(shm, os.W_OK | os.X_OK)) else self.store.data_dir
        with tempfile.NamedTemporaryFile(
            "w",
            prefix="qwen4_exec_",
            suffix=".py",
            dir=str(target_dir),
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp.write(content)
            script_path = Path(tmp.name)
        os.chmod(script_path, 0o600)
        return script_path

    def clear_upgrade_cooldowns(self) -> None:
        """Clear per-GPU deployment failure cooldowns (e.g., on config change, manual retry, or restart)."""
        self._upgrade_deploy_cooldown_until.clear()

    def _set_state(self, new_state: RuntimeState, stage: str | None = None) -> None:
        prev_state = self.state
        self.state = new_state
        self._state_entered_at = time.time()
        if new_state == RuntimeState.DEPLOYING:
            if prev_state != RuntimeState.DEPLOYING or self._deploy_started_at is None:
                self._deploy_started_at = self._state_entered_at
        else:
            self._deploy_started_at = None
        if stage is not None:
            self.stage = stage

    def log(self, message: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.logs.append(f"[{ts}] {redact_secrets(message)}")

    def _audit_op(self, action: str, *, level: str = "INFO", ip: str = "system", detail: str = "") -> None:
        if self.audit is not None:
            self.audit.log_operation(action, level=level, ip=ip, detail=detail)

    def notify(self, event: str, title: str, detail: str = "") -> None:
        url = self.store.config.webhook_url
        if url:
            self.notifier.fire_and_forget(url, event, title, detail)

    def _save_runtime_state(self) -> None:
        if self.state == RuntimeState.STOPPED or not self.active_session_name:
            if self.runtime_state_path.exists():
                try:
                    self.runtime_state_path.unlink()
                except OSError:
                    pass
            return
        payload = {
            "state": self.state.value,
            "stage": self.stage,
            "started_at": self.started_at,
            "last_activity_at": self.last_activity_at,
            "active_session_name": self.active_session_name,
            "active_gpu_type": self.active_gpu_type,
            "active_engine": self.active_engine,
            "active_model_alias": self.active_model_alias,
            "upstream_url": self.upstream_url,
            "upstream_api_key": self.upstream_api_key,
            "gpu_info": self.gpu_info,
            "pending_cleanup_sessions": sorted(
                {
                    s
                    for s in (self.upgrading_session_name, *self._draining_sessions)
                    if s and s != self.active_session_name
                }
            ),
        }
        tmp = self.runtime_state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(self.runtime_state_path)
        self._last_state_flush_at = time.time()

    async def recover_or_cleanup_on_startup(self) -> None:
        """Recover running session after service restart, or tear down unreachable orphan VM."""
        if self.state != RuntimeState.STOPPED:
            return
        if not self.runtime_state_path.exists():
            return
        try:
            saved = json.loads(self.runtime_state_path.read_text(encoding="utf-8"))
        except Exception:
            if self.state == RuntimeState.STOPPED:
                self.runtime_state_path.unlink(missing_ok=True)
            return

        session_name = saved.get("active_session_name")
        if not session_name:
            if self.state == RuntimeState.STOPPED:
                self.runtime_state_path.unlink(missing_ok=True)
            return

        upstream = saved.get("upstream_url")
        up_key = saved.get("upstream_api_key") or ""
        cfg = self.store.config
        if saved.get("state") == RuntimeState.RUNNING.value and upstream:
            recovered_ok = False
            for attempt in range(3):
                try:
                    resp = await self._http.get(
                        f"{upstream}/health",
                        headers={
                            "Authorization": f"Bearer {up_key}",
                            "User-Agent": "Mozilla/5.0 (compatible; ColabController/1.0)",
                        },
                    )
                    if self.state != RuntimeState.STOPPED:
                        return
                    if resp.status_code == 200:
                        recovered_ok = True
                        break
                except Exception:
                    if self.state != RuntimeState.STOPPED:
                        return
                if attempt < 2:
                    await asyncio.sleep(2.0)
                    if self.state != RuntimeState.STOPPED:
                        return

            if recovered_ok:
                self._set_state(RuntimeState.RUNNING, "running")
                self.started_at = saved.get("started_at") or time.time()
                self.last_activity_at = saved.get("last_activity_at") or time.time()
                self.active_session_name = session_name
                self.active_gpu_type = saved.get("active_gpu_type")
                self.active_engine = saved.get("active_engine")
                self.active_model_alias = saved.get("active_model_alias")
                self.upstream_url = upstream
                self.upstream_api_key = up_key
                self.gpu_info = saved.get("gpu_info") or {}
                self.log(f"服务重启后已热恢复运行中的会话 '{session_name}' ({self.active_gpu_type})")
                self._audit_op("runtime.recovered", detail=f"热恢复会话 {session_name} ({self.active_gpu_type})")
                pending_extras = {str(x) for x in (saved.get("pending_cleanup_sessions") or []) if x}
                pending_extras.add(self._next_shadow_session_name(cfg))
                pending_extras.discard(session_name)
                if pending_extras:
                    try:
                        live_list = await self.list_colab_sessions(force=True)
                        live_names = {(it.get("name") or "").strip() for it in live_list}
                        for ex_name in sorted(pending_extras):
                            if ex_name in live_names:
                                await self._stop_extra_session_verified(ex_name, cfg, reason_tag="重启遗留副槽清理")
                    except Exception:
                        pass
                self._save_runtime_state()
                return

            # Upstream health probe failed 3 times -> verify if cloud VM is still alive before tearing down
            try:
                live_sessions = await self.list_colab_sessions(force=True)
            except Exception:
                live_sessions = []
            if self.state != RuntimeState.STOPPED:
                return
            matched_live = next(
                (s for s in live_sessions if (s.get("name") or "").strip() == session_name),
                None,
            )
            if matched_live is not None:
                self._set_state(RuntimeState.RUNNING, "recovering_tunnel")
                self.started_at = saved.get("started_at") or time.time()
                self.last_activity_at = saved.get("last_activity_at") or time.time()
                self.active_session_name = session_name
                self.active_gpu_type = saved.get("active_gpu_type")
                self.active_engine = saved.get("active_engine")
                self.active_model_alias = saved.get("active_model_alias")
                self.upstream_url = upstream
                self.upstream_api_key = up_key
                self.gpu_info = saved.get("gpu_info") or {}
                heal_res = await self._try_heal_tunnel()
                if heal_res == "healed":
                    self.stage = "running"
                    self.log(f"服务重启后通过隧道热自愈恢复会话 '{session_name}' ({self.active_gpu_type})")
                    self._audit_op("runtime.recovered", detail=f"重启后自愈隧道并热恢复会话 {session_name} ({self.active_gpu_type})")
                    self._save_runtime_state()
                    return
                self._set_state(RuntimeState.STOPPED, "idle")
                self.active_session_name = None
                self.upstream_url = None
                if (
                    self.auto_resume_interrupted_deploy
                    and cfg.adopt_existing_gpu_session
                    and self._candidate_for_adopted_session(matched_live, cfg, []) is not None
                ):
                    self.runtime_state_path.unlink(missing_ok=True)
                    self.log(f"检测到重启前会话 '{session_name}' 的云端 GPU 仍在线，正在无损接管重连（保留原卡）...")
                    self._audit_op("runtime.startup_resumed", level="INFO", detail=f"重启无损接管活跃会话 {session_name}")
                    await self.start_background(trigger_ip="startup_resume")
                    return

        if self.state != RuntimeState.STOPPED:
            return

        # Interrupted provisioning/deploying -> adopt running GPU VM seamlessly if configured
        if (
            saved.get("state") in (RuntimeState.PROVISIONING.value, RuntimeState.DEPLOYING.value)
            and self.auto_resume_interrupted_deploy
            and cfg.adopt_existing_gpu_session
        ):
            try:
                sessions = await self.list_colab_sessions(force=True)
                has_gpu = any(self._candidate_for_adopted_session(s, cfg, []) is not None for s in sessions)
            except Exception:
                has_gpu = False
            if self.state != RuntimeState.STOPPED:
                return
            if has_gpu:
                self.runtime_state_path.unlink(missing_ok=True)
                self.log("检测到服务重启前有未完成的部署实例仍在运行，正在自动无缝接管继续部署...")
                self._audit_op("runtime.startup_resumed", level="INFO", detail=f"重启接管未完成部署会话 {session_name}")
                await self.start_background(trigger_ip="startup_resume")
                return

        if self.state != RuntimeState.STOPPED:
            return

        # Orphan or incomplete VM from crash/restart -> tear down so no CU leaks
        self.log(f"检测到上次遗留会话 '{session_name}' 已失联，正在执行自动清理以防止算力点泄漏...")
        await self.runner.run_command([*self._auth_args(cfg), "stop", "-s", session_name], timeout=30.0)
        if self.state != RuntimeState.STOPPED:
            return
        self.runtime_state_path.unlink(missing_ok=True)
        self._audit_op("runtime.orphan_cleaned", level="WARN", detail=f"清理遗留会话 {session_name}")

    def _auth_args(self, cfg: AppConfig) -> list[str]:
        if cfg.colab_auth_mode == "adc":
            return ["--auth=adc"]
        return ["--auth=oauth2"]

    def _sync_runner_proxy(self, cfg: AppConfig) -> None:
        if hasattr(self.runner, "set_proxy"):
            self.runner.set_proxy(cfg.colab_proxy)

    def _validate_tunnel_url(self, url: str) -> str:
        clean = url.strip().rstrip("/")
        if _TRYCLOUDFLARE_RE.match(clean):
            return clean
        fixed_url = self.store.config.cf_tunnel_public_url.strip().rstrip("/")
        if fixed_url and clean == fixed_url:
            return clean
        if self.allow_local_upstream and _LOCAL_UPSTREAM_RE.match(clean):
            return clean
        raise RuntimeError("非法的上游隧道 URL（仅允许 trycloudflare.com 或已配置的固定 HTTPS 隧道）")

    async def check_cli_auth(self, *, force: bool = False) -> dict[str, Any]:
        now = time.time()
        ttl = 60.0 if self._auth_cache.get("authenticated") else 10.0
        if not force and (now - self._auth_cache["checked_at"] < ttl):
            return dict(self._auth_cache)

        async with self._auth_lock:
            now = time.time()
            ttl = 60.0 if self._auth_cache.get("authenticated") else 10.0
            if not force and (now - self._auth_cache["checked_at"] < ttl):
                return dict(self._auth_cache)

            binary = self.runner.find_binary()
            if not binary:
                self._auth_cache = {
                    "checked_at": now,
                    "cli_installed": False,
                    "cli_path": None,
                    "authenticated": False,
                    "email": "",
                    "detail": "未找到 colab 命令，请先运行 uv tool install google-colab-cli",
                }
                return dict(self._auth_cache)

            cfg = self.store.config
            self._sync_runner_proxy(cfg)
            res = await self.runner.run_command([*self._auth_args(cfg), "whoami"], timeout=10.0)
            out = (res.stdout + "\n" + res.stderr).strip()
            lower = out.lower()

            if res.returncode == 0 and "@" in out:
                email = parse_whoami_email(out)
                self._auth_cache = {
                    "checked_at": now,
                    "cli_installed": True,
                    "cli_path": binary,
                    "authenticated": True,
                    "email": email,
                    "detail": email or "已登录",
                }
                usage_res = await self.runner.run_command([*self._auth_args(cfg), "usage"], timeout=10.0)
                if usage_res.returncode == 0:
                    parsed = parse_usage_output(usage_res.stdout)
                    self._account_usage = {
                        **parsed,
                        "updated_at": time.time(),
                    }
            else:
                if cfg.colab_auth_mode == "adc":
                    hint = (
                        "ADC 未登录或缺少 scope。请运行: "
                        "gcloud auth application-default login "
                        "--scopes=openid,https://www.googleapis.com/auth/cloud-platform,"
                        "https://www.googleapis.com/auth/userinfo.email,"
                        "https://www.googleapis.com/auth/colaboratory"
                    )
                elif "keyring" in lower or "authorization code" in lower or "authorize colab-cli" in lower:
                    hint = "OAuth2 尚未授权（请在终端运行 colab usage 按提示完成浏览器登录）"
                else:
                    hint = out.splitlines()[-1] if out else f"未登录 (exit={res.returncode})"
                self._auth_cache = {
                    "checked_at": now,
                    "cli_installed": True,
                    "cli_path": binary,
                    "authenticated": False,
                    "email": "",
                    "detail": hint,
                }
            return dict(self._auth_cache)

    async def _check_cu_budget_before_start(self, cfg: AppConfig, trigger_ip: str) -> str | None:
        if cfg.min_cu_balance <= 0:
            return None
        bal = self._account_usage.get("balance_cu")
        if bal is None or float(bal) < cfg.min_cu_balance:
            await self.check_cli_auth(force=True)
            bal = self._account_usage.get("balance_cu")
        if bal is not None and float(bal) < cfg.min_cu_balance:
            msg = (
                f"当前账户剩余算力点 ({float(bal):.2f} CU) 低于最低余额护栏 ({cfg.min_cu_balance:.2f} CU)，"
                "已阻止本次开机（如需继续请调低或关闭余额护栏）"
            )
            self.log(msg)
            self._audit_op("runtime.cu_budget_blocked", level="WARN", ip=trigger_ip, detail=msg)
            self.notify("runtime.cu_budget_blocked", "预算护栏拦截开机", msg)
            return msg
        return None

    @staticmethod
    def _normalize_a100_candidate(cand: FallbackTarget) -> tuple[FallbackTarget, str | None]:
        """Auto-switch A100_80G (Ampere SM80) from Block-FP8 vLLM to llama.cpp GGUF."""
        if cand.engine == "vllm_fp8" and cand.gpu_type == "A100_80G":
            normalized = cand.model_copy(
                update={
                    "engine": "llama_cpp_gguf",
                    "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
                    "model_file": "Q6_K/Qwen4-35B-A3B-abliterated-Q6_K-00001-of-00002.gguf",
                    "context_size": max(cand.context_size, 524288),
                    "parallel_slots": max(cand.parallel_slots, 2),
                    "offload_ngram_cpu": False,
                }
            )
            return (
                normalized,
                "A100_80G (Ampere SM80) 无原生 Block-FP8 Tensor Core，已自动切换为满血 llama.cpp GGUF 引擎",
            )
        return cand, None

    def _build_deploy_candidates(self, cfg: AppConfig) -> tuple[list[FallbackTarget], list[str]]:
        """Build ordered deployment candidate list: primary config + enabled fallback chain."""
        primary = FallbackTarget(
            enabled=True,
            gpu_type=cfg.gpu_type,
            engine=cfg.engine,
            high_ram=cfg.high_ram,
            hf_repo=cfg.hf_repo,
            model_file=cfg.model_file,
            model_alias=cfg.model_alias,
            context_size=cfg.context_size,
            kv_cache_dtype=cfg.kv_cache_dtype,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            max_num_seqs=cfg.max_num_seqs,
            enable_mtp=cfg.enable_mtp,
            parallel_slots=cfg.parallel_slots,
            offload_ngram_cpu=cfg.offload_ngram_cpu,
            enable_vision=cfg.enable_vision,
            mmproj_file=cfg.mmproj_file,
        )

        raw_list: list[FallbackTarget] = [primary]
        if cfg.enable_gpu_fallback:
            for item in cfg.fallback_chain:
                if not item.enabled:
                    continue
                if item.gpu_type == primary.gpu_type and item.engine == primary.engine:
                    continue
                raw_list.append(item)

        has_token = bool(cfg.effective_hf_token())
        valid: list[FallbackTarget] = []
        skipped_reasons: list[str] = []

        for idx, cand in enumerate(raw_list):
            if cand.hf_repo.strip().lower().startswith("orcarouter/") and not has_token:
                reason = f"跳过 {cand.gpu_type} ({cand.engine}): 仓库 {cand.hf_repo} 需要 HF_TOKEN"
                skipped_reasons.append(reason)
                if idx == 0 and not cfg.enable_gpu_fallback:
                    return [], [reason]
                continue
            cand, _ = self._normalize_a100_candidate(cand)
            if cand.engine == "vllm_fp8" and cand.gpu_type in ("T4", "L4", "A100_40G"):
                reason = f"跳过 {cand.gpu_type} (vllm_fp8): FP8 主干权重约 40GB，需至少 80GB 显存"
                skipped_reasons.append(reason)
                if idx == 0 and not cfg.enable_gpu_fallback:
                    return [], [reason]
                continue
            valid.append(cand)

        return valid, skipped_reasons

    async def start_background(self, *, trigger_ip: str = "system") -> dict[str, Any]:
        async with self._lock:
            if self.state in (RuntimeState.PROVISIONING, RuntimeState.DEPLOYING, RuntimeState.RUNNING):
                return {"accepted": False, "state": self.state.value, "message": f"当前状态为 {self.state.value}，无需重复启动"}
            if self.state == RuntimeState.STOPPING:
                return {"accepted": False, "state": self.state.value, "message": "正在停机中，请稍候再试"}

            cfg = self.store.config
            self._sync_runner_proxy(cfg)
            if not self.runner.find_binary():
                self.state = RuntimeState.ERROR
                self.last_error = "未检测到 colab CLI，请先安装 google-colab-cli"
                return {"accepted": False, "state": self.state.value, "message": self.last_error}

            budget_err = await self._check_cu_budget_before_start(cfg, trigger_ip)
            if budget_err:
                return {"accepted": False, "state": self.state.value, "message": budget_err}

            candidates, skipped = self._build_deploy_candidates(cfg)
            if not candidates:
                self.state = RuntimeState.ERROR
                self.last_error = skipped[0] if skipped else "没有可用的显卡部署候选配置"
                return {"accepted": False, "state": self.state.value, "message": self.last_error}

            self.last_error = ""
            if trigger_ip != "auto_recover":
                self._auto_recovery_count = 0
                self._engine_heal_count = 0
                self.clear_upgrade_cooldowns()
            self.upstream_url = None
            self.gpu_info = {}
            self.live_metrics = {}
            self.active_session_name = cfg.colab_session_name
            self.active_gpu_type = candidates[0].gpu_type
            self.active_engine = candidates[0].engine
            self.active_model_alias = candidates[0].model_alias
            self._set_state(RuntimeState.PROVISIONING, "provisioning")
            self._save_runtime_state()

            for s in skipped:
                self.log(s)
            if any(c.gpu_type == "A100_80G" for c in candidates) and (
                cfg.gpu_type == "A100_80G" and cfg.engine == "vllm_fp8"
                or any(item.enabled and item.gpu_type == "A100_80G" and item.engine == "vllm_fp8" for item in cfg.fallback_chain)
            ):
                self.log("A100_80G (Ampere SM80) 无原生 Block-FP8 Tensor Core，已自动切换为满血 llama.cpp GGUF 引擎")

            plan_desc = " -> ".join(f"{c.gpu_type}({c.engine})" for c in candidates)
            self.log(
                f"开始启动 Colab 会话 '{self.active_session_name}'，"
                f"调度顺序: {plan_desc}（最多自动排队 {cfg.max_allocation_rounds} 轮）"
            )
            self._audit_op("runtime.start_requested", ip=trigger_ip, detail=f"会话={self.active_session_name}, 候选={plan_desc}")
            self._start_task = asyncio.create_task(self._deploy_flow(candidates))
            return {"accepted": True, "state": self.state.value, "message": "已提交启动任务"}

    def _candidate_for_adopted_session(
        self, session_item: dict[str, str], cfg: AppConfig, candidates: list[FallbackTarget]
    ) -> FallbackTarget | None:
        hw = (session_item.get("hardware") or "").strip().upper()
        shape = (session_item.get("shape") or "").strip().lower()
        if hw not in ("G4", "H100", "A100", "L4", "T4"):
            return None
        mapped_gpu = ("A100_80G" if "high" in shape else "A100_40G") if hw == "A100" else hw

        for cand in candidates:
            if cand.gpu_type == mapped_gpu:
                normalized, _ = self._normalize_a100_candidate(cand)
                return normalized
        if hw == "A100":
            for cand in candidates:
                if cand.gpu_type.startswith("A100"):
                    normalized, _ = self._normalize_a100_candidate(cand)
                    return normalized

        profile = GPU_OPTIMAL_PROFILES.get(mapped_gpu, {})
        default_engine = str(profile.get("default_engine") or "llama_cpp_gguf")
        params = dict(profile.get(default_engine) or {})
        hf_repo = (
            "slugger2333/Qwen4-35B-A3B-FP8-Abliterated"
            if default_engine == "vllm_fp8"
            else "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF"
        )
        return FallbackTarget(
            enabled=True,
            gpu_type=mapped_gpu,  # type: ignore[arg-type]
            engine=default_engine,  # type: ignore[arg-type]
            high_ram=bool(params.get("high_ram", False)),
            hf_repo=hf_repo,
            model_file=str(params.get("model_file") or cfg.model_file),
            model_alias=cfg.model_alias,
            context_size=int(params.get("context_size") or 32768),
            kv_cache_dtype=str(params.get("kv_cache_dtype") or "auto"),  # type: ignore[arg-type]
            gpu_memory_utilization=float(params.get("gpu_memory_utilization") or 0.90),
            max_num_seqs=int(params.get("max_num_seqs") or 4),
            enable_mtp=bool(params.get("enable_mtp", True)),
            parallel_slots=int(params.get("parallel_slots") or 2),
            offload_ngram_cpu=bool(params.get("offload_ngram_cpu", True)),
            enable_vision=bool(params.get("enable_vision", cfg.enable_vision)),
            mmproj_file=str(params.get("mmproj_file") or cfg.mmproj_file),
        )

    async def adopt_session_background(self, target: str, *, trigger_ip: str = "system") -> dict[str, Any]:
        """Adopt an already-running GPU Colab session (e.g., allocated via Web UI) and deploy model on it."""
        async with self._lock:
            if self.state in (RuntimeState.PROVISIONING, RuntimeState.DEPLOYING, RuntimeState.RUNNING):
                return {"accepted": False, "state": self.state.value, "message": f"当前状态为 {self.state.value}，无法接管"}
            if self.state == RuntimeState.STOPPING:
                return {"accepted": False, "state": self.state.value, "message": "正在停机中，请稍候再试"}

            cfg = self.store.config
            self._sync_runner_proxy(cfg)
            if not self.runner.find_binary():
                return {"accepted": False, "state": self.state.value, "message": "未检测到 colab CLI"}

            budget_err = await self._check_cu_budget_before_start(cfg, trigger_ip)
            if budget_err:
                return {"accepted": False, "state": self.state.value, "message": budget_err}

            sessions = await self.list_colab_sessions(force=True)
            matched = next(
                (s for s in sessions if s.get("endpoint") == target or (s.get("name") not in ("", "?") and s.get("name") == target)),
                None,
            )
            candidates, _ = self._build_deploy_candidates(cfg)
            cand = self._candidate_for_adopted_session(matched, cfg, candidates) if matched else None
            if not matched or not cand:
                return {
                    "accepted": False,
                    "state": self.state.value,
                    "message": "未找到可接管的活跃 GPU 会话（CPU 会话无法部署大模型推理）",
                }

            self.last_error = ""
            if trigger_ip != "auto_recover":
                self._auto_recovery_count = 0
                self._engine_heal_count = 0
                self.clear_upgrade_cooldowns()
            self.upstream_url = None
            self.gpu_info = {}
            self.live_metrics = {}
            self.active_session_name = cfg.colab_session_name
            self.active_gpu_type = cand.gpu_type
            self.active_engine = cand.engine
            self.active_model_alias = cand.model_alias
            self._set_state(RuntimeState.PROVISIONING, f"接管现有 {cand.gpu_type} 会话")
            self._save_runtime_state()

            self.log(f"准备接管现有 Colab 会话 '{matched['endpoint']}' ({cand.gpu_type} / {cand.engine}) ...")
            self._audit_op(
                "runtime.adopt_requested",
                ip=trigger_ip,
                detail=f"endpoint={matched['endpoint']}, gpu={cand.gpu_type}, engine={cand.engine}",
            )
            self._start_task = asyncio.create_task(self._deploy_flow([cand], adopt_endpoint=matched["endpoint"]))
            return {"accepted": True, "state": self.state.value, "message": f"已开始接管 {cand.gpu_type} 会话并部署"}

    def _resolve_target_for_active_gpu(self, cfg: AppConfig) -> FallbackTarget:
        active_gpu = self.active_gpu_type or cfg.gpu_type
        if cfg.gpu_type == active_gpu:
            target = FallbackTarget(
                enabled=True,
                gpu_type=cfg.gpu_type,
                engine=cfg.engine,
                high_ram=cfg.high_ram,
                hf_repo=cfg.hf_repo,
                model_file=cfg.model_file,
                model_alias=cfg.model_alias,
                context_size=cfg.context_size,
                kv_cache_dtype=cfg.kv_cache_dtype,
                gpu_memory_utilization=cfg.gpu_memory_utilization,
                max_num_seqs=cfg.max_num_seqs,
                enable_mtp=cfg.enable_mtp,
                parallel_slots=cfg.parallel_slots,
                offload_ngram_cpu=cfg.offload_ngram_cpu,
                enable_vision=cfg.enable_vision,
                mmproj_file=cfg.mmproj_file,
            )
            normalized, _ = self._normalize_a100_candidate(target)
            return normalized
        for item in cfg.fallback_chain:
            if item.gpu_type == active_gpu:
                normalized, _ = self._normalize_a100_candidate(item)
                return normalized
        synthetic = self._candidate_for_adopted_session(
            {"hardware": "A100" if active_gpu.startswith("A100") else active_gpu, "shape": "High-RAM" if active_gpu == "A100_80G" else "Standard"},
            cfg,
            [],
        )
        if synthetic is not None:
            return synthetic
        raise RuntimeError(f"无法解析当前显卡 {active_gpu} 的配置参数")

    async def redeploy_current_background(self, *, trigger_ip: str = "system") -> dict[str, Any]:
        """Redeploy model in-place on the active GPU session without tearing down the VM."""
        async with self._lock:
            if self.state != RuntimeState.RUNNING or not self.active_session_name:
                return {"accepted": False, "state": self.state.value, "message": "仅在 RUNNING 状态下支持原地重载参数"}

            cfg = self.store.config
            await self._cancel_upgrade_and_drains(cfg)
            self._sync_runner_proxy(cfg)
            cand = self._resolve_target_for_active_gpu(cfg)
            self.last_error = ""
            self._in_place_redeploying = True
            self._set_state(RuntimeState.DEPLOYING, "redeploying")
            self._save_runtime_state()
            self.log(
                f"正在原地重载配置到现有会话 '{self.active_session_name}' "
                f"({cand.gpu_type} / {cand.engine} / ctx={cand.context_size} / mtp={cand.enable_mtp}) ..."
            )
            self._audit_op(
                "runtime.redeploy_requested",
                ip=trigger_ip,
                detail=f"会话={self.active_session_name}, gpu={cand.gpu_type}, engine={cand.engine}, ctx={cand.context_size}",
            )
            self._start_task = asyncio.create_task(self._redeploy_in_place(cand))
            return {"accepted": True, "state": self.state.value, "message": "已提交原地重载任务（不释放当前 GPU）"}

    async def _save_remote_kv_slot_unlocked(self, cfg: AppConfig, *, slot_filename: str | None = None) -> None:
        """Persist warmest llama.cpp KV slot to disk/Drive before stopping or redeploying."""
        if (
            not cfg.enable_kv_slot_persistence
            or self.active_engine != "llama_cpp_gguf"
            or not self.active_session_name
            or not self.upstream_api_key
        ):
            return
        try:
            cand = self._resolve_target_for_active_gpu(cfg)
            active_model = str(self.gpu_info.get("model_file") or "")
            eff_model = active_model if active_model.endswith(".gguf") else cand.model_file
            slot_fn = slot_filename or build_llama_slot_filename(eff_model, cand.context_size)
        except Exception:
            return

        script_path: Path | None = None
        try:
            script_path = self._write_temp_script(
                render_slot_save_script(
                    self.upstream_api_key,
                    slot_fn,
                    enable_drive_cache=cfg.enable_drive_cache,
                    drive_cache_dir=cfg.drive_cache_dir,
                    drive_rclone_token=cfg.drive_rclone_token,
                )
            )

            res = await self.runner.run_command(
                [*self._auth_args(cfg), "exec", "-s", self.active_session_name, "-f", str(script_path), "--timeout", "15"],
                timeout=18.0,
            )
            if res.returncode == 0 and "QWEN4_SLOT_SAVED:" in res.stdout:
                self.log(f"已将热 KV 缓存槽位快照保存至磁盘/云盘 ({slot_fn})")
        except Exception as exc:
            self.log(f"停机前保存 KV 槽位缓存跳过: {exc}")
        finally:
            if script_path and script_path.exists():
                try:
                    script_path.unlink()
                except Exception:
                    pass

    async def _save_remote_kv_slot_if_needed(self, cfg: AppConfig) -> None:
        if (
            not cfg.enable_kv_slot_persistence
            or self.active_engine != "llama_cpp_gguf"
            or not self.active_session_name
            or not self.upstream_api_key
        ):
            return
        async with self._metrics_lock:
            await self._save_remote_kv_slot_unlocked(cfg)

    async def _redeploy_in_place(self, cand: FallbackTarget) -> None:
        cfg = self.store.config
        self._sync_runner_proxy(cfg)
        auth = self._auth_args(cfg)
        session = self.active_session_name or cfg.colab_session_name
        preserved_started_at = self.started_at
        prev_upstream_url = self.upstream_url
        prev_upstream_key = self.upstream_api_key
        prev_gpu_info = dict(self.gpu_info)
        prev_model_alias = self.active_model_alias
        prev_gpu_type = self.active_gpu_type
        prev_engine = self.active_engine
        try:
            async with self._metrics_lock:
                await self._save_remote_kv_slot_unlocked(
                    cfg,
                    slot_filename=build_llama_slot_filename(cand.model_file, cand.context_size) if cand.model_file else None,
                )
                await self._bootstrap_on_allocated_session(cand, cfg, auth, session, preserve_started_at=True)
            if preserved_started_at is not None:
                self.started_at = preserved_started_at
                self._save_runtime_state()
        except asyncio.CancelledError:
            self.log("原地重载任务已被取消")
            raise
        except Exception as exc:
            self.last_error = redact_secrets(f"原地重载失败: {exc}")
            self.log(self.last_error)
            self._audit_op("runtime.redeploy_failed", level="ERROR", detail=self.last_error[:300])
            if prev_upstream_url:
                try:
                    resp = await self._http.get(
                        f"{prev_upstream_url}/health",
                        headers={
                            "Authorization": f"Bearer {prev_upstream_key or ''}",
                            "User-Agent": "Mozilla/5.0 (compatible; ColabController/1.0)",
                        },
                    )
                    if resp.status_code == 200:
                        self.upstream_url = prev_upstream_url
                        self.upstream_api_key = prev_upstream_key
                        self.gpu_info = prev_gpu_info
                        self.active_model_alias = prev_model_alias
                        self.active_gpu_type = prev_gpu_type
                        self.active_engine = prev_engine
                        if preserved_started_at is not None:
                            self.started_at = preserved_started_at
                        self._set_state(RuntimeState.RUNNING, "running")
                        self._save_runtime_state()
                        self.log("远端原推理进程仍健康在线，已自动回滚并保留 RUNNING 状态（避免误停 GPU）")
                        return
                except Exception:
                    pass
            self._last_idle_leak_check_at = time.time()
            self._set_state(RuntimeState.ERROR, "error")
            self._save_runtime_state()
        finally:
            self._in_place_redeploying = False

    def _build_runtime_params(
        self,
        cand: FallbackTarget,
        cfg: AppConfig,
        upstream_api_key: str,
        *,
        force_quick_tunnel: bool = False,
    ) -> dict[str, Any]:
        return {
            "hf_repo": cand.hf_repo,
            "model_file": cand.model_file,
            "hf_token": cfg.effective_hf_token(),
            "upstream_api_key": upstream_api_key,
            "model_alias": cand.model_alias,
            "context_size": cand.context_size,
            "parallel_slots": cand.parallel_slots,
            "offload_ngram_cpu": cand.offload_ngram_cpu,
            "kv_cache_dtype": cand.kv_cache_dtype,
            "gpu_memory_utilization": cand.gpu_memory_utilization,
            "enable_mtp": cand.enable_mtp,
            "max_num_seqs": cand.max_num_seqs,
            "allow_unverified_hf_repo": cfg.allow_unverified_hf_repo,
            "enable_vision": cand.enable_vision,
            "mmproj_file": cand.mmproj_file,
            "enable_drive_cache": cfg.enable_drive_cache,
            "drive_cache_dir": cfg.drive_cache_dir,
            "drive_rclone_token": cfg.drive_rclone_token,
            "cf_tunnel_token": cfg.cf_tunnel_token,
            "cf_tunnel_public_url": cfg.cf_tunnel_public_url,
            "force_quick_tunnel": force_quick_tunnel,
            "enable_kv_slot_persistence": cfg.enable_kv_slot_persistence,
            "slot_filename": build_llama_slot_filename(cand.model_file, cand.context_size),
        }

    async def _run_remote_bootstrap_exec(
        self,
        cand: FallbackTarget,
        cfg: AppConfig,
        auth: list[str],
        session: str,
        upstream_api_key: str,
        *,
        force_quick_tunnel: bool = False,
        on_stage: Callable[[str], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        script_path: Path | None = None
        try:
            if cfg.enable_drive_cache and not cfg.drive_rclone_token:
                if on_stage:
                    on_stage("mounting_drive")
                mount_res = await self.runner.run_command(
                    [*auth, "drivemount", "-s", session, "/content/drive"],
                    timeout=15.0,
                    on_line=on_log,
                )
                mount_out = (mount_res.stdout + "\n" + mount_res.stderr).lower()
                if (
                    mount_res.returncode != 0
                    or "authorization needed" in mount_out
                    or "could not be propagated" in mount_out
                ):
                    if on_log:
                        on_log(
                            "提示：Colab 原生 drivemount 为单实例临时授权，如需永久免重登请在配置中填入一次 rclone Token；"
                            "本次自动使用实例本地高速磁盘"
                        )

            runtime_params = self._build_runtime_params(
                cand,
                cfg,
                upstream_api_key,
                force_quick_tunnel=force_quick_tunnel,
            )
            script_path = self._write_temp_script(render_bootstrap_script(cand.engine, runtime_params))
            exec_cmd = [*auth, "exec", "-s", session, "-f", str(script_path), "--timeout", "600"]
            ready_payload: dict[str, Any] | None = None
            vram_insufficient = False

            def _handle_line(line: str) -> None:
                nonlocal ready_payload, vram_insufficient
                if line.startswith("QWEN4_STAGE:"):
                    st = line.split("QWEN4_STAGE:", 1)[1].strip()
                    if on_stage:
                        on_stage(st)
                elif line.startswith("QWEN4_VRAM_INSUFFICIENT:"):
                    vram_insufficient = True
                    if on_log:
                        on_log(line)
                elif line.startswith("QWEN4_READY_JSON:"):
                    raw_json = line.split("QWEN4_READY_JSON:", 1)[1].strip()
                    ready_payload = json.loads(raw_json)
                    if on_log:
                        on_log("收到远端服务就绪信号！")
                else:
                    if on_log:
                        on_log(line)

            transient_markers = (
                "connection was lost",
                "websocket",
                "hung on background thread",
                "readtimeout",
                "connecttimeout",
                "timed out waiting",
                "connection reset",
                "proxyerror",
                "remoteprotocolerror",
                "sslerror",
                "ssleoferror",
                "tlsv1",
                "certificate verify failed",
                "eof occurred",
                "temporary failure",
                "backend returned http 5",
            )
            max_exec_attempts = 3
            deploy_deadline = time.monotonic() + max(60.0, float(cfg.deploy_timeout_minutes) * 60.0)
            exec_res: CommandResult | None = None
            for attempt in range(1, max_exec_attempts + 1):
                remaining = deploy_deadline - time.monotonic()
                if remaining < 15.0:
                    raise RuntimeError(f"部署总耗时超过 {cfg.deploy_timeout_minutes} 分钟上限，主动中止以防泄漏算力点")
                ready_payload = None
                vram_insufficient = False
                exec_res = await self.runner.run_command(exec_cmd, timeout=remaining, on_line=_handle_line)
                if exec_res.returncode == 0:
                    break
                err_blob = (exec_res.stdout + "\n" + exec_res.stderr).lower()
                is_script_bug = any(
                    marker in exec_res.stdout
                    for marker in (
                        "NameError:",
                        "SyntaxError:",
                        "IndentationError:",
                        "ImportError:",
                        "TypeError:",
                        "ValueError:",
                        "NotImplementedError:",
                        "OutOfMemoryError:",
                        "vLLM failed to start",
                        "llama-server failed to start",
                    )
                )
                is_pre_script_glitch = (
                    (not is_script_bug)
                    and "QWEN4_STAGE:" not in exec_res.stdout
                    and "[remote]" not in exec_res.stdout
                    and "appears to be lost" not in err_blob
                )
                is_transient = (not vram_insufficient) and (not is_script_bug) and (
                    any(marker in err_blob for marker in transient_markers) or is_pre_script_glitch
                )
                if is_transient and attempt < max_exec_attempts and (deploy_deadline - time.monotonic()) >= 30.0:
                    if on_log:
                        on_log(
                            f"检测到远端内核通道瞬时断连，保留当前 GPU 实例并在 3s 后原地重连重试 (第 {attempt}/{max_exec_attempts} 次)..."
                        )
                    await asyncio.sleep(3.0)
                    continue
                break

            assert exec_res is not None
            if exec_res.returncode != 0:
                prefix = "VRAM_INSUFFICIENT: " if vram_insufficient else ""
                combined_lines = [ln.strip() for ln in (exec_res.stdout + "\n" + exec_res.stderr).splitlines() if ln.strip()]
                detail_hint = ""
                if combined_lines:
                    meaningful = _extract_meaningful_error_line(combined_lines)
                    detail_hint = f": {redact_secrets(meaningful)[:280]}"
                raise RuntimeError(f"{prefix}远端部署脚本执行失败 (exit={exec_res.returncode}){detail_hint}")
            if not ready_payload or not ready_payload.get("tunnel_url"):
                raise RuntimeError("部署完成但未获取到隧道地址 (QWEN4_READY_JSON)")

            validated_url = self._validate_tunnel_url(str(ready_payload["tunnel_url"]))
            return {
                "validated_url": validated_url,
                "gpu_info": {
                    "engine": ready_payload.get("engine", cand.engine),
                    "gpu_name": ready_payload.get("gpu_name", ""),
                    "vram_gb": ready_payload.get("vram_gb", 0.0),
                    "ram_gb": ready_payload.get("ram_gb", 0.0),
                    "disk_free_gb": ready_payload.get("disk_free_gb", 0.0),
                    "model_file": ready_payload.get("model_file", ""),
                    "requested_gpu": cand.gpu_type,
                    "vision_enabled": bool(ready_payload.get("vision_enabled", cand.engine == "vllm_fp8")),
                    "drive_cache_used": bool(ready_payload.get("drive_cache_used", False)),
                    "kv_cache_dtype": str(ready_payload.get("kv_cache_dtype") or ""),
                },
            }
        finally:
            if script_path and script_path.exists():
                try:
                    script_path.unlink()
                except Exception:
                    pass

    async def _bootstrap_on_allocated_session(
        self,
        cand: FallbackTarget,
        cfg: AppConfig,
        auth: list[str],
        session: str,
        *,
        preserve_started_at: bool = False,
    ) -> None:
        self.active_gpu_type = cand.gpu_type
        self.active_engine = cand.engine
        self.active_model_alias = cand.model_alias
        self._set_state(RuntimeState.DEPLOYING, "installing")
        now_ts = time.time()
        if not (preserve_started_at and self.started_at is not None):
            self.started_at = now_ts
        self.last_activity_at = now_ts
        up_key = f"sk-up-{secrets.token_urlsafe(18)}"
        self.upstream_api_key = up_key
        self._save_runtime_state()

        if cfg.enable_drive_cache:
            if cfg.drive_rclone_token:
                self.log("已启用 Google Drive 免登持久化缓存 (rclone 直连)，无需临时浏览器授权")
            else:
                self.log("正在尝试挂载 Google Drive 持久化缓存目录...")

        engine_label = "vLLM (原生 FP8)" if cand.engine == "vllm_fp8" else "llama.cpp (GGUF)"
        self.log(f"正在远端部署并启动 {engine_label}（{cand.hf_repo}）...")

        def _on_stage(st: str) -> None:
            self.stage = st
            self._save_runtime_state()

        res = await self._run_remote_bootstrap_exec(
            cand,
            cfg,
            auth,
            session,
            up_key,
            force_quick_tunnel=False,
            on_stage=_on_stage,
            on_log=self.log,
        )
        self.upstream_url = res["validated_url"]
        self.gpu_info = res["gpu_info"]
        raw_engine = str(self.gpu_info.get("engine") or cand.engine)
        actual_engine = (
            "llama_cpp_gguf"
            if (cand.engine == "vllm_fp8" and raw_engine == "llama_cpp_gguf")
            else cand.engine
        )
        self.active_engine = actual_engine
        self._vllm_cache_baseline = self._empty_vllm_cache_baseline()
        self.last_activity_at = time.time()
        self._last_upgrade_attempt_at = time.time()
        self._consecutive_health_failures = 0
        self._set_state(RuntimeState.RUNNING, "running")
        self._save_runtime_state()
        engine_label = "vLLM (原生 FP8)" if actual_engine == "vllm_fp8" else "llama.cpp (GGUF)"
        if actual_engine != cand.engine:
            self.log(f"部署完成（已原地兼容切换为 {engine_label}），GPU={self.gpu_info.get('gpu_name')}，服务已就绪！")
        else:
            self.log(f"部署完成，服务已就绪！GPU={self.gpu_info.get('gpu_name')}，引擎={engine_label}")
        self._audit_op(
            "runtime.started",
            detail=f"会话={session}, 配置卡={cand.gpu_type}, 实际GPU={self.gpu_info.get('gpu_name')}, 引擎={actual_engine}",
        )
        self.notify(
            "runtime.started",
            "GPU 实例已上线就绪",
            f"GPU: {self.gpu_info.get('gpu_name') or cand.gpu_type} | 引擎: {engine_label} | 上下文: {cand.context_size}",
        )
        await self.check_cli_auth(force=True)
        await self.list_colab_sessions(force=True)
        await self.poll_remote_metrics()

    async def _try_adopt_and_bootstrap(
        self,
        candidates: list[FallbackTarget],
        cfg: AppConfig,
        auth: list[str],
        session: str,
        *,
        explicit_endpoint: str | None = None,
    ) -> bool:
        sessions = await self.list_colab_sessions(force=True)
        for item in sessions:
            ep = item.get("endpoint", "")
            if explicit_endpoint and ep != explicit_endpoint:
                continue
            cand = self._candidate_for_adopted_session(item, cfg, candidates)
            if not cand:
                continue
            self.log(f"检测到可用 GPU 会话 {ep} ({cand.gpu_type})，正在绑定为 '{session}' 并接管部署 ...")
            if hasattr(self.runner, "bind_remote_endpoint"):
                bind_res = await self.runner.bind_remote_endpoint(ep, session, auth_mode=cfg.colab_auth_mode)
                if bind_res.returncode != 0:
                    raise RuntimeError(f"接管会话 {ep} 失败: {bind_res.stdout or bind_res.stderr}")
            await self._bootstrap_on_allocated_session(cand, cfg, auth, session)
            return True
        if explicit_endpoint:
            raise RuntimeError(f"目标会话 {explicit_endpoint} 已不存在或已释放")
        return False

    async def _deploy_flow(
        self, candidates: list[FallbackTarget], *, adopt_endpoint: str | None = None
    ) -> None:
        cfg = self.store.config
        self._sync_runner_proxy(cfg)
        auth = self._auth_args(cfg)
        session = self.active_session_name or cfg.colab_session_name
        errors_summary: list[str] = []

        try:
            if adopt_endpoint or cfg.adopt_existing_gpu_session:
                if await self._try_adopt_and_bootstrap(
                    candidates, cfg, auth, session, explicit_endpoint=adopt_endpoint
                ):
                    return

            max_rounds = 1 if adopt_endpoint else max(1, cfg.max_allocation_rounds)
            interval_s = max(2, cfg.retry_round_interval_seconds)

            for round_idx in range(1, max_rounds + 1):
                if round_idx > 1 and cfg.adopt_existing_gpu_session:
                    if await self._try_adopt_and_bootstrap(candidates, cfg, auth, session):
                        return

                errors_summary.clear()
                for idx, cand in enumerate(candidates):
                    self.active_gpu_type = cand.gpu_type
                    self.active_engine = cand.engine
                    self.active_model_alias = cand.model_alias
                    self._set_state(
                        RuntimeState.PROVISIONING,
                        f"抢卡中 (第{round_idx}/{max_rounds}轮 · {cand.gpu_type})",
                    )
                    self._save_runtime_state()

                    try:
                        self.log(f"清理可能残留的同名会话 {session} ...")
                        await self.runner.run_command([*auth, "stop", "-s", session], timeout=20.0)

                        cli_gpu, use_high_mem = _resolve_cli_gpu(cand.gpu_type, cand.high_ram)
                        new_cmd = [*auth, "new", "-s", session, "--gpu", cli_gpu]
                        if use_high_mem:
                            new_cmd.append("--high-mem")

                        self.log(
                            f"[第{round_idx}/{max_rounds}轮 · {idx + 1}/{len(candidates)}] 正在申请 Colab GPU: {cand.gpu_type} "
                            f"(--gpu {cli_gpu}{' --high-mem' if use_high_mem else ''}) ..."
                        )
                        res = await self.runner.run_command(new_cmd, timeout=90.0, on_line=self.log)
                        if res.returncode != 0 and use_high_mem:
                            err_lower = (res.stdout + "\n" + res.stderr).lower()
                            if "rejected accelerator" in err_lower or "400" in err_lower or "shape" in err_lower:
                                self.log(f"{cand.gpu_type} 不支持 --high-mem 形态，自动去掉 --high-mem 重试 ...")
                                retry_cmd = [*auth, "new", "-s", session, "--gpu", cli_gpu]
                                res = await self.runner.run_command(retry_cmd, timeout=90.0, on_line=self.log)
                        if res.returncode != 0:
                            raise RuntimeError(f"colab new 失败 (exit={res.returncode}): {res.stdout or res.stderr}")

                        await self._bootstrap_on_allocated_session(cand, cfg, auth, session)
                        return

                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        err_msg = str(exc)
                        errors_summary.append(f"{cand.gpu_type}: {err_msg}")
                        self.log(f"候选 {cand.gpu_type} ({cand.engine}) 启动失败: {err_msg}")

                        # Always release half-allocated VM before moving to next fallback or failing
                        try:
                            stop_res = await self.runner.run_command([*auth, "stop", "-s", session], timeout=20.0)
                            if stop_res.returncode != 0:
                                stray_sessions = await self.list_colab_sessions(force=True)
                                for item in stray_sessions:
                                    ep = (item.get("endpoint") or "").strip()
                                    nm = (item.get("name") or "").strip()
                                    target_ep = nm if (nm and nm != "?") else ep
                                    if target_ep:
                                        await self.runner.run_command([*auth, "stop", "-s", target_ep], timeout=20.0)
                            if self.started_at is not None:
                                self._commit_session_usage("deploy_failed")
                        except Exception:
                            pass

                        if idx + 1 < len(candidates):
                            nxt = candidates[idx + 1]
                            self.log(f"自动回退到下一顺位显卡: {nxt.gpu_type} ({nxt.engine}) ...")
                            self._audit_op(
                                "runtime.fallback",
                                level="WARN",
                                detail=f"第{round_idx}轮 {cand.gpu_type} 不可用 ({err_msg[:100]}) -> 切换为 {nxt.gpu_type} ({nxt.engine})",
                            )
                            self.notify(
                                "runtime.fallback",
                                "显卡无库存自动回退",
                                f"第 {round_idx} 轮 {cand.gpu_type} 不可用 -> 尝试 {nxt.gpu_type} ({nxt.engine})",
                            )
                            continue

                if round_idx < max_rounds:
                    jitter = random.randint(0, 2) if interval_s >= 10 else 0
                    wait_total = interval_s + jitter
                    self.log(
                        f"第 {round_idx}/{max_rounds} 轮暂未抢到空闲显卡，{wait_total}s 后自动开始第 {round_idx + 1} 轮抢卡..."
                    )
                    for rem in range(wait_total, 0, -1):
                        self.stage = f"排队等待第{round_idx + 1}/{max_rounds}轮 ({rem}s)"
                        await asyncio.sleep(1.0)

            raise RuntimeError(" | ".join(errors_summary))

        except asyncio.CancelledError:
            self.log("启动任务已被取消")
            raise
        except Exception as exc:
            err_text = str(exc)
            if "HTTP 503" in err_text or " 503 " in err_text or "503" in err_text:
                hint = (
                    "提示：当前时段所有候选显卡均暂时无库存 (HTTP 503)。"
                    "可尝试：1) 在配置中填写美区代理 (Colab CLI 代理) 切换北美大容量 GPU 池；"
                    "2) 在回退链末尾添加 T4 保底；3) 直接在 Colab 网页端连接任意 GPU 后，于「Colab 活跃会话」点击「接管部署」。"
                )
                self.log(hint)
                err_text = f"{err_text} | {hint}"
            self.last_error = redact_secrets(err_text)
            self.log(f"所有部署候选均失败: {self.last_error}")
            self._set_state(RuntimeState.ERROR, "error")
            self.active_session_name = None
            self.active_gpu_type = None
            self.active_engine = None
            self.active_model_alias = None
            self._save_runtime_state()
            self._audit_op("runtime.start_failed", level="ERROR", detail=self.last_error[:300])
            self.notify("runtime.start_failed", "所有抢卡轮次均失败", self.last_error[:240])

    def _commit_session_usage(self, reason: str) -> None:
        if self.started_at is None:
            return
        now = time.time()
        elapsed = max(0.0, now - self.started_at)
        cu = self._estimate_cu(elapsed)
        self.store.record_session_usage(elapsed, cu, reason, now)
        self.started_at = None

    def _estimate_cu(self, elapsed_seconds: float) -> float:
        cfg = self.store.config
        live_rate = self._account_usage.get("live_usage_rate")
        if self.state in (RuntimeState.RUNNING, RuntimeState.STOPPING) and live_rate and live_rate > 0:
            rate = float(live_rate)
        else:
            gpu_key = self.active_gpu_type or cfg.gpu_type
            rate = cfg.cu_rates.get(gpu_key, 5.0)
        return (elapsed_seconds / 3600.0) * rate

    async def stop(self, reason: str = "manual", *, trigger_ip: str = "system") -> dict[str, Any]:
        async with self._lock:
            if self.state == RuntimeState.STOPPED:
                return {"stopped": True, "state": self.state.value, "message": "服务已处于停机状态"}

            if self._start_task and not self._start_task.done():
                self._start_task.cancel()
                try:
                    await self._start_task
                except (asyncio.CancelledError, Exception):
                    pass

            was_running = self.state == RuntimeState.RUNNING
            cfg = self.store.config
            await self._cancel_upgrade_and_drains(cfg)
            self._sync_runner_proxy(cfg)
            if was_running and reason != "upstream_unreachable":
                await self._save_remote_kv_slot_if_needed(cfg)

            self._set_state(RuntimeState.STOPPING, "stopping")
            session = self.active_session_name or cfg.colab_session_name
            self.log(f"正在关闭 Colab 会话 '{session}' (原因: {reason}) ...")

            res = await self.runner.run_command([*self._auth_args(cfg), "stop", "-s", session], timeout=30.0)
            if res.returncode != 0:
                self.log(f"colab stop 返回非零状态 ({res.returncode}): {res.stdout or res.stderr}")

            base = cfg.colab_session_name[:44]
            alt_slot = base if session == f"{base}-up" else f"{base}-up"
            if alt_slot and alt_slot != session:
                cached_names = {(it.get("name") or "").strip() for it in self._sessions_cache.get("items", [])}
                if alt_slot in cached_names:
                    await self._stop_extra_session_verified(alt_slot, cfg, reason_tag="停机清理对偶副槽")

            self._commit_session_usage(reason)
            self.upstream_url = None
            self.upstream_api_key = None
            self.last_activity_at = None
            self.active_requests = 0
            self._inflight_by_session.clear()
            self.clear_upgrade_cooldowns()
            self.active_session_name = None
            self.active_gpu_type = None
            self.active_engine = None
            self.active_model_alias = None
            self.gpu_info = {}
            self.live_metrics = {}
            self._set_state(RuntimeState.STOPPED, "idle")
            self._save_runtime_state()
            self.log(f"已释放 Colab GPU 资源 (原因: {reason})")
            self._audit_op("runtime.stopped", ip=trigger_ip, detail=f"会话={session}, 原因={reason}")
            self.notify("runtime.stopped", "Colab 实例已停机释放", f"会话={session} | 原因={reason}")
            await self.check_cli_auth(force=True)
            await self.list_colab_sessions(force=True)
            return {"stopped": True, "state": self.state.value, "message": f"已停机 ({reason})"}

    async def poll_remote_metrics(self) -> dict[str, Any]:
        """Collect CPU, RAM, disk, GPU utilization, VRAM, temperature, and power from active VM."""
        if self.state != RuntimeState.RUNNING or not self.active_session_name:
            return {}
        if self._metrics_lock.locked():
            return dict(self.live_metrics)

        async with self._metrics_lock:
            cfg = self.store.config
            self._sync_runner_proxy(cfg)
            session = self.active_session_name
            script_path: Path | None = None
            try:
                script_path = self._write_temp_script(render_metrics_probe_script(self.upstream_api_key or ""))

                res = await self.runner.run_command(
                    [*self._auth_args(cfg), "exec", "-s", session, "-f", str(script_path), "--timeout", "15"],
                    timeout=20.0,
                )
                if res.returncode == 0:
                    for line in res.stdout.splitlines():
                        if line.startswith("QWEN4_METRICS_JSON:"):
                            raw = line.split("QWEN4_METRICS_JSON:", 1)[1].strip()
                            parsed = json.loads(raw)
                            prev_m = self.live_metrics or {}
                            for keep_k in ("engine_cache_hit_rate", "kv_cache_dtype", "kv_cache_max_tokens"):
                                if parsed.get(keep_k) is None and prev_m.get(keep_k) is not None:
                                    parsed[keep_k] = prev_m[keep_k]
                            self.live_metrics = parsed
                            break
            except Exception:
                pass
            finally:
                if script_path and script_path.exists():
                    try:
                        script_path.unlink()
                    except Exception:
                        pass
            return dict(self.live_metrics)

    async def list_colab_sessions(self, *, force: bool = False) -> list[dict[str, str]]:
        now = time.time()
        if not force and (now - self._sessions_cache["updated_at"] < 20.0):
            return list(self._sessions_cache["items"])

        cfg = self.store.config
        self._sync_runner_proxy(cfg)
        res = await self.runner.run_command([*self._auth_args(cfg), "sessions"], timeout=12.0)
        if res.returncode == 0:
            items = parse_sessions_output(res.stdout)
            self._sessions_cache = {"items": items, "updated_at": time.time()}
        return list(self._sessions_cache["items"])

    async def stop_colab_session(self, target: str, *, trigger_ip: str = "system") -> dict[str, Any]:
        """Stop a specific Colab session (by name or endpoint)."""
        if self.active_session_name and target == self.active_session_name and self.state != RuntimeState.STOPPED:
            return await self.stop(reason="manual_session_stop", trigger_ip=trigger_ip)

        cfg = self.store.config
        self._sync_runner_proxy(cfg)
        res = await self.runner.run_command([*self._auth_args(cfg), "stop", "-s", target], timeout=30.0)
        self._audit_op(
            "session.stopped",
            ip=trigger_ip,
            level="INFO" if res.returncode == 0 else "WARN",
            detail=f"目标会话={target}, rc={res.returncode}",
        )
        await self.list_colab_sessions(force=True)
        await self.check_cli_auth(force=True)
        return {
            "ok": res.returncode == 0,
            "message": "已终止目标会话" if res.returncode == 0 else (res.stdout or res.stderr or "终止失败"),
        }

    async def stop_all_colab_sessions(self, *, trigger_ip: str = "system") -> dict[str, Any]:
        """Force-terminate both the managed session and all server-side/orphan Colab sessions."""
        if trigger_ip == "orphan_guard" and self.state not in (RuntimeState.STOPPED, RuntimeState.ERROR):
            return {"ok": False, "stopped_count": 0, "message": "实例已进入受控流程，跳过孤儿清理"}
        if self.state != RuntimeState.STOPPED and not (
            trigger_ip in ("orphan_guard", "deploy_watchdog") and self.state == RuntimeState.ERROR
        ):
            await self.stop(reason="manual_stop_all", trigger_ip=trigger_ip)

        cfg = self.store.config
        self._sync_runner_proxy(cfg)
        sessions = await self.list_colab_sessions(force=True)
        stopped_count = 0
        for item in sessions:
            name = (item.get("name") or "").strip()
            ep = (item.get("endpoint") or "").strip()
            target = name if (name and name != "?") else ep
            if not target:
                continue
            res = await self.runner.run_command([*self._auth_args(cfg), "stop", "-s", target], timeout=30.0)
            if res.returncode == 0:
                stopped_count += 1

        self._alerted_stray_endpoints.clear()
        await self.list_colab_sessions(force=True)
        await self.check_cli_auth(force=True)
        self._audit_op(
            "session.stopped_all",
            level="WARN",
            ip=trigger_ip,
            detail=f"一键清理全部活跃实例，处理会话数={stopped_count}",
        )
        self.log(f"已执行全量会话清理，共终止 {stopped_count} 个服务端活跃实例")
        return {
            "ok": True,
            "stopped_count": stopped_count,
            "message": f"已清理全部活跃实例（共处理 {stopped_count} 个会话）",
        }

    def _compute_stray_warning(self) -> str:
        sessions = self._sessions_cache["items"]
        live_rate = float(self._account_usage.get("live_usage_rate") or 0.0)
        assign_cnt = int(self._account_usage.get("active_assignments") or 0)
        if self.state == RuntimeState.STOPPED:
            if sessions or assign_cnt > 0 or live_rate > 0:
                cnt = max(len(sessions), assign_cnt, 1)
                return (
                    f"检测到账号下有 {cnt} 个未受控 Colab 实例仍在运行（实时费率 {live_rate:.2f} CU/h），"
                    "如非手动使用请及时接管或点击「全部终止」防止漏扣算力点"
                )
        elif self.state == RuntimeState.RUNNING:
            managed_cnt = len(
                {s for s in (self.active_session_name, self.upgrading_session_name, *self._draining_sessions) if s}
            )
            if len(sessions) > max(1, managed_cnt):
                return (
                    f"除当前受管推理会话外，账号下还存在 {len(sessions) - max(1, managed_cnt)} 个额外活跃会话（总费率 {live_rate:.2f} CU/h）"
                )
        return ""

    async def fetch_remote_engine_logs(self, *, lines: int = 120) -> dict[str, Any]:
        """Fetch tail lines of remote inference engine & cloudflared logs on demand."""
        if not self.active_session_name or self.state == RuntimeState.STOPPED:
            return {"ok": False, "detail": "当前无运行中的受管会话", "content": ""}

        cfg = self.store.config
        self._sync_runner_proxy(cfg)
        session = self.active_session_name
        script_path: Path | None = None
        async with self._metrics_lock:
            if not self.active_session_name or self.state == RuntimeState.STOPPED:
                return {"ok": False, "detail": "当前无运行中的受管会话", "content": ""}
            try:
                script_path = self._write_temp_script(render_engine_log_tail_script(lines))

                res = await self.runner.run_command(
                    [*self._auth_args(cfg), "exec", "-s", session, "-f", str(script_path), "--timeout", "12"],
                    timeout=16.0,
                )
                if res.returncode == 0:
                    for raw in res.stdout.splitlines():
                        if raw.startswith("QWEN4_REMOTE_LOGS_JSON:"):
                            data = json.loads(raw.split("QWEN4_REMOTE_LOGS_JSON:", 1)[1].strip())
                            eng_file = data.get("engine_file") or "未找到引擎日志文件"
                            eng_tail = redact_secrets(str(data.get("engine_tail") or "（日志暂无内容）"))
                            tun_tail = redact_secrets(str(data.get("tunnel_tail") or ""))
                            blocks = [f"=== 远端主引擎日志 ({eng_file}) ===", eng_tail]
                            if tun_tail:
                                blocks.extend(["", "=== Cloudflared 隧道日志 (最近 25 行) ===", tun_tail])
                            return {
                                "ok": True,
                                "engine_file": eng_file,
                                "content": "\n".join(blocks),
                            }
                return {"ok": False, "detail": f"拉取远端日志失败 (exit={res.returncode})", "content": ""}
            except Exception as exc:
                return {"ok": False, "detail": f"拉取远端日志异常: {exc}", "content": ""}
            finally:
                if script_path and script_path.exists():
                    try:
                        script_path.unlink()
                    except Exception:
                        pass

    def touch_activity(self, *, force_persist: bool = False) -> None:
        now = time.time()
        self.last_activity_at = now
        if self.state == RuntimeState.RUNNING and self.active_session_name:
            if force_persist or (now - self._last_state_flush_at >= 15.0):
                self._save_runtime_state()

    def is_idle_auto_stop_active(self, cfg: AppConfig | None = None) -> bool:
        c = cfg or self.store.config
        return bool(c.idle_auto_stop_enabled and c.idle_timeout_minutes > 0)

    def set_idle_auto_stop(
        self,
        enabled: bool,
        *,
        idle_timeout_minutes: int | None = None,
        trigger_ip: str = "system",
    ) -> dict[str, Any]:
        """Hot-toggle idle auto-stop at runtime without restarting the model."""
        cfg = self.store.config
        target_min = idle_timeout_minutes
        if enabled and target_min is None and cfg.idle_timeout_minutes == 0:
            target_min = 20
        updated = self.store.update_config(
            ConfigUpdate(idle_auto_stop_enabled=enabled, idle_timeout_minutes=target_min)
        )
        if enabled and self.state == RuntimeState.RUNNING:
            self.touch_activity(force_persist=True)
        active_now = self.is_idle_auto_stop_active(updated)
        label = "已热开启" if active_now else "已热关闭（常驻保活中）"
        self.log(f"无调用自动停机{label}（阈值={updated.idle_timeout_minutes} 分钟）")
        self._audit_op(
            "config.idle_auto_stop_toggled",
            ip=trigger_ip,
            detail=f"enabled={active_now}, timeout_min={updated.idle_timeout_minutes}",
        )
        return {
            "ok": True,
            "idle_auto_stop_enabled": active_now,
            "idle_timeout_minutes": updated.idle_timeout_minutes,
            "message": f"无调用自动停机{label}",
        }

    def begin_request(self, session_name: str | None = None) -> str | None:
        target_sess = session_name if session_name is not None else self.active_session_name
        self.active_requests += 1
        if target_sess:
            self._inflight_by_session[target_sess] = self._inflight_by_session.get(target_sess, 0) + 1
        self.touch_activity()
        self.store.increment_requests()
        return target_sess

    def end_request(self, session_name: str | None = None) -> None:
        self.active_requests = max(0, self.active_requests - 1)
        if session_name and session_name in self._inflight_by_session:
            rem = self._inflight_by_session[session_name] - 1
            if rem <= 0:
                self._inflight_by_session.pop(session_name, None)
            else:
                self._inflight_by_session[session_name] = rem
        elif self.active_requests == 0 and not self._draining_sessions:
            self._inflight_by_session.clear()
        self.touch_activity(force_persist=True)

    async def ensure_running_for_request(self, wait_timeout: float = 900.0, *, trigger_ip: str = "api") -> bool:
        if self.state == RuntimeState.RUNNING and self.upstream_url:
            return True
        if not self.store.config.auto_wake_on_request:
            return False

        if self.state in (RuntimeState.STOPPED, RuntimeState.ERROR):
            res = await self.start_background(trigger_ip=trigger_ip)
            if not res.get("accepted") and self.state not in (
                RuntimeState.PROVISIONING,
                RuntimeState.DEPLOYING,
                RuntimeState.RUNNING,
            ):
                return False

        deadline = time.time() + wait_timeout
        while time.time() < deadline:
            if self.state == RuntimeState.RUNNING and self.upstream_url:
                return True
            if self.state in (RuntimeState.ERROR, RuntimeState.STOPPED):
                return False
            await asyncio.sleep(1.0)
        return False

    def start_watchdog(self) -> None:
        if self._watchdog_task is None or self._watchdog_task.done():
            self._watchdog_task = asyncio.create_task(self._watchdog_loop())

    async def shutdown(self) -> None:
        if self._upgrade_task and not self._upgrade_task.done():
            self._upgrade_task.cancel()
            try:
                await self._upgrade_task
            except (asyncio.CancelledError, Exception):
                pass
        for t in list(self._drain_tasks):
            if not t.done():
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
        if self._watchdog_task and not self._watchdog_task.done():
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
        await self._http.aclose()
        self.store.flush_stats()

    def _get_higher_priority_candidates(self, cfg: AppConfig) -> list[FallbackTarget]:
        """Return enabled fallback candidates strictly higher in priority than the current GPU."""
        candidates, _ = self._build_deploy_candidates(cfg)
        if not candidates or not self.active_gpu_type:
            return []
        cur_idx = next(
            (i for i, c in enumerate(candidates) if c.gpu_type == self.active_gpu_type and c.engine == self.active_engine),
            None,
        )
        if cur_idx is None:
            cur_idx = next((i for i, c in enumerate(candidates) if c.gpu_type == self.active_gpu_type), None)
        if cur_idx is not None:
            return list(candidates[:cur_idx])

        cur_tier = _GPU_TIER_ORDER.get(self.active_gpu_type, 0)
        return [c for c in candidates if _GPU_TIER_ORDER.get(c.gpu_type, 0) > cur_tier]

    def _next_shadow_session_name(self, cfg: AppConfig) -> str:
        base = cfg.colab_session_name[:44]
        alt = f"{base}-up"
        return base if self.active_session_name == alt else alt

    def _has_idle_margin_for_upgrade(self, cfg: AppConfig, now: float) -> bool:
        if self.active_requests > 0 or not self.is_idle_auto_stop_active(cfg) or self.last_activity_at is None:
            return True
        idle_elapsed = max(0.0, now - self.last_activity_at)
        limit_sec = float(cfg.idle_timeout_minutes) * 60.0
        return (limit_sec - idle_elapsed) >= 180.0

    async def _stop_extra_session_verified(
        self,
        target_session: str,
        cfg: AppConfig,
        *,
        reason_tag: str = "后台升配",
    ) -> bool:
        """Stop an auxiliary/old Colab session with retries and cloud sessions reconciliation."""
        if not target_session:
            return False
        if self.state not in (RuntimeState.STOPPING, RuntimeState.STOPPED) and target_session == self.active_session_name:
            return False

        auth = self._auth_args(cfg)
        for attempt in range(1, 4):
            res = await self.runner.run_command([*auth, "stop", "-s", target_session], timeout=30.0)
            if res.returncode == 0:
                break
            if attempt < 3:
                await asyncio.sleep(1.5)

        sessions = await self.list_colab_sessions(force=True)
        residual = [it for it in sessions if (it.get("name") or "").strip() == target_session]
        if residual:
            for item in residual:
                ep = (item.get("endpoint") or "").strip()
                tgt = ep or target_session
                await self.runner.run_command([*auth, "stop", "-s", tgt], timeout=30.0)
            sessions = await self.list_colab_sessions(force=True)
            residual = [it for it in sessions if (it.get("name") or "").strip() == target_session]

        if not residual:
            self.log(f"[{reason_tag}] 额外实例 '{target_session}' 已核验彻底停止释放")
            return True

        err_detail = f"[{reason_tag}] 警告：实例 '{target_session}' 多次尝试 stop 后仍在云端列表存活，请及时核查防漏扣"
        self.log(err_detail)
        self._audit_op("runtime.extra_stop_failed", level="ERROR", detail=err_detail)
        self.notify("runtime.extra_stop_failed", "额外 Colab 实例释放异常告警", err_detail)
        return False

    async def _cancel_upgrade_and_drains(self, cfg: AppConfig) -> None:
        # 必须在 cancel 之前先快照所有正在部署或排空中的副槽会话名（防止 finally 清空状态漏停）
        extra_sessions = set(self._draining_sessions)
        if self.upgrading_session_name and self.upgrading_session_name != self.active_session_name:
            extra_sessions.add(self.upgrading_session_name)

        task = self._upgrade_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._upgrade_task = None

        for t in list(self._drain_tasks):
            if not t.done():
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
        self._drain_tasks.clear()

        extra_sessions.update(self._draining_sessions)
        if self.upgrading_session_name and self.upgrading_session_name != self.active_session_name:
            extra_sessions.add(self.upgrading_session_name)

        for sess in sorted(extra_sessions):
            if sess and (self.state in (RuntimeState.STOPPING, RuntimeState.STOPPED) or sess != self.active_session_name):
                await self._stop_extra_session_verified(sess, cfg, reason_tag="中断清理")

        self._draining_sessions.clear()
        self.upgrading_session_name = None
        self.upgrading_target_gpu = None
        self.upgrade_stage = ""
        self._upgrade_started_at = None

    async def _attach_fixed_tunnel_on_active(self, cfg: AppConfig, target_session: str) -> None:
        if not (cfg.cf_tunnel_token and cfg.cf_tunnel_public_url):
            return
        if self.state != RuntimeState.RUNNING or self.active_session_name != target_session:
            return
        fixed_url = cfg.cf_tunnel_public_url.strip().rstrip("/")
        if self.upstream_url == fixed_url:
            return
        auth = self._auth_args(cfg)
        script_path: Path | None = None
        try:
            script_path = self._write_temp_script(
                render_named_tunnel_attach_script(
                    self.upstream_api_key or "",
                    cfg.cf_tunnel_token,
                    fixed_url,
                )
            )
            res = await self.runner.run_command(
                [*auth, "exec", "-s", target_session, "-f", str(script_path), "--timeout", "55"],
                timeout=65.0,
            )
            if res.returncode == 0 and "QWEN4_ATTACHED_TUNNEL:" in res.stdout:
                raw_url = next(
                    (
                        ln.split("QWEN4_ATTACHED_TUNNEL:", 1)[1].strip()
                        for ln in res.stdout.splitlines()
                        if ln.startswith("QWEN4_ATTACHED_TUNNEL:")
                    ),
                    "",
                )
                if raw_url and self.state == RuntimeState.RUNNING and self.active_session_name == target_session:
                    validated = self._validate_tunnel_url(raw_url)
                    self.upstream_url = validated
                    self._save_runtime_state()
                    self.log(f"[后台升配] 已无损挂载固定域名隧道 -> {validated}")
        except Exception as exc:
            self.log(f"[后台升配] 固定域名隧道回切跳过（继续使用临时高速隧道）: {exc}")
        finally:
            if script_path and script_path.exists():
                try:
                    script_path.unlink()
                except Exception:
                    pass

    async def _drain_and_stop_old_session(
        self,
        old_session: str | None,
        old_gpu: str | None,
        *,
        cfg: AppConfig,
        new_session: str,
        attach_fixed_tunnel: bool,
    ) -> None:
        auth = self._auth_args(cfg)
        if old_session and old_session != self.active_session_name:
            self._draining_sessions.add(old_session)
            self._save_runtime_state()
            try:
                inflight = self._inflight_by_session.get(old_session, 0)
                if inflight > 0:
                    self.log(f"[后台升配] 新卡已接管全部新请求，等待旧卡 '{old_session}' ({old_gpu}) 上 {inflight} 个在途请求完成...")
                    deadline = time.monotonic() + 180.0
                    timed_out = True
                    while time.monotonic() < deadline:
                        if self._inflight_by_session.get(old_session, 0) <= 0:
                            timed_out = False
                            break
                        await asyncio.sleep(0.3)
                    if timed_out:
                        self.log(f"[后台升配] 等待旧卡 '{old_session}' 在途排空达 180s 上限，立即强制停止旧卡止损")
                await self._stop_extra_session_verified(old_session, cfg, reason_tag="旧卡排空释放")
                self.log(f"[后台升配] 旧卡 '{old_session}' ({old_gpu}) 在途请求已全部排空并安全释放")
            except asyncio.CancelledError:
                with anyio.CancelScope(shield=True):
                    if old_session != self.active_session_name:
                        await self.runner.run_command([*auth, "stop", "-s", old_session], timeout=20.0)
                raise
            except Exception as exc:
                self.log(f"[后台升配] 释放旧卡 '{old_session}' 时出现告警: {exc}")
            finally:
                self._draining_sessions.discard(old_session)
                self._inflight_by_session.pop(old_session, None)
                self._save_runtime_state()

        if attach_fixed_tunnel:
            await self._attach_fixed_tunnel_on_active(cfg, new_session)

    async def _bootstrap_shadow_session(
        self,
        cand: FallbackTarget,
        cfg: AppConfig,
        auth: list[str],
        shadow_session: str,
        shared_api_key: str,
    ) -> dict[str, Any]:
        def _on_stage(st: str) -> None:
            self.upgrade_stage = f"后台预热 {cand.gpu_type}: {st}"

        milestone_markers = (
            "[remote] Hardware:",
            "[remote] Downloading ",
            "[remote] Pre-downloading",
            "[remote] Download complete",
            "[remote] Launching ",
            "失败原因:",
            "退出摘要:",
            "警告：",
            "原地切换",
            "healthy!",
            "Inference warmup completed",
            "收到远端服务就绪信号",
        )

        def _on_shadow_log(line: str) -> None:
            if any(m in line for m in milestone_markers):
                self.log(f"[影子预热 {cand.gpu_type}] {line}")

        res = await self._run_remote_bootstrap_exec(
            cand,
            cfg,
            auth,
            shadow_session,
            shared_api_key,
            force_quick_tunnel=bool(cfg.cf_tunnel_token and cfg.cf_tunnel_public_url),
            on_stage=_on_stage,
            on_log=_on_shadow_log,
        )
        probe = await self._http.get(
            f"{res['validated_url']}/health",
            headers={
                "Authorization": f"Bearer {shared_api_key}",
                "User-Agent": "Mozilla/5.0 (compatible; ColabController/1.0)",
            },
        )
        if probe.status_code != 200:
            raise RuntimeError(f"影子实例健康探针返回 HTTP {probe.status_code}")
        return res

    async def _background_upgrade_flow(
        self,
        higher_cands: list[FallbackTarget],
        *,
        manual: bool = False,
    ) -> None:
        cfg = self.store.config
        self._sync_runner_proxy(cfg)
        auth = self._auth_args(cfg)
        shadow_session = self._next_shadow_session_name(cfg)
        self.upgrading_session_name = shadow_session
        self._upgrade_started_at = time.time()
        allocated_shadow = False

        try:
            if not manual and higher_cands:
                auto_targets = " -> ".join(c.gpu_type for c in higher_cands)
                self.log(
                    f"[后台升配] 自动探测更高顺位显卡 ({auto_targets})，"
                    f"当前 {self.active_gpu_type} 服务保持零中断..."
                )
            for cand in higher_cands:
                if self.state != RuntimeState.RUNNING or not self.active_session_name:
                    return
                if shadow_session == self.active_session_name:
                    shadow_session = self._next_shadow_session_name(cfg)
                    self.upgrading_session_name = shadow_session

                self.upgrading_target_gpu = cand.gpu_type
                self.upgrade_stage = f"尝试抢更高顺位显卡 {cand.gpu_type}"
                allocated_shadow = False
                try:
                    await self.runner.run_command([*auth, "stop", "-s", shadow_session], timeout=15.0)
                    cli_gpu, use_high_mem = _resolve_cli_gpu(cand.gpu_type, cand.high_ram)
                    new_cmd = [*auth, "new", "-s", shadow_session, "--gpu", cli_gpu]
                    if use_high_mem:
                        new_cmd.append("--high-mem")
                    res = await self.runner.run_command(new_cmd, timeout=90.0)
                    if res.returncode != 0 and use_high_mem:
                        err_lower = (res.stdout + "\n" + res.stderr).lower()
                        if "rejected accelerator" in err_lower or "400" in err_lower or "shape" in err_lower:
                            res = await self.runner.run_command(
                                [*auth, "new", "-s", shadow_session, "--gpu", cli_gpu],
                                timeout=90.0,
                            )
                    if res.returncode != 0:
                        continue

                    allocated_shadow = True
                    self._save_runtime_state()
                    old_gpu_snapshot = self.active_gpu_type or "当前显卡"
                    self.upgrade_stage = f"后台部署预热 {cand.gpu_type}"
                    self.log(
                        f"[后台升配] 已抢到更高顺位显卡 {cand.gpu_type} ({cand.engine})，"
                        f"正在影子会话 '{shadow_session}' 后台部署预热（当前 {old_gpu_snapshot} 服务保持零中断）..."
                    )

                    if self.active_engine == "llama_cpp_gguf" and cand.engine == "llama_cpp_gguf" and cfg.enable_kv_slot_persistence:
                        await self._save_remote_kv_slot_if_needed(cfg)

                    shared_key = self.upstream_api_key or f"sk-up-{secrets.token_urlsafe(18)}"
                    boot_res = await self._bootstrap_shadow_session(cand, cfg, auth, shadow_session, shared_key)

                    if self.state != RuntimeState.RUNNING:
                        raise RuntimeError("主运行状态已变更，放弃本次热切换")

                    old_session = self.active_session_name
                    old_gpu = self.active_gpu_type
                    self._commit_session_usage("hot_upgrade_switch")

                    new_url = boot_res["validated_url"]
                    self.active_session_name = shadow_session
                    self.active_gpu_type = cand.gpu_type
                    raw_engine = str(boot_res["gpu_info"].get("engine") or cand.engine)
                    actual_engine = (
                        "llama_cpp_gguf"
                        if (cand.engine == "vllm_fp8" and raw_engine == "llama_cpp_gguf")
                        else cand.engine
                    )
                    self.active_engine = actual_engine
                    self._vllm_cache_baseline = self._empty_vllm_cache_baseline()
                    self.active_model_alias = cand.model_alias
                    self.upstream_url = new_url
                    self.upstream_api_key = shared_key
                    self.gpu_info = boot_res["gpu_info"]
                    self.started_at = time.time()
                    self.last_activity_at = self.started_at
                    self._last_upgrade_attempt_at = self.started_at
                    self._consecutive_health_failures = 0
                    self._engine_heal_count = 0
                    self._save_runtime_state()
                    allocated_shadow = False

                    engine_label = "vLLM (原生 FP8)" if actual_engine == "vllm_fp8" else "llama.cpp (GGUF)"
                    self.log(
                        f"[后台升配] 已无损热切换至更高顺位显卡: {old_gpu} -> {cand.gpu_type} ({engine_label})，"
                        f"新请求已即时路由到 {self.gpu_info.get('gpu_name') or cand.gpu_type}！"
                    )
                    self._audit_op(
                        "runtime.hot_upgraded",
                        detail=f"无损热升配: {old_gpu}({old_session}) -> {cand.gpu_type}({shadow_session}), 引擎={actual_engine}",
                    )
                    self.notify(
                        "runtime.hot_upgraded",
                        "GPU 无损自动升配完成",
                        f"已从 {old_gpu} 无损热切换至更高顺位 {cand.gpu_type} ({engine_label})",
                    )

                    need_fixed = bool(
                        cfg.cf_tunnel_token
                        and cfg.cf_tunnel_public_url
                        and new_url != cfg.cf_tunnel_public_url.strip().rstrip("/")
                    )
                    await self._drain_and_stop_old_session(
                        old_session,
                        old_gpu,
                        cfg=cfg,
                        new_session=shadow_session,
                        attach_fixed_tunnel=need_fixed,
                    )
                    await self.check_cli_auth(force=True)
                    await self.list_colab_sessions(force=True)
                    await self.poll_remote_metrics()
                    return
                except asyncio.CancelledError:
                    if allocated_shadow and shadow_session != self.active_session_name:
                        try:
                            await self.runner.run_command([*auth, "stop", "-s", shadow_session], timeout=15.0)
                        except Exception:
                            pass
                    raise
                except Exception as exc:
                    cooldown_note = ""
                    if allocated_shadow and self.upgrade_failure_cooldown_seconds > 0:
                        self._upgrade_deploy_cooldown_until[cand.gpu_type] = (
                            time.time() + self.upgrade_failure_cooldown_seconds
                        )
                        cd_min = max(1, int(round(self.upgrade_failure_cooldown_seconds / 60.0)))
                        cooldown_note = f"，已对该卡设置 {cd_min} 分钟自动冷却以防重复消耗算力点"
                    self.log(
                        f"[后台升配] 候选 {cand.gpu_type} 影子部署未成功 ({redact_secrets(str(exc))[:240]})，"
                        f"已释放影子实例{cooldown_note}"
                    )
                    if shadow_session != self.active_session_name:
                        try:
                            await self.runner.run_command([*auth, "stop", "-s", shadow_session], timeout=15.0)
                        except Exception:
                            pass
                    continue

            tried = " -> ".join(c.gpu_type for c in higher_cands)
            if manual:
                self.log(f"[后台升配] 已按顺序探测更高顺位显卡 ({tried})，暂未抢到空闲库存，继续保持当前 {self.active_gpu_type} 稳定服务")
            else:
                self.log(f"[后台升配] 本轮更高顺位显卡 ({tried}) 暂无空闲库存，{cfg.auto_upgrade_interval_seconds}s 后继续自动探测")
        except asyncio.CancelledError:
            raise
        finally:
            self.upgrading_session_name = None
            self.upgrading_target_gpu = None
            self.upgrade_stage = ""
            self._upgrade_started_at = None
            self._save_runtime_state()

    async def trigger_upgrade_check_now(self, *, trigger_ip: str = "system") -> dict[str, Any]:
        """Trigger a manual background probe for higher-priority GPUs while staying ONLINE."""
        async with self._lock:
            if self.state != RuntimeState.RUNNING or not self.active_session_name:
                return {"accepted": False, "message": "仅在服务处于 RUNNING 状态时支持后台抢高配卡"}
            cfg = self.store.config
            higher = self._get_higher_priority_candidates(cfg)
            if not higher:
                return {"accepted": False, "message": "当前已运行在主选最优显卡上，无需升配"}
            if self._upgrade_task is not None and not self._upgrade_task.done():
                return {"accepted": False, "message": f"后台正在尝试抢卡/升配 ({self.upgrade_stage or '进行中'})"}
            self.clear_upgrade_cooldowns()
            self._last_upgrade_attempt_at = time.time()
            targets = " -> ".join(c.gpu_type for c in higher)
            self.log(f"[后台升配] 手动触发按优先级探测更高顺位显卡: {targets}（当前服务零中断）...")
            self._audit_op("runtime.upgrade_check_requested", ip=trigger_ip, detail=f"当前={self.active_gpu_type}, 目标={targets}")
            self._upgrade_task = asyncio.create_task(self._background_upgrade_flow(higher, manual=True))
            return {"accepted": True, "message": f"已在后台探测更高顺位显卡 ({targets})，期间服务零中断"}

    async def _watchdog_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self.watchdog_interval)
                await self.evaluate_watchdog_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self.log(f"Watchdog 异常: {exc}")

    async def _evaluate_schedule(self, cfg: AppConfig, now: float) -> bool:
        """Check daily scheduled warm-up start and quiet-hours auto-stop."""
        if not cfg.schedule_enabled:
            return False

        lt = time.localtime(now)
        today_str = time.strftime("%Y-%m-%d", lt)
        cur_hhmm = time.strftime("%H:%M", lt)

        if cfg.schedule_stop_time and cur_hhmm == cfg.schedule_stop_time and self._last_scheduled_stop_date != today_str:
            self._last_scheduled_stop_date = today_str
            if self.state != RuntimeState.STOPPED:
                self.log(f"到达每日定时兜底停机时间 ({cfg.schedule_stop_time})，触发自动停机释放资源")
                self._audit_op("schedule.auto_stop", detail=f"定时兜底停机 ({cfg.schedule_stop_time})")
                self.notify("schedule.auto_stop", "到达定时兜底停机时间", f"时间={cfg.schedule_stop_time}，已自动释放实例")
                await self.stop(reason="scheduled_stop", trigger_ip="schedule")
                return True

        if cfg.schedule_start_time and cur_hhmm == cfg.schedule_start_time and self._last_scheduled_start_date != today_str:
            self._last_scheduled_start_date = today_str
            if cfg.schedule_weekdays_only and lt.tm_wday >= 5:
                self.log(f"到达定时预热时间 ({cfg.schedule_start_time})，今日为周末已按配置跳过")
                return False
            if self.state in (RuntimeState.STOPPED, RuntimeState.ERROR):
                self.log(f"到达每日定时预热时间 ({cfg.schedule_start_time})，开始自动拉起实例")
                self._audit_op("schedule.auto_start", detail=f"定时预热开机 ({cfg.schedule_start_time})")
                self.notify("schedule.auto_start", "触发每日定时预热开机", f"时间={cfg.schedule_start_time}，正在自动分配并启动 GPU")
                await self.start_background(trigger_ip="schedule")
                return True
        return False

    async def _abort_stuck_deployment(self, *, reason: str, detail: str) -> None:
        """Hard-abort any hung PROVISIONING/DEPLOYING/STOPPING task and terminate all Colab VMs (preserving VM on in-place redeploy)."""
        was_in_place = self._in_place_redeploying
        prev_session = self.active_session_name
        prev_upstream = self.upstream_url
        prev_up_key = self.upstream_api_key

        task = self._start_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._start_task = None
        self._in_place_redeploying = False
        await self._cancel_upgrade_and_drains(self.store.config)

        if was_in_place:
            if prev_upstream:
                try:
                    resp = await self._http.get(
                        f"{prev_upstream}/health",
                        headers={
                            "Authorization": f"Bearer {prev_up_key or ''}",
                            "User-Agent": "Mozilla/5.0 (compatible; ColabController/1.0)",
                        },
                    )
                    if resp.status_code == 200:
                        self.last_error = redact_secrets(detail)
                        self._set_state(RuntimeState.RUNNING, "running")
                        self._save_runtime_state()
                        self.log(f"原地重载中止 ({reason})，原推理服务仍健康在线，已保留 RUNNING 状态与当前 GPU 实例")
                        self._audit_op("runtime.redeploy_aborted", level="WARN", detail=f"{reason}: 原推理仍在线，已保留 GPU")
                        return
                except Exception:
                    pass

            self.upstream_url = None
            self.upstream_api_key = None
            self.active_requests = 0
            self._inflight_by_session.clear()
            self.live_metrics = {}
            self.last_error = redact_secrets(detail)
            self._last_idle_leak_check_at = time.time()
            self._set_state(RuntimeState.ERROR, "error")
            if self.runtime_state_path.exists():
                try:
                    self.runtime_state_path.unlink()
                except OSError:
                    pass
            msg = f"原地重载中止 ({reason}): {detail}（已保留当前 GPU 实例 '{prev_session or ''}' 未释放，可在「Colab 活跃会话」点击接管部署或手动停机）"
            self.log(msg)
            self._audit_op("runtime.redeploy_aborted", level="WARN", detail=msg[:300])
            self.notify("runtime.redeploy_aborted", "原地重载中止（已保卡未释放）", msg[:240])
            return

        self._commit_session_usage(reason)
        self.upstream_url = None
        self.upstream_api_key = None
        self.last_activity_at = None
        self.active_requests = 0
        self._inflight_by_session.clear()
        self.active_session_name = None
        self.active_gpu_type = None
        self.active_engine = None
        self.active_model_alias = None
        self.gpu_info = {}
        self.live_metrics = {}
        self.last_error = redact_secrets(detail)
        self._set_state(RuntimeState.ERROR, "error")
        if self.runtime_state_path.exists():
            try:
                self.runtime_state_path.unlink()
            except OSError:
                pass
        self.log(f"熔断保护触发 ({reason}): {detail}")
        self._audit_op("runtime.watchdog_aborted", level="ERROR", detail=detail[:300])
        self.notify("runtime.watchdog_aborted", "部署/抢卡超时自动熔断止损", detail[:240])
        await self.stop_all_colab_sessions(trigger_ip="deploy_watchdog")

    async def evaluate_watchdog_once(self, *, now_override: float | None = None) -> None:
        if self.startup_probe_in_progress:
            return
        cfg = self.store.config
        now = now_override if now_override is not None else time.time()

        if await self._evaluate_schedule(cfg, now):
            return

        if self.state != RuntimeState.RUNNING:
            if self.state in (RuntimeState.PROVISIONING, RuntimeState.DEPLOYING) and self._start_task is not None and self._start_task.done():
                await self._abort_stuck_deployment(
                    reason="task_crashed",
                    detail="后台部署任务异常中断，看门狗已自动终止远端实例防止漏扣积分",
                )
                return

            if self.state == RuntimeState.DEPLOYING:
                deploy_anchor = (
                    self._deploy_started_at
                    if self._deploy_started_at is not None
                    else (self.started_at or self._state_entered_at)
                )
                elapsed = max(0.0, now - deploy_anchor)
                limit_sec = float(cfg.deploy_timeout_minutes) * 60.0
                if elapsed >= limit_sec:
                    await self._abort_stuck_deployment(
                        reason="deploy_timeout",
                        detail=f"模型部署已耗时 {elapsed / 60.0:.1f} 分钟（超过上限 {cfg.deploy_timeout_minutes} 分钟），已自动强停全部实例止损",
                    )
                    return

            if self.state == RuntimeState.PROVISIONING:
                prov_elapsed = max(0.0, now - self._state_entered_at)
                prov_limit = max(600.0, float(cfg.max_allocation_rounds) * (float(cfg.retry_round_interval_seconds) + 120.0))
                if prov_elapsed >= prov_limit:
                    await self._abort_stuck_deployment(
                        reason="provision_timeout",
                        detail="抢卡排队总时长超限，已自动中止并清理残留实例",
                    )
                    return

            if self.state == RuntimeState.STOPPING:
                if (now - self._state_entered_at) >= 120.0:
                    await self._abort_stuck_deployment(
                        reason="stopping_timeout",
                        detail="停机操作超时卡住，已强制清理远端实例并复位状态",
                    )
                    return

            if self.state in (RuntimeState.STOPPED, RuntimeState.ERROR) and (now - self._last_idle_leak_check_at >= 300.0):
                self._last_idle_leak_check_at = now
                await self.check_cli_auth(force=True)
                sessions = await self.list_colab_sessions(force=True)
                if self.state not in (RuntimeState.STOPPED, RuntimeState.ERROR) or self.startup_probe_in_progress:
                    return
                if sessions:
                    if cfg.auto_clean_orphan_sessions:
                        self.log(f"待机巡检发现 {len(sessions)} 个野生活跃实例，已自动执行停机清理止损")
                        self.notify(
                            "colab.orphan_auto_cleaned",
                            "待机巡检自动清理野生实例",
                            f"检测到 {len(sessions)} 个未受控会话仍在运行，已自动释放止损",
                        )
                        await self.stop_all_colab_sessions(trigger_ip="orphan_guard")
                    else:
                        new_eps = [
                            s.get("endpoint", "")
                            for s in sessions
                            if s.get("endpoint") and s["endpoint"] not in self._alerted_stray_endpoints
                        ]
                        if new_eps:
                            self._alerted_stray_endpoints.update(new_eps)
                            live_rate = float(self._account_usage.get("live_usage_rate") or 0.0)
                            msg = f"检测到 {len(sessions)} 个未受控 Colab 会话仍在计费运行 (费率={live_rate:.2f} CU/h, endpoint={','.join(new_eps)})"
                            self.log(f"防漏告警：{msg}")
                            self.notify("colab.stray_session_detected", "发现未受控 Colab 会话正在扣费", msg)
            return

        if (
            self.started_at is not None
            and (now - self.started_at >= 600.0)
            and self._consecutive_health_failures == 0
            and self._auto_recovery_count > 0
        ):
            self._auto_recovery_count = 0

        if cfg.max_session_hours > 0 and self.started_at is not None:
            run_sec = max(0.0, now - self.started_at)
            max_sec = cfg.max_session_hours * 3600.0
            if run_sec >= max_sec:
                self.log(f"已达到单次最长开机时长上限 ({cfg.max_session_hours}h)，触发保护自动停机")
                self.notify(
                    "runtime.max_session_guard",
                    "达到最长开机时长自动停机",
                    f"已连续运行 {run_sec / 3600.0:.2f}h，达到上限 {cfg.max_session_hours}h，已自动释放资源",
                )
                await self.stop(reason="max_session_hours")
                return

        if now - self._last_usage_poll_at >= 180.0:
            self._last_usage_poll_at = now
            await self.check_cli_auth(force=True)
            if (
                self.state == RuntimeState.RUNNING
                and (self._upgrade_task is None or self._upgrade_task.done())
                and not self._draining_sessions
            ):
                live_sessions = await self.list_colab_sessions(force=True)
                alt_slot = self._next_shadow_session_name(cfg)
                if alt_slot and alt_slot != self.active_session_name:
                    if any((it.get("name") or "").strip() == alt_slot for it in live_sessions):
                        self.log(f"[看门狗巡检] 检测到未在升级周期内的遗留副槽会话 '{alt_slot}'，立即自动停止防漏扣...")
                        await self._stop_extra_session_verified(alt_slot, cfg, reason_tag="看门狗巡检自洁")

        if cfg.min_cu_balance > 0:
            bal = self._account_usage.get("balance_cu")
            if bal is not None and float(bal) < cfg.min_cu_balance:
                self.log(
                    f"账户剩余算力点 ({float(bal):.2f} CU) 低于预算护栏阈值 ({cfg.min_cu_balance:.2f} CU)，触发保护自动停机"
                )
                self.notify(
                    "runtime.cu_budget_guard",
                    "算力点低于护栏阈值自动停机",
                    f"当前剩余 {float(bal):.2f} CU < 阈值 {cfg.min_cu_balance:.2f} CU，已自动停机止损",
                )
                await self.stop(reason="cu_budget_guard")
                return

        if self.is_idle_auto_stop_active(cfg) and self.active_requests == 0 and self.last_activity_at is not None:
            idle_seconds = now - self.last_activity_at
            limit_seconds = cfg.idle_timeout_minutes * 60.0
            if idle_seconds >= limit_seconds:
                self.log(f"空闲已达 {idle_seconds:.0f}s（阈值 {limit_seconds:.0f}s），触发自动停机")
                await self.stop(reason="idle_timeout")
                return

        if now - self._last_metrics_check_at >= self.metrics_poll_interval:
            self._last_metrics_check_at = now
            await self.poll_remote_metrics()

        if self.upstream_url and (now - self._last_health_check_at >= self.health_check_interval):
            self._last_health_check_at = now
            if self.active_requests > 0 and self.last_activity_at is not None and (now - self.last_activity_at < 25.0):
                self._consecutive_health_failures = 0
            else:
                try:
                    resp = await self._http.get(
                        f"{self.upstream_url}/health",
                        headers={"Authorization": f"Bearer {self.upstream_api_key or ''}"},
                    )
                    if resp.status_code == 200:
                        self._consecutive_health_failures = 0
                    else:
                        self._consecutive_health_failures += 1
                except Exception:
                    self._consecutive_health_failures += 1

            if self._consecutive_health_failures >= 3:
                outcome = await self._try_heal_tunnel()
                if outcome == "healed":
                    return
                if outcome == "engine_dead" and self._engine_heal_count < 2:
                    self._engine_heal_count += 1
                    self._consecutive_health_failures = 0
                    self.log(
                        f"检测到远端推理进程异常退出但 GPU 实例仍存活，正在保卡原地重启引擎 (第 {self._engine_heal_count}/2 次)..."
                    )
                    self._audit_op(
                        "runtime.engine_auto_restart",
                        level="WARN",
                        detail=f"会话={self.active_session_name} 引擎掉线，保卡原地自愈重启",
                    )
                    self.notify(
                        "runtime.engine_auto_restart",
                        "推理进程异常退出，正在保卡原地重启",
                        f"保留当前 {self.active_gpu_type} 实例原地拉起模型服务 (第 {self._engine_heal_count}/2 次)",
                    )
                    await self.redeploy_current_background(trigger_ip="watchdog_heal")
                    return

                self.last_error = "上游隧道及远端推理引擎均不可达，Colab 运行时可能已被回收"
                self.log(self.last_error)
                await self.stop(reason="upstream_unreachable")
                if cfg.auto_recover_on_preempt and self._auto_recovery_count < cfg.max_auto_recoveries:
                    self._auto_recovery_count += 1
                    self._engine_heal_count = 0
                    self.log(
                        f"检测到实例意外掉线回收，正在自动重新排队拉起新实例 (第 {self._auto_recovery_count}/{cfg.max_auto_recoveries} 次)..."
                    )
                    self._audit_op(
                        "runtime.auto_recover_triggered",
                        level="WARN",
                        detail=f"第 {self._auto_recovery_count}/{cfg.max_auto_recoveries} 次掉线自动重拉",
                    )
                    self.notify(
                        "runtime.auto_recover_triggered",
                        "Colab 实例意外回收，正在自动重拉上线",
                        f"自动重拉进度：第 {self._auto_recovery_count}/{cfg.max_auto_recoveries} 次",
                    )
                    await self.start_background(trigger_ip="auto_recover")
                    return

        if self._upgrade_task is not None and self._upgrade_task.done():
            self._upgrade_task = None
            self._upgrade_started_at = None

        if (
            self._upgrade_task is not None
            and not self._upgrade_task.done()
            and self._upgrade_started_at is not None
            and (now - self._upgrade_started_at) >= (float(cfg.deploy_timeout_minutes) + 2.0) * 60.0
        ):
            self.log("[看门狗熔断] 检测到后台抢卡/升配部署任务超时卡住，立即强制终止影子实例止损（保留当前主服务在线）")
            self._audit_op("runtime.upgrade_timeout_aborted", level="WARN", detail="后台升配超时，强制清理影子实例")
            await self._cancel_upgrade_and_drains(cfg)

        if (
            cfg.auto_upgrade_gpu
            and cfg.enable_gpu_fallback
            and self._upgrade_task is None
            and self._consecutive_health_failures == 0
            and (now - self._last_upgrade_attempt_at >= float(cfg.auto_upgrade_interval_seconds))
            and self._has_idle_margin_for_upgrade(cfg, now)
        ):
            bal = self._account_usage.get("balance_cu")
            budget_ok = cfg.min_cu_balance <= 0 or bal is None or float(bal) >= cfg.min_cu_balance
            higher = (
                [
                    c
                    for c in self._get_higher_priority_candidates(cfg)
                    if now >= self._upgrade_deploy_cooldown_until.get(c.gpu_type, 0.0)
                ]
                if budget_ok
                else []
            )
            if higher:
                self._last_upgrade_attempt_at = now
                self._upgrade_task = asyncio.create_task(self._background_upgrade_flow(higher, manual=False))

    async def _try_heal_tunnel(self) -> str:
        """Attempt to restart cloudflared without killing an active remote inference engine."""
        if not self.active_session_name or self.state != RuntimeState.RUNNING:
            return "vm_dead"
        async with self._metrics_lock:
            if not self.active_session_name or self.state != RuntimeState.RUNNING:
                return "vm_dead"
            cfg = self.store.config
            self._sync_runner_proxy(cfg)
            session = self.active_session_name
            script_path: Path | None = None
            try:
                self.log("检测到公网隧道连续 3 次不可达，正在校验远端推理引擎并尝试自动热自愈隧道...")
                script_path = self._write_temp_script(
                    render_tunnel_heal_script(
                        self.upstream_api_key or "",
                        cf_tunnel_token=cfg.cf_tunnel_token,
                        cf_tunnel_public_url=cfg.cf_tunnel_public_url,
                    )
                )

                res = await self.runner.run_command(
                    [*self._auth_args(cfg), "exec", "-s", session, "-f", str(script_path), "--timeout", "60"],
                    timeout=70.0,
                )
                if res.returncode == 0:
                    for line in res.stdout.splitlines():
                        if line.startswith("QWEN4_HEALED_TUNNEL:"):
                            raw_url = line.split("QWEN4_HEALED_TUNNEL:", 1)[1].strip()
                            validated = self._validate_tunnel_url(raw_url)
                            self.upstream_url = validated
                            self._consecutive_health_failures = 0
                            self._save_runtime_state()
                            self.log("隧道热自愈成功！已无缝切换至新隧道，GPU 会话保持保活运行")
                            self._audit_op("runtime.tunnel_healed", level="WARN", detail=f"会话={session} 隧道断流后自动重连成功")
                            self.notify("runtime.tunnel_healed", "公网隧道已自动热自愈", f"会话={session} 已无缝切换至新隧道")
                            return "healed"
                if res.returncode == 2 or "QWEN4_ENGINE_DEAD" in (res.stdout + "\n" + res.stderr):
                    return "engine_dead"
            except Exception as exc:
                self.log(f"隧道自愈失败: {exc}")
            finally:
                if script_path and script_path.exists():
                    try:
                        script_path.unlink()
                    except Exception:
                        pass
            return "vm_dead"

    @staticmethod
    def _empty_vllm_cache_baseline() -> dict[str, Any]:
        return {
            "session": None,
            "cached_total": None,
            "queries_total": None,
            "gen_tokens_sum": None,
            "decode_sec_sum": None,
            "prompt_sum": None,
            "prefill_sec_sum": None,
        }

    @staticmethod
    def _sum_prom_metric(text: str, metric_name: str) -> float | None:
        matches = re.findall(
            rf"^{re.escape(metric_name)}(?:\{{[^}}]*\}})?\s+([0-9eE.+\-]+)",
            text,
            re.MULTILINE,
        )
        if not matches:
            return None
        return sum(float(x) for x in matches)

    async def sample_vllm_cache_delta(
        self,
        client: httpx.AsyncClient,
        *,
        session: str | None,
        upstream_url: str,
        upstream_key: str,
        prompt_tokens: int | None = None,
        init_only: bool = False,
        prefetched_metrics_text: str | None = None,
    ) -> int | None:
        """Read vLLM /metrics prefix cache counters and compute exact/proportional cached tokens for a request."""
        text = prefetched_metrics_text
        if text is None:
            if not upstream_url:
                return None
            try:
                resp = await client.get(
                    f"{upstream_url.rstrip('/')}/metrics",
                    headers={
                        "Authorization": f"Bearer {upstream_key}",
                        "Accept-Encoding": "identity",
                        "User-Agent": "Mozilla/5.0 (compatible; ColabController/1.0)",
                    },
                    timeout=1.8,
                )
                if resp.status_code != 200:
                    return None
                text = resp.text
            except Exception:
                return None
        if not text:
            return None

        raw_cached = self._sum_prom_metric(text, "vllm:prompt_tokens_cached_total")
        if raw_cached is None:
            raw_cached = self._sum_prom_metric(text, "vllm:prefix_cache_hits_total")
        raw_queries = self._sum_prom_metric(text, "vllm:prefix_cache_queries_total")
        cached_total = int(round(raw_cached)) if raw_cached is not None else None
        queries_total = int(round(raw_queries)) if raw_queries is not None else None

        gen_tokens_sum = self._sum_prom_metric(text, "vllm:request_generation_tokens_sum")
        decode_sec_sum = self._sum_prom_metric(text, "vllm:request_decode_time_seconds_sum")
        prompt_sum = self._sum_prom_metric(text, "vllm:request_prompt_tokens_sum")
        prefill_sec_sum = self._sum_prom_metric(text, "vllm:request_prefill_time_seconds_sum")

        live_patch: dict[str, Any] = {}
        is_active_session = bool(self.state == RuntimeState.RUNNING and session and session == self.active_session_name)
        if is_active_session:
            m_kv = re.search(
                r"^(?:vllm:kv_cache_usage_perc|vllm:gpu_cache_usage_perc)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
                text,
                re.MULTILINE,
            )
            if m_kv:
                val = float(m_kv.group(1))
                live_patch["kv_cache_pct"] = round(min(100.0, val * 100.0 if val <= 1.0 else val), 1)
            m_run = re.search(
                r"^vllm:num_requests_running(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
                text,
                re.MULTILINE,
            )
            if m_run:
                live_patch["requests_running"] = int(float(m_run.group(1)))
            m_wait = re.search(
                r"^vllm:num_requests_waiting(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
                text,
                re.MULTILINE,
            )
            if m_wait:
                live_patch["requests_waiting"] = int(float(m_wait.group(1)))
            m_cfg = re.search(r"^vllm:cache_config_info\{([^}]*)\}", text, re.MULTILINE)
            if m_cfg:
                lbls = m_cfg.group(1)
                m_dt = re.search(r'cache_dtype="([^"]+)"', lbls)
                if m_dt:
                    live_patch["kv_cache_dtype"] = m_dt.group(1)
                m_sz = re.search(r'kv_cache_size_tokens="([0-9]+)"', lbls)
                if m_sz:
                    live_patch["kv_cache_max_tokens"] = int(m_sz.group(1))
            if queries_total and queries_total > 0 and cached_total is not None:
                live_patch["engine_cache_hit_rate"] = round(min(100.0, (cached_total / queries_total) * 100.0), 1)

        if cached_total is None or queries_total is None:
            if is_active_session and live_patch:
                self.live_metrics = {**(self.live_metrics or {}), **live_patch}
            return None

        async with self._vllm_metrics_lock:
            prev = self._vllm_cache_baseline
            prev_sess = prev.get("session")
            prev_c = prev.get("cached_total")
            prev_q = prev.get("queries_total")
            prev_gen = prev.get("gen_tokens_sum")
            prev_dec = prev.get("decode_sec_sum")
            prev_prm = prev.get("prompt_sum")
            prev_pre = prev.get("prefill_sec_sum")

            self._vllm_cache_baseline = {
                "session": session,
                "cached_total": cached_total,
                "queries_total": queries_total,
                "gen_tokens_sum": gen_tokens_sum,
                "decode_sec_sum": decode_sec_sum,
                "prompt_sum": prompt_sum,
                "prefill_sec_sum": prefill_sec_sum,
            }

            if prev_sess == session:
                if (
                    gen_tokens_sum is not None
                    and prev_gen is not None
                    and decode_sec_sum is not None
                    and prev_dec is not None
                ):
                    d_gen = gen_tokens_sum - float(prev_gen)
                    d_dec = decode_sec_sum - float(prev_dec)
                    if d_gen > 0 and d_dec >= 0.005:
                        decode_tps = round(d_gen / d_dec, 1)
                        if 1.0 <= decode_tps <= 5000.0:
                            live_patch["engine_decode_tps"] = decode_tps
                if (
                    prompt_sum is not None
                    and prev_prm is not None
                    and prefill_sec_sum is not None
                    and prev_pre is not None
                ):
                    d_prm = prompt_sum - float(prev_prm)
                    d_pre = prefill_sec_sum - float(prev_pre)
                    if d_prm > 0 and d_pre >= 0.005:
                        prefill_tps = round(d_prm / d_pre, 1)
                        if 1.0 <= prefill_tps <= 500000.0:
                            live_patch["engine_prefill_tps"] = prefill_tps

            if is_active_session and live_patch:
                self.live_metrics = {**(self.live_metrics or {}), **live_patch}

            if init_only or not prompt_tokens or prompt_tokens <= 0:
                return None
            if prev_sess != session or prev_c is None or prev_q is None or cached_total < int(prev_c) or queries_total < int(prev_q):
                if queries_total <= prompt_tokens + 128:
                    return max(0, min(prompt_tokens, cached_total))
                return None
            dc = max(0, cached_total - int(prev_c))
            dq = max(0, queries_total - int(prev_q))
            if dq <= 0:
                return 0
            if dq <= prompt_tokens + 128:
                return max(0, min(prompt_tokens, dc))
            return max(0, min(prompt_tokens, int(round(prompt_tokens * (dc / dq)))))

    def _describe_runtime_model_spec(self, cfg: AppConfig, *, for_public: bool = False) -> dict[str, Any]:
        """Resolve exact active/configured model source, weight quantization, and KV cache dtype."""
        has_real_gpu = self.state in (RuntimeState.DEPLOYING, RuntimeState.RUNNING, RuntimeState.STOPPING)
        if for_public and not has_real_gpu:
            return {
                "is_live": False,
                "model_name": None,
                "model_source": None,
                "quant_level": None,
                "kv_cache_dtype": None,
                "quant_label": None,
                "engine_degraded": False,
            }

        if has_real_gpu and self.active_gpu_type:
            target_cand = self._resolve_target_for_active_gpu(cfg)
        else:
            raw_target = FallbackTarget(
                enabled=True,
                gpu_type=cfg.gpu_type,
                engine=cfg.engine,
                high_ram=cfg.high_ram,
                hf_repo=cfg.hf_repo,
                model_file=cfg.model_file,
                model_alias=cfg.model_alias,
                context_size=cfg.context_size,
                kv_cache_dtype=cfg.kv_cache_dtype,
                gpu_memory_utilization=cfg.gpu_memory_utilization,
                max_num_seqs=cfg.max_num_seqs,
                enable_mtp=cfg.enable_mtp,
                parallel_slots=cfg.parallel_slots,
                offload_ngram_cpu=cfg.offload_ngram_cpu,
                enable_vision=cfg.enable_vision,
                mmproj_file=cfg.mmproj_file,
            )
            target_cand, _ = self._normalize_a100_candidate(raw_target)

        eff_engine = (self.active_engine or target_cand.engine) if has_real_gpu else target_cand.engine
        engine_degraded = bool(has_real_gpu and eff_engine != target_cand.engine)

        if eff_engine == "vllm_fp8":
            raw_src = str(self.gpu_info.get("model_file") or "") if has_real_gpu else ""
            if not raw_src or raw_src.lower().endswith(".gguf"):
                raw_src = target_cand.hf_repo
            model_name = raw_src.split("/")[-1] or raw_src
            model_source = raw_src
            upper_src = raw_src.upper()
            if "NVFP4" in upper_src:
                quant_level = "NVFP4"
            elif "AWQ" in upper_src:
                quant_level = "AWQ-INT4"
            elif "GPTQ" in upper_src:
                quant_level = "GPTQ"
            else:
                quant_level = "FP8"
            raw_kv = str(
                (self.live_metrics.get("kv_cache_dtype") if has_real_gpu else "")
                or (self.gpu_info.get("kv_cache_dtype") if has_real_gpu else "")
                or target_cand.kv_cache_dtype
                or "fp8"
            ).strip()
            if (self.active_gpu_type or target_cand.gpu_type) == "G4" and raw_kv.lower() == "nvfp4":
                raw_kv = "fp8"
            kv_disp = "Auto" if raw_kv.lower() == "auto" else raw_kv.upper()
            quant_label = f"原生 {quant_level} · {kv_disp} KV"
        else:
            raw_src = str(self.gpu_info.get("model_file") or "") if has_real_gpu else ""
            if not raw_src or not raw_src.lower().endswith(".gguf"):
                raw_src = target_cand.model_file
            base_fn = raw_src.split("/")[-1]
            clean_file = re.sub(r"-\d{5}-of-\d{5}(?=\.gguf$)", "", base_fn, flags=re.IGNORECASE)
            m_q = re.search(
                r"(Mix-\d+G|IQ[1-4]_[A-Z0-9_]+|Q[2-8]_[A-Z0-9_]+|Q8_0|BF16|F16)",
                clean_file,
                re.IGNORECASE,
            )
            if m_q:
                tok = m_q.group(1)
                quant_level = ("Mix-" + tok[4:].upper()) if tok.lower().startswith("mix-") else tok.upper()
            else:
                quant_level = "GGUF"
            model_name = re.sub(r"\.gguf$", "", clean_file, flags=re.IGNORECASE)
            model_source = clean_file
            vram_val = float(
                (self.live_metrics.get("vram_total_gb") if has_real_gpu else 0)
                or (self.gpu_info.get("vram_gb") if has_real_gpu else 0)
                or (80.0 if target_cand.gpu_type in ("G4", "H100", "A100_80G") else 24.0)
            )
            raw_kv = str((self.gpu_info.get("kv_cache_dtype") if has_real_gpu else "") or "").strip()
            if not raw_kv:
                raw_kv = "F16" if (vram_val >= 72.0 and quant_level.upper() == "Q6_K") else "Q8_0"
            kv_disp = raw_kv.upper()
            quant_label = f"{quant_level} · {kv_disp} KV"

        return {
            "is_live": has_real_gpu,
            "model_name": model_name,
            "model_source": model_source,
            "quant_level": quant_level,
            "kv_cache_dtype": kv_disp,
            "quant_label": quant_label,
            "engine_degraded": engine_degraded,
        }

    def get_status(self, *, base_url: str = "") -> dict[str, Any]:
        cfg = self.store.config
        stats = self.store.stats
        now = time.time()

        current_runtime_seconds = 0.0
        current_estimated_cu = 0.0
        if self.started_at is not None and self.state in (
            RuntimeState.PROVISIONING,
            RuntimeState.DEPLOYING,
            RuntimeState.RUNNING,
            RuntimeState.STOPPING,
        ):
            current_runtime_seconds = max(0.0, now - self.started_at)
            current_estimated_cu = self._estimate_cu(current_runtime_seconds)

        auto_stop_active = self.is_idle_auto_stop_active(cfg)
        idle_elapsed_seconds = None
        idle_remaining_seconds = None
        if self.state == RuntimeState.RUNNING and self.last_activity_at is not None:
            idle_elapsed_seconds = max(0.0, now - self.last_activity_at)
            if auto_stop_active:
                if self.active_requests > 0:
                    idle_remaining_seconds = cfg.idle_timeout_minutes * 60.0
                else:
                    idle_remaining_seconds = max(0.0, cfg.idle_timeout_minutes * 60.0 - idle_elapsed_seconds)

        api_base = f"{base_url.rstrip('/')}/v1" if base_url else "/v1"
        anthropic_base = base_url.rstrip("/") if base_url else "/"

        active_gpu = self.active_gpu_type or cfg.gpu_type
        estimated_rate = cfg.cu_rates.get(active_gpu, 5.0)
        live_rate = self._account_usage.get("live_usage_rate")
        effective_rate = float(live_rate) if (live_rate and live_rate > 0) else float(estimated_rate)
        balance_cu = self._account_usage.get("balance_cu")
        estimated_remaining_hours = (
            round(float(balance_cu) / effective_rate, 1)
            if (balance_cu is not None and effective_rate > 0)
            else None
        )

        session_remaining_seconds = None
        if self.state == RuntimeState.RUNNING and self.started_at is not None and cfg.max_session_hours > 0:
            session_remaining_seconds = max(0.0, cfg.max_session_hours * 3600.0 - current_runtime_seconds)

        higher_cands = self._get_higher_priority_candidates(cfg) if self.state == RuntimeState.RUNNING else []
        is_upgrading = self._upgrade_task is not None and not self._upgrade_task.done()

        summary_since = self.started_at if self.state == RuntimeState.RUNNING else None
        access_summary = self.audit.get_access_summary(since_ts=summary_since) if self.audit else {}
        if (
            access_summary.get("overall_cache_hit_rate") is None
            and self.state == RuntimeState.RUNNING
            and self.live_metrics.get("engine_cache_hit_rate") is not None
        ):
            access_summary = {**access_summary, "overall_cache_hit_rate": self.live_metrics.get("engine_cache_hit_rate")}

        return {
            "state": self.state.value,
            "stage": self.stage,
            "runtime_model": self._describe_runtime_model_spec(cfg, for_public=False),
            "upgrade_status": {
                "enabled": bool(cfg.auto_upgrade_gpu and cfg.enable_gpu_fallback),
                "is_optimal": self.state == RuntimeState.RUNNING and not higher_cands,
                "can_upgrade": self.state == RuntimeState.RUNNING and bool(cfg.enable_gpu_fallback) and bool(higher_cands),
                "upgrading": is_upgrading,
                "target_gpu": self.upgrading_target_gpu,
                "stage": self.upgrade_stage,
                "higher_targets": [c.gpu_type for c in higher_cands],
                "cooldown_gpus": sorted(
                    g for g, until_ts in self._upgrade_deploy_cooldown_until.items() if until_ts > now
                ),
                "draining_sessions": sorted(self._draining_sessions),
            },
            "started_at": self.started_at,
            "last_activity_at": self.last_activity_at,
            "active_requests": self.active_requests,
            "active_session_name": self.active_session_name,
            "active_gpu_type": self.active_gpu_type,
            "active_engine": self.active_engine,
            "idle_elapsed_seconds": idle_elapsed_seconds,
            "idle_remaining_seconds": idle_remaining_seconds,
            "idle_timeout_minutes": cfg.idle_timeout_minutes,
            "deploy_timeout_minutes": cfg.deploy_timeout_minutes,
            "idle_auto_stop_enabled": auto_stop_active,
            "idle_auto_stop_configured": cfg.idle_auto_stop_enabled,
            "min_cu_balance": cfg.min_cu_balance,
            "max_session_hours": cfg.max_session_hours,
            "session_remaining_seconds": session_remaining_seconds,
            "schedule_enabled": cfg.schedule_enabled,
            "schedule_start_time": cfg.schedule_start_time,
            "schedule_stop_time": cfg.schedule_stop_time,
            "schedule_weekdays_only": cfg.schedule_weekdays_only,
            "current_runtime_seconds": round(current_runtime_seconds, 1),
            "current_estimated_cu": round(current_estimated_cu, 3),
            "cu_rate_per_hour": estimated_rate,
            "total_runtime_seconds": round(stats.total_runtime_seconds + current_runtime_seconds, 1),
            "total_estimated_cu": round(stats.total_estimated_cu + current_estimated_cu, 3),
            "total_requests": stats.total_requests,
            "sessions_count": stats.sessions_count,
            "last_stop_reason": stats.last_stop_reason,
            "gpu_info": self.gpu_info,
            "live_metrics": self.live_metrics,
            "access_summary": access_summary,
            "colab_sessions": self._sessions_cache["items"],
            "stray_warning": self._compute_stray_warning(),
            "engine_heal_count": self._engine_heal_count,
            "auto_recovery_count": self._auto_recovery_count,
            "last_error": self.last_error,
            "cli_auth": dict(self._auth_cache),
            "account_usage": {
                **self._account_usage,
                "effective_rate_per_hour": effective_rate,
                "estimated_remaining_hours": estimated_remaining_hours,
            },
            "endpoint": {
                "base_url": api_base,
                "anthropic_base_url": anthropic_base,
                "api_key_masked": mask_secret(cfg.gateway_api_key),
                "model_id": self.active_model_alias or cfg.model_alias,
            },
            "presets": PRESETS,
            "gpu_profiles": GPU_OPTIMAL_PROFILES,
            "config": cfg.to_public_dict(),
        }

    def get_public_status(self) -> dict[str, Any]:
        """Return zero-secret, non-sensitive operational status snapshot for the public homepage."""
        cfg = self.store.config
        stats = self.store.stats
        now = time.time()

        current_runtime_seconds = 0.0
        if self.started_at is not None and self.state in (
            RuntimeState.PROVISIONING,
            RuntimeState.DEPLOYING,
            RuntimeState.RUNNING,
            RuntimeState.STOPPING,
        ):
            current_runtime_seconds = max(0.0, now - self.started_at)

        auto_stop_active = self.is_idle_auto_stop_active(cfg)
        idle_remaining_seconds = None
        if self.state == RuntimeState.RUNNING and auto_stop_active and self.last_activity_at is not None:
            if self.active_requests > 0:
                idle_remaining_seconds = cfg.idle_timeout_minutes * 60.0
            else:
                idle_elapsed = max(0.0, now - self.last_activity_at)
                idle_remaining_seconds = max(0.0, cfg.idle_timeout_minutes * 60.0 - idle_elapsed)

        if self.state == RuntimeState.RUNNING:
            status_label = "服务在线"
            status_desc = "推理引擎与安全隧道运行正常，支持 Chat / Responses / Messages 多协议实时调用"
        elif self.state == RuntimeState.PROVISIONING:
            status_label = "算力调度中"
            status_desc = "正在自动分配与协调可用的 Colab GPU 实例"
        elif self.state == RuntimeState.DEPLOYING:
            status_label = "模型装载中"
            status_desc = "已分配 GPU 资源，正在加载权重并校验安全隧道"
        elif self.state == RuntimeState.STOPPING:
            status_label = "正在停机"
            status_desc = "正在保存 KV 缓存快照并安全释放算力资源"
        elif self.state == RuntimeState.ERROR:
            status_label = "服务异常"
            status_desc = "最近一次实例调度未就绪，等待自动恢复或管理员处理"
        else:
            if cfg.auto_wake_on_request:
                status_label = "按需休眠待机"
                status_desc = "当前处于节能休眠状态，收到 API 请求时将自动唤醒 GPU"
            else:
                status_label = "离线待机"
                status_desc = "当前未启动 GPU 实例，需管理员手动开机或开启按需唤醒"

        has_real_gpu = self.state in (RuntimeState.DEPLOYING, RuntimeState.RUNNING, RuntimeState.STOPPING)
        if self.state == RuntimeState.RUNNING or (has_real_gpu and self.gpu_info.get("gpu_name")):
            active_engine = self.active_engine or cfg.engine
            engine_label = "vLLM · 原生 FP8" if active_engine == "vllm_fp8" else "llama.cpp · GGUF"
            gpu_display = str(self.gpu_info.get("gpu_name") or self.active_gpu_type or "")
            vram_total = self.live_metrics.get("vram_total_gb") or self.gpu_info.get("vram_gb") or None
            ctx_val: int | None = cfg.context_size
            if self.active_gpu_type:
                try:
                    ctx_val = self._resolve_target_for_active_gpu(cfg).context_size
                except Exception:
                    pass
        elif self.state == RuntimeState.DEPLOYING:
            active_engine = self.active_engine or cfg.engine
            engine_label = "vLLM · 原生 FP8" if active_engine == "vllm_fp8" else "llama.cpp · GGUF"
            gpu_display = f"{self.active_gpu_type} (装载中)" if self.active_gpu_type else "装载模型中..."
            vram_total = None
            ctx_val = cfg.context_size
            if self.active_gpu_type:
                try:
                    ctx_val = self._resolve_target_for_active_gpu(cfg).context_size
                except Exception:
                    pass
        elif self.state == RuntimeState.PROVISIONING:
            active_engine = None
            engine_label = "调度分配中"
            gpu_display = "排队分配中..."
            vram_total = None
            ctx_val = None
        else:
            active_engine = None
            engine_label = (
                "休眠待机"
                if (self.state == RuntimeState.STOPPED and cfg.auto_wake_on_request)
                else ("离线待机" if self.state == RuntimeState.STOPPED else "未就绪")
            )
            gpu_display = "未分配 (待机)" if self.state == RuntimeState.STOPPED else "未分配 (异常)"
            vram_total = None
            ctx_val = None

        summary_since = self.started_at if self.state == RuntimeState.RUNNING else None
        summary = self.audit.get_access_summary(since_ts=summary_since) if self.audit else {}
        if (
            summary.get("overall_cache_hit_rate") is None
            and self.state == RuntimeState.RUNNING
            and self.live_metrics.get("engine_cache_hit_rate") is not None
        ):
            summary = {**summary, "overall_cache_hit_rate": self.live_metrics.get("engine_cache_hit_rate")}
        return {
            "state": self.state.value,
            "gpu_allocated": bool(has_real_gpu),
            "status_label": status_label,
            "status_desc": status_desc,
            "engine": active_engine,
            "engine_label": engine_label,
            "model_id": self.active_model_alias or cfg.model_alias,
            "runtime_model": self._describe_runtime_model_spec(cfg, for_public=True),
            "context_size": ctx_val,
            "features": {
                "auto_wake": bool(cfg.auto_wake_on_request),
                "vision": bool(self.gpu_info.get("vision_enabled", cfg.enable_vision)),
                "mtp": bool(cfg.enable_mtp),
                "kv_persist": bool(cfg.enable_kv_slot_persistence),
                "auto_upgrade": bool(cfg.auto_upgrade_gpu and cfg.enable_gpu_fallback),
            },
            "hardware": {
                "gpu_name": gpu_display,
                "vram_total_gb": vram_total,
                "vram_used_gb": self.live_metrics.get("vram_used_gb"),
                "gpu_util_pct": self.live_metrics.get("gpu_util_pct"),
                "gpu_temp_c": self.live_metrics.get("gpu_temp_c"),
                "gpu_power_w": self.live_metrics.get("gpu_power_w"),
                "kv_cache_pct": self.live_metrics.get("kv_cache_pct"),
                "cpu_pct": self.live_metrics.get("cpu_pct"),
                "cpu_cores": self.live_metrics.get("cpu_cores"),
                "cpu_load_1m": self.live_metrics.get("cpu_load_1m"),
                "ram_used_gb": self.live_metrics.get("ram_used_gb"),
                "ram_total_gb": self.live_metrics.get("ram_total_gb") or (self.gpu_info.get("ram_gb") if has_real_gpu else None),
                "disk_used_gb": self.live_metrics.get("disk_used_gb"),
                "disk_total_gb": self.live_metrics.get("disk_total_gb"),
                "kv_cache_max_tokens": self.live_metrics.get("kv_cache_max_tokens"),
            },
            "workload": {
                "uptime_seconds": round(current_runtime_seconds, 1),
                "active_requests": self.active_requests,
                "requests_running": self.live_metrics.get("requests_running"),
                "requests_waiting": self.live_metrics.get("requests_waiting"),
                "total_requests": stats.total_requests,
                "sessions_count": stats.sessions_count,
                "idle_auto_stop_enabled": auto_stop_active,
                "idle_remaining_seconds": round(idle_remaining_seconds, 1) if idle_remaining_seconds is not None else None,
                "idle_timeout_minutes": cfg.idle_timeout_minutes,
            },
            "performance": {
                "avg_output_tps": summary.get("avg_output_tps"),
                "latest_output_tps": summary.get("latest_output_tps"),
                "avg_ttft_ms": summary.get("avg_ttft_ms"),
                "overall_cache_hit_rate": summary.get("overall_cache_hit_rate"),
                "success_rate_pct": summary.get("recent_success_rate"),
            },
            "server_time": int(now),
        }

    async def run_quick_benchmark(self, proxy_client: httpx.AsyncClient) -> dict[str, Any]:
        """Run a 2-pass streaming micro-benchmark against upstream to verify TTFT, TPS, and KV cache hit rate."""
        if self.state != RuntimeState.RUNNING or not self.upstream_url:
            raise RuntimeError("请先启动 GPU 实例并等待状态变为 RUNNING 后再测速")

        cfg = self.store.config
        model_id = self.active_model_alias or cfg.model_alias
        target_url = f"{self.upstream_url}/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.upstream_api_key or ''}",
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
            "User-Agent": "Mozilla/5.0 (compatible; ColabController/1.0)",
        }
        shared_system = (
            "You are a deterministic engineering assistant. "
            + " ".join(f"[rule-{i}: prioritize concise, exact factual answers]" for i in range(1, 65))
        )

        async def _probe(user_prompt: str) -> dict[str, Any]:
            t0 = time.monotonic()
            ttft_ms: float | None = None
            tail_buf = bytearray()
            payload = {
                "model": model_id,
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": 24,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": shared_system},
                    {"role": "user", "content": user_prompt},
                ],
            }
            async with proxy_client.stream("POST", target_url, headers=headers, json=payload, timeout=60.0) as resp:
                if resp.status_code != 200:
                    err = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                    raise RuntimeError(f"上游返回 HTTP {resp.status_code}: {err}")
                async for chunk in resp.aiter_bytes():
                    if chunk:
                        if ttft_ms is None:
                            ttft_ms = (time.monotonic() - t0) * 1000
                        tail_buf.extend(chunk)
                        if len(tail_buf) > 16384:
                            del tail_buf[: len(tail_buf) - 16384]

            dur_ms = (time.monotonic() - t0) * 1000
            raw_text = tail_buf.decode("utf-8", errors="replace")
            pt: int | None = None
            ct: int | None = None
            cached: int | None = None
            out_tps: float | None = None
            for line in reversed(raw_text.splitlines()):
                ln = line.strip()
                if not ln.startswith("data:"):
                    continue
                body = ln[5:].strip()
                if not body or body == "[DONE]":
                    continue
                try:
                    obj = json.loads(body)
                except Exception:
                    continue
                u = obj.get("usage")
                if isinstance(u, dict):
                    pt = pt if pt is not None else u.get("prompt_tokens")
                    ct = ct if ct is not None else u.get("completion_tokens")
                    det = u.get("prompt_tokens_details")
                    if cached is None and isinstance(det, dict) and isinstance(det.get("cached_tokens"), int):
                        cached = det["cached_tokens"]
                t = obj.get("timings")
                if isinstance(t, dict):
                    if cached is None and isinstance(t.get("cache_n"), int):
                        cached = t["cache_n"]
                    if pt is None and (isinstance(t.get("cache_n"), int) or isinstance(t.get("prompt_n"), int)):
                        pt = int(t.get("cache_n") or 0) + int(t.get("prompt_n") or 0)
                    if ct is None and isinstance(t.get("predicted_n"), int):
                        ct = t["predicted_n"]
                    if out_tps is None and isinstance(t.get("predicted_per_second"), (int, float)) and t["predicted_per_second"] > 0:
                        out_tps = float(t["predicted_per_second"])
            if out_tps is None and ct and ct > 0:
                if ttft_ms is not None and ct >= 2 and (dur_ms - ttft_ms) >= 50.0:
                    out_tps = ct / ((dur_ms - ttft_ms) / 1000.0)
                else:
                    out_tps = ct / max(0.05, dur_ms / 1000.0)
            hit_rate = round(min(100.0, (cached / pt) * 100.0), 1) if (cached is not None and pt and pt > 0) else None
            return {
                "ttft_ms": round(ttft_ms or dur_ms, 1),
                "duration_ms": round(dur_ms, 1),
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "cached_tokens": cached,
                "cache_hit_rate": hit_rate,
                "output_tps": round(out_tps, 1) if out_tps else None,
            }

        if self.active_engine == "vllm_fp8" and self.upstream_url:
            await self.sample_vllm_cache_delta(
                proxy_client,
                session=self.active_session_name,
                upstream_url=self.upstream_url,
                upstream_key=self.upstream_api_key or "",
                init_only=True,
            )

        pass1 = await _probe("Reply with OK 1 and count from 1 to 10.")
        if self.active_engine == "vllm_fp8" and pass1.get("cached_tokens") is None and pass1.get("prompt_tokens") and self.upstream_url:
            c1 = await self.sample_vllm_cache_delta(
                proxy_client,
                session=self.active_session_name,
                upstream_url=self.upstream_url,
                upstream_key=self.upstream_api_key or "",
                prompt_tokens=int(pass1["prompt_tokens"]),
            )
            if c1 is not None:
                pass1["cached_tokens"] = c1
                pass1["cache_hit_rate"] = round(min(100.0, (c1 / int(pass1["prompt_tokens"])) * 100.0), 1)
        pass2 = await _probe("Reply with OK 2 and count from 1 to 10.")
        if self.active_engine == "vllm_fp8" and pass2.get("cached_tokens") is None and pass2.get("prompt_tokens") and self.upstream_url:
            c2 = await self.sample_vllm_cache_delta(
                proxy_client,
                session=self.active_session_name,
                upstream_url=self.upstream_url,
                upstream_key=self.upstream_api_key or "",
                prompt_tokens=int(pass2["prompt_tokens"]),
            )
            if c2 is not None:
                pass2["cached_tokens"] = c2
                pass2["cache_hit_rate"] = round(min(100.0, (c2 / int(pass2["prompt_tokens"])) * 100.0), 1)
        self.touch_activity()
        return {
            "ok": True,
            "model": model_id,
            "gpu": self.gpu_info.get("gpu_name") or self.active_gpu_type or cfg.gpu_type,
            "first_ttft_ms": pass1["ttft_ms"],
            "cached_ttft_ms": pass2["ttft_ms"],
            "output_tps": pass2["output_tps"] or pass1["output_tps"],
            "prompt_tokens": pass2["prompt_tokens"],
            "cached_tokens": pass2["cached_tokens"],
            "cache_hit_rate": pass2["cache_hit_rate"],
        }
