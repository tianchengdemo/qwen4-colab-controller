from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from textwrap import dedent
from typing import Mapping


def build_llama_slot_filename(model_file: str, context_size: int) -> str:
    """Build a deterministic, path-safe slot cache filename for llama.cpp."""
    safe_model = re.sub(r"[^a-zA-Z0-9_.-]", "_", Path(model_file).stem)[:64] or "model"
    return f"slot0_{safe_model}_ctx{int(context_size)}.bin"

TRUSTED_REMOTE_CODE_REPOS = {
    "slugger2333/Qwen4-35B-A3B-FP8-Abliterated",
    "Qwen/Qwen4-35B-A3B-FP8",
    "Qwen/Qwen4-35B-A3B",
}


def _encode_params_prelude(runtime_params: Mapping[str, object]) -> str:
    encoded = base64.b64encode(
        json.dumps(dict(runtime_params), ensure_ascii=False).encode("utf-8")
    ).decode("ascii")
    return f"_PARAMS = json.loads(base64.b64decode({encoded!r}).decode('utf-8'))"


_REMOTE_TUNNEL_HELPERS = dedent(
    '''\
    def _probe_public_health(url: str, headers: dict[str, str], timeout: float = 3.0) -> tuple[bool, str]:
        try:
            req = urllib.request.Request(f"{url}/health", headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return True, "200 OK"
                return False, f"HTTP {resp.status}"
        except Exception as exc:
            return False, str(exc)

    def _start_named_tunnel():
        if not (CF_TUNNEL_TOKEN and CF_TUNNEL_PUBLIC_URL):
            return None
        print(f"[remote] Launching fixed Cloudflare Named Tunnel -> {CF_TUNNEL_PUBLIC_URL} ...", flush=True)
        t_env = os.environ.copy()
        t_env["TUNNEL_TOKEN"] = CF_TUNNEL_TOKEN
        log_file = open(TUNNEL_LOG, "w")
        proc = subprocess.Popen(
            [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "run"],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=t_env,
            start_new_session=True,
            close_fds=True,
        )
        headers = {
            "Authorization": f"Bearer {UPSTREAM_API_KEY}",
            "User-Agent": "Mozilla/5.0 (compatible; ColabController/1.0)",
        }
        deadline = time.time() + 45
        registered_at = None
        last_err = "尚未完成建连"
        while time.time() < deadline:
            if proc.poll() is not None:
                print(f"[remote] 固定 Cloudflare Tunnel 提前退出 (exit={proc.returncode})，自动降级至临时隧道...", flush=True)
                subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
                time.sleep(1)
                return None
            if registered_at is None and TUNNEL_LOG.exists() and "Registered tunnel connection" in TUNNEL_LOG.read_text(errors="replace"):
                registered_at = time.time()
            ok, last_err = _probe_public_health(CF_TUNNEL_PUBLIC_URL, headers, timeout=3.0)
            if ok:
                return CF_TUNNEL_PUBLIC_URL
            if registered_at is not None and (time.time() - registered_at >= 18.0):
                print(
                    f"[remote] 固定隧道已连接但公网健康检查失败 ({last_err})，请确认 Cloudflare Zero Trust "
                    "Public Hostname 的 Service URL 已指向 http://127.0.0.1:8000 且未开启质询拦截；本次自动降级至 trycloudflare.com 临时隧道...",
                    flush=True,
                )
                subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
                time.sleep(1)
                return None
            time.sleep(1.5)
        print(f"[remote] 固定 Cloudflare Tunnel 握手超时 ({last_err})，自动降级至临时 trycloudflare.com 隧道...", flush=True)
        subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
        time.sleep(1)
        return None

    def _start_quick_tunnel():
        log_file = open(TUNNEL_LOG, "w")
        proc = subprocess.Popen(
            [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000"],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
        deadline = time.time() + 60
        pattern = re.compile(r"(https://[a-zA-Z0-9-]+\\.trycloudflare\\.com)")
        found_url = ""
        while time.time() < deadline:
            if proc.poll() is not None:
                tail = TUNNEL_LOG.read_text(errors="replace")[-2000:]
                raise RuntimeError(f"cloudflared exited early ({proc.returncode}):\\n{tail}")
            if TUNNEL_LOG.exists():
                content = TUNNEL_LOG.read_text(errors="replace")
                match = pattern.search(content)
                if match:
                    found_url = match.group(1)
                    break
            time.sleep(1)
        if not found_url:
            raise RuntimeError("Timed out waiting for trycloudflare.com tunnel URL")
        headers = {
            "Authorization": f"Bearer {UPSTREAM_API_KEY}",
            "User-Agent": "Mozilla/5.0 (compatible; ColabController/1.0)",
        }
        edge_deadline = time.time() + 12
        while time.time() < edge_deadline:
            ok, _ = _probe_public_health(found_url, headers, timeout=3.0)
            if ok:
                break
            time.sleep(1.5)
        return found_url

    def start_tunnel():
        if globals().get("FORCE_QUICK_TUNNEL", False):
            try:
                return _start_quick_tunnel()
            except Exception as exc:
                print(f"[remote] 影子实例临时隧道启动失败 ({exc})，尝试备用 Named Tunnel ...", flush=True)
                fixed_url = _start_named_tunnel()
                if fixed_url:
                    return fixed_url
                raise
        fixed_url = _start_named_tunnel()
        if fixed_url:
            return fixed_url
        return _start_quick_tunnel()
    '''
).rstrip()


_REMOTE_RCLONE_HELPERS = dedent(
    '''\
    def _rclone_remote_root() -> str:
        clean = str(DRIVE_CACHE_DIR or "/content/drive/MyDrive/colab-llm-cache").strip().rstrip("/")
        prefix = "/content/drive/MyDrive/"
        if clean.startswith(prefix):
            rel = clean[len(prefix):].strip("/")
        elif clean == "/content/drive/MyDrive":
            rel = "colab-llm-cache"
        else:
            rel = clean.strip("/") or "colab-llm-cache"
        return f"gdrive:{rel}"

    def _rclone_env() -> dict[str, str]:
        env = os.environ.copy()
        env["RCLONE_CONFIG_GDRIVE_TYPE"] = "drive"
        env["RCLONE_CONFIG_GDRIVE_SCOPE"] = "drive.file"
        env["RCLONE_CONFIG_GDRIVE_TOKEN"] = DRIVE_RCLONE_TOKEN
        return env

    def _ensure_rclone_bin() -> str | None:
        if not (ENABLE_DRIVE_CACHE and DRIVE_RCLONE_TOKEN):
            return None
        existing = shutil.which("rclone")
        if existing:
            return existing
        target = Path("/usr/local/bin/rclone")
        if target.exists() and os.access(target, os.X_OK):
            return str(target)
        zip_tmp = Path("/tmp/rclone.zip")
        try:
            print("[remote] Installing rclone for passwordless Google Drive cache...", flush=True)
            subprocess.run(
                ["curl", "-sSL", "--max-time", "25", "https://downloads.rclone.org/rclone-current-linux-amd64.zip", "-o", str(zip_tmp)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            with zipfile.ZipFile(zip_tmp, "r") as zf:
                member = next((m for m in zf.namelist() if m.endswith("/rclone") or m == "rclone"), None)
                if member:
                    with zf.open(member) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    os.chmod(target, 0o755)
                    return str(target)
        except Exception:
            pass
        finally:
            try:
                zip_tmp.unlink(missing_ok=True)
            except Exception:
                pass
        try:
            subprocess.run(["apt-get", "-qq", "install", "-y", "rclone"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return shutil.which("rclone")
        except Exception:
            return None

    def _rclone_pull(rel_path: str, local_dst: Path, min_bytes: int = 1024) -> bool:
        rbin = _ensure_rclone_bin()
        if not rbin:
            return False
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        part = local_dst.with_name(local_dst.name + ".part")
        remote = f"{_rclone_remote_root()}/{rel_path.lstrip('/')}"
        try:
            res = subprocess.run(
                [rbin, "copyto", remote, str(part), "--drive-chunk-size", "64M", "--quiet"],
                env=_rclone_env(),
                timeout=360,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if res.returncode == 0 and part.is_file() and part.stat().st_size >= min_bytes:
                part.replace(local_dst)
                print(f"[remote] Restored {rel_path} from Google Drive (rclone)", flush=True)
                return True
        except Exception:
            pass
        try:
            part.unlink(missing_ok=True)
        except Exception:
            pass
        return False

    def _rclone_push(local_src: Path, rel_path: str, overwrite: bool = False, timeout: int = 360) -> bool:
        if not local_src.is_file():
            return False
        rbin = _ensure_rclone_bin()
        if not rbin:
            return False
        remote = f"{_rclone_remote_root()}/{rel_path.lstrip('/')}"
        cmd = [rbin, "copyto", str(local_src), remote, "--drive-chunk-size", "64M", "--quiet"]
        if not overwrite:
            cmd.append("--ignore-existing")
        try:
            res = subprocess.run(
                cmd,
                env=_rclone_env(),
                timeout=timeout,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if res.returncode == 0:
                print(f"[remote] Synced {rel_path} to Google Drive (rclone)", flush=True)
                return True
        except Exception:
            pass
        return False
    '''
).rstrip()


_REMOTE_LLAMA_ENGINE_HELPERS = dedent(
    '''\
    MODEL_DIR = Path("/content/models/qwen4")
    PREBUILT_DIR = Path("/content/llama-prebuilt")
    LLAMA_DIR = Path("/content/llama.cpp")
    LLAMA_BIN = LLAMA_DIR / "build/bin/llama-server"
    LLAMA_SERVER_LOG = Path("/content/llama_server.log")

    def _resolve_drive_cache() -> Path | None:
        if not ENABLE_DRIVE_CACHE:
            return None
        mydrive = Path("/content/drive/MyDrive")
        if not mydrive.is_dir():
            return None
        try:
            root = Path(DRIVE_CACHE_DIR)
            root.mkdir(parents=True, exist_ok=True)
            return root
        except Exception as exc:
            print(f"[remote] Google Drive cache dir unavailable ({exc}), fallback to local disk", flush=True)
            return None

    def _ensure_hf_env(force_upgrade: bool = False):
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        if HF_TOKEN:
            os.environ["HF_TOKEN"] = HF_TOKEN
        else:
            os.environ.pop("HF_TOKEN", None)
            os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
            os.environ["HF_HUB_VERBOSITY"] = "error"
        if not force_upgrade:
            try:
                import huggingface_hub  # noqa: F401
                return
            except ImportError:
                pass
        run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub"])

    def _copy_if_space(src: Path, dst: Path, min_margin_gb: float = 2.0) -> bool:
        try:
            file_sz = src.stat().st_size
            free_bytes = shutil.disk_usage(dst.parent).free
            if free_bytes < file_sz + int(min_margin_gb * (1024 ** 3)):
                return False
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copyfile(src, tmp)
            tmp.replace(dst)
            return True
        except Exception as exc:
            print(f"[remote] Cache copy skipped ({dst.name}): {exc}", flush=True)
            return False

    def _expand_gguf_shards(rel_file: str) -> list[str]:
        m = re.search(r"^(.*)-(\\d{5})-of-(\\d{5})\\.gguf$", rel_file)
        if m:
            prefix, _idx, total_str = m.group(1), int(m.group(2)), m.group(3)
            total = int(total_str)
            if 1 <= total <= 16:
                return [f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
        return [rel_file]

    def ensure_hf_download(
        vram_gb: float = 40.0,
        *,
        hf_repo: str | None = None,
        model_file: str | None = None,
    ) -> tuple[Path, bool]:
        stage("installing")
        target_repo = str(hf_repo or HF_REPO)
        target_file = str(model_file or MODEL_FILE)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        shards = _expand_gguf_shards(target_file)
        min_shard_bytes = 50 * 1024 * 1024
        primary_local = MODEL_DIR / shards[0]
        if all((MODEL_DIR / s).exists() and (MODEL_DIR / s).stat().st_size >= min_shard_bytes for s in shards):
            total_gb = sum((MODEL_DIR / s).stat().st_size for s in shards) / (1024 ** 3)
            print(
                f"[remote] Model already present: {primary_local} ({len(shards)} shard(s), {total_gb:.2f} GiB)",
                flush=True,
            )
            return primary_local, False

        if shutil.disk_usage("/content").free < 75 * (1024 ** 3):
            keep_paths = {str((MODEL_DIR / s).resolve()) for s in shards}
            for old_gguf in MODEL_DIR.rglob("*.gguf"):
                if "mmproj" in old_gguf.name.lower():
                    continue
                try:
                    if str(old_gguf.resolve()) not in keep_paths:
                        print(f"[remote] Freeing disk space by removing old weight: {old_gguf}", flush=True)
                        old_gguf.unlink()
                except Exception:
                    pass

        drive_root = _resolve_drive_cache()
        drive_used = False
        if drive_root is not None:
            drive_shards = [drive_root / "gguf" / s for s in shards]
            if all(dm.exists() and dm.stat().st_size >= min_shard_bytes for dm in drive_shards):
                drive_used = True
                need_bytes = sum(dm.stat().st_size for dm in drive_shards)
                free_local = shutil.disk_usage(MODEL_DIR).free
                if free_local >= need_bytes + int(3.0 * (1024 ** 3)):
                    for dm, s in zip(drive_shards, shards):
                        dst_s = MODEL_DIR / s
                        dst_s.parent.mkdir(parents=True, exist_ok=True)
                        if not _copy_if_space(dm, dst_s, min_margin_gb=1.0):
                            print(f"[remote] 本地磁盘空间紧凑，直接从 Google Drive 读取权重: {drive_shards[0]}", flush=True)
                            return drive_shards[0], True
                    print(f"[remote] Restored {target_file} ({len(shards)} shard(s)) from Google Drive cache -> {primary_local}", flush=True)
                    return primary_local, True
                print(f"[remote] 本地磁盘空间紧凑，直接从 Google Drive 读取权重: {drive_shards[0]}", flush=True)
                return drive_shards[0], True

        _ensure_hf_env()
        from huggingface_hub import hf_hub_download

        downloaded_shards: list[tuple[str, Path]] = []
        try:
            for s in shards:
                local_s = MODEL_DIR / s
                local_s.parent.mkdir(parents=True, exist_ok=True)
                if local_s.exists() and local_s.stat().st_size >= min_shard_bytes:
                    continue
                if drive_root is not None:
                    dm = drive_root / "gguf" / s
                    if dm.exists() and dm.stat().st_size >= min_shard_bytes and _copy_if_space(dm, local_s, min_margin_gb=2.0):
                        drive_used = True
                        print(f"[remote] Restored shard {s} from Google Drive cache", flush=True)
                        continue
                if _rclone_pull(f"gguf/{s}", local_s, min_bytes=min_shard_bytes):
                    drive_used = True
                    continue
                print(f"[remote] Downloading {s} from {target_repo} ...", flush=True)
                kwargs = {"repo_id": target_repo, "filename": s, "local_dir": str(MODEL_DIR)}
                if HF_TOKEN:
                    kwargs["token"] = HF_TOKEN
                dl = Path(hf_hub_download(**kwargs))
                downloaded_shards.append((s, dl))
                print(f"[remote] Download complete: {dl}", flush=True)
            target_out = primary_local
        except Exception as exc:
            if "qwen4-35b-a3b" in target_repo.lower():
                fb_repo = "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF"
                if vram_gb >= 72.0:
                    fb_file = "Q6_K/Qwen4-35B-A3B-abliterated-Q6_K-00001-of-00002.gguf"
                elif vram_gb >= 36.0:
                    fb_file = "Qwen4-35B-A3B-abliterated-Q4_K_M.gguf"
                else:
                    fb_file = "Qwen4-35B-A3B-abliterated-IQ4_NL.gguf"
                if (fb_repo, fb_file) != (target_repo, target_file):
                    print(
                        f"[remote] 从 {target_repo} 下载 {target_file} 失败 ({exc})，"
                        f"自动跨仓回退至免 Token 仓库 {fb_repo} ({fb_file}) ...",
                        flush=True,
                    )
                    fb_shards = _expand_gguf_shards(fb_file)
                    downloaded_shards = []
                    for fs in fb_shards:
                        local_fs = MODEL_DIR / fs
                        local_fs.parent.mkdir(parents=True, exist_ok=True)
                        if not (local_fs.exists() and local_fs.stat().st_size >= min_shard_bytes):
                            fb_kwargs = {"repo_id": fb_repo, "filename": fs, "local_dir": str(MODEL_DIR)}
                            if HF_TOKEN:
                                fb_kwargs["token"] = HF_TOKEN
                            dl_fs = Path(hf_hub_download(**fb_kwargs))
                            downloaded_shards.append((fs, dl_fs))
                            print(f"[remote] Download complete: {dl_fs}", flush=True)
                    target_out = MODEL_DIR / fb_shards[0]
                else:
                    raise
            else:
                raise

        if drive_root is not None and downloaded_shards:
            for rel_s, dl_path in downloaded_shards:
                if not dl_path.exists():
                    continue
                drive_dst = drive_root / "gguf" / rel_s
                drive_dst.parent.mkdir(parents=True, exist_ok=True)
                if not drive_dst.exists() and _copy_if_space(dl_path, drive_dst, min_margin_gb=2.0):
                    drive_used = True
                    print(f"[remote] Saved {rel_s} to Google Drive cache for next boot", flush=True)
        elif ENABLE_DRIVE_CACHE and DRIVE_RCLONE_TOKEN and downloaded_shards:
            for rel_s, dl_path in downloaded_shards:
                if dl_path.exists() and _rclone_push(dl_path, f"gguf/{rel_s}", overwrite=False):
                    drive_used = True
        return target_out, drive_used

    def ensure_mmproj_download(*, hf_repo: str | None = None, mmproj_file: str | None = None) -> Path | None:
        if not ENABLE_VISION:
            return None
        target_repo = str(hf_repo or HF_REPO)
        target_mm_cfg = str(MMPROJ_FILE if mmproj_file is None else mmproj_file).strip()
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        drive_root = _resolve_drive_cache()

        candidates: list[str] = []
        if target_mm_cfg:
            candidates.append(target_mm_cfg)

        for existing in MODEL_DIR.glob("*mmproj*.gguf"):
            if existing.stat().st_size > 50 * 1024 * 1024:
                if not candidates or existing.name == candidates[0]:
                    print(f"[remote] Vision mmproj already present: {existing}", flush=True)
                    return existing

        if drive_root is not None:
            drive_gguf_dir = drive_root / "gguf"
            for d_cand in candidates:
                drive_mm = drive_gguf_dir / d_cand
                if drive_mm.exists() and drive_mm.stat().st_size > 50 * 1024 * 1024:
                    local_mm = MODEL_DIR / d_cand
                    if _copy_if_space(drive_mm, local_mm, min_margin_gb=2.0):
                        print(f"[remote] Restored vision {d_cand} from Google Drive cache", flush=True)
                        return local_mm
                    return drive_mm

        for d_cand in candidates:
            local_mm = MODEL_DIR / d_cand
            if _rclone_pull(f"gguf/{d_cand}", local_mm, min_bytes=50 * 1024 * 1024):
                return local_mm

        _ensure_hf_env()
        from huggingface_hub import HfApi, hf_hub_download

        try:
            if not candidates:
                files = HfApi().list_repo_files(repo_id=target_repo, token=HF_TOKEN or None)
                mm_files = [f for f in files if "mmproj" in f.lower() and f.lower().endswith(".gguf")]
                mm_files.sort(key=lambda n: (0 if "bf16" in n.lower() else (1 if "f16" in n.lower() else 2), n))
                candidates = mm_files[:1]
            for fname in candidates:
                try:
                    kwargs = {"repo_id": target_repo, "filename": fname, "local_dir": str(MODEL_DIR)}
                    if HF_TOKEN:
                        kwargs["token"] = HF_TOKEN
                    downloaded = Path(hf_hub_download(**kwargs))
                    print(f"[remote] Vision mmproj downloaded: {downloaded}", flush=True)
                    if drive_root is not None and downloaded.exists():
                        drive_gguf_dir = drive_root / "gguf"
                        drive_gguf_dir.mkdir(parents=True, exist_ok=True)
                        _copy_if_space(downloaded, drive_gguf_dir / Path(fname).name, min_margin_gb=1.0)
                    elif ENABLE_DRIVE_CACHE and DRIVE_RCLONE_TOKEN and downloaded.exists():
                        _rclone_push(downloaded, f"gguf/{Path(fname).name}", overwrite=False)
                    return downloaded
                except Exception:
                    if fname == target_mm_cfg:
                        files = HfApi().list_repo_files(repo_id=target_repo, token=HF_TOKEN or None)
                        for alt in sorted(
                            [f for f in files if "mmproj" in f.lower() and f.lower().endswith(".gguf")],
                            key=lambda n: (0 if "bf16" in n.lower() else (1 if "f16" in n.lower() else 2), n),
                        ):
                            if alt != fname:
                                kw2 = {"repo_id": target_repo, "filename": alt, "local_dir": str(MODEL_DIR)}
                                if HF_TOKEN:
                                    kw2["token"] = HF_TOKEN
                                downloaded = Path(hf_hub_download(**kw2))
                                print(f"[remote] Vision mmproj auto-matched: {downloaded}", flush=True)
                                return downloaded
        except Exception as exc:
            print(f"[remote] 当前仓库直接探测 mmproj 跳过 ({exc})", flush=True)

        fallback_mmproj_repo = "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF"
        if "qwen4-35b-a3b" in target_repo.lower() and target_repo != fallback_mmproj_repo:
            target_mm = target_mm_cfg or "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf"
            try:
                kw_fb = {"repo_id": fallback_mmproj_repo, "filename": target_mm, "local_dir": str(MODEL_DIR)}
                if HF_TOKEN:
                    kw_fb["token"] = HF_TOKEN
                downloaded = Path(hf_hub_download(**kw_fb))
                print(f"[remote] 当前仓库不含 mmproj，已自动从同源仓库获取视觉权重: {downloaded}", flush=True)
                if drive_root is not None and downloaded.exists():
                    drive_gguf_dir = drive_root / "gguf"
                    drive_gguf_dir.mkdir(parents=True, exist_ok=True)
                    _copy_if_space(downloaded, drive_gguf_dir / downloaded.name, min_margin_gb=1.0)
                elif ENABLE_DRIVE_CACHE and DRIVE_RCLONE_TOKEN and downloaded.exists():
                    _rclone_push(downloaded, f"gguf/{downloaded.name}", overwrite=False)
                return downloaded
            except Exception as exc2:
                print(f"[remote] 同源视觉投影权重回退拉取失败 ({exc2})", flush=True)

        print("[remote] 未检测到兼容的 mmproj 视觉投影权重，自动以纯文本模式启动", flush=True)
        return None

    def _collect_ld_path(base_dir: Path) -> str:
        dirs = []
        seen = set()
        for p in base_dir.rglob("*.so*"):
            d = str(p.parent)
            if d not in seen:
                seen.add(d)
                dirs.append(d)
        return ":".join(dirs)

    def _detect_cuda_version() -> tuple[int, int]:
        try:
            out = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT)
            m = re.search(r"CUDA Version:\\s*(\\d+)\\.(\\d+)", out)
            if m:
                return int(m.group(1)), int(m.group(2))
        except Exception:
            pass
        return (12, 8)

    def _check_prebuilt_llama_bin(bin_path: Path, ld_extra: str) -> bool:
        test_env = os.environ.copy()
        if ld_extra:
            test_env["LD_LIBRARY_PATH"] = f"{ld_extra}:{test_env.get('LD_LIBRARY_PATH', '')}".strip(":")
        chk = subprocess.run([str(bin_path), "--version"], env=test_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if chk.returncode != 0:
            print(f"[remote] Prebuilt llama-server check failed (exit={chk.returncode}): {(chk.stdout or '')[-300:]}", flush=True)
            return False
        try:
            hlp = subprocess.run([str(bin_path), "--help"], env=test_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15)
            if "--list-devices" in (hlp.stdout or ""):
                devs = subprocess.run([str(bin_path), "--list-devices"], env=test_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15)
                dev_out = (devs.stdout or "").lower()
                if devs.returncode != 0 or ("cuda" not in dev_out and "nvidia" not in dev_out):
                    print(f"[remote] Prebuilt llama-server 未检测到可用 CUDA GPU 设备 ({(devs.stdout or '').strip()[:200]})，回退原生源码编译...", flush=True)
                    return False
        except Exception as exc:
            print(f"[remote] Prebuilt device check warning ({exc})", flush=True)
        return True

    def _try_install_prebuilt_llama() -> tuple[Path, str] | None:
        if PREBUILT_DIR.exists():
            for candidate in PREBUILT_DIR.rglob("llama-server"):
                if candidate.is_file():
                    os.chmod(candidate, 0o755)
                    ld_extra = _collect_ld_path(PREBUILT_DIR)
                    if _check_prebuilt_llama_bin(candidate, ld_extra):
                        print(f"[remote] Reusing prebuilt llama-server: {candidate}", flush=True)
                        return candidate, ld_extra

        drive_root = _resolve_drive_cache()
        drive_prebuilt = (drive_root / "llama-prebuilt.tar.gz") if drive_root else None
        if drive_prebuilt and drive_prebuilt.exists():
            try:
                PREBUILT_DIR.mkdir(parents=True, exist_ok=True)
                run(["tar", "-xzf", str(drive_prebuilt), "-C", str(PREBUILT_DIR)])
                bin_path = next((p for p in PREBUILT_DIR.rglob("llama-server") if p.is_file()), None)
                if bin_path:
                    os.chmod(bin_path, 0o755)
                    ld_extra = _collect_ld_path(PREBUILT_DIR)
                    if _check_prebuilt_llama_bin(bin_path, ld_extra):
                        print(f"[remote] Restored prebuilt llama-server from Google Drive cache: {bin_path}", flush=True)
                        return bin_path, ld_extra
            except Exception:
                shutil.rmtree(PREBUILT_DIR, ignore_errors=True)

        rclone_archive = Path("/tmp/llama-prebuilt-rclone.tar.gz")
        if _rclone_pull("prebuilt/llama-prebuilt.tar.gz", rclone_archive, min_bytes=5 * 1024 * 1024):
            try:
                PREBUILT_DIR.mkdir(parents=True, exist_ok=True)
                run(["tar", "-xzf", str(rclone_archive), "-C", str(PREBUILT_DIR)])
                bin_path = next((p for p in PREBUILT_DIR.rglob("llama-server") if p.is_file()), None)
                if bin_path:
                    os.chmod(bin_path, 0o755)
                    ld_extra = _collect_ld_path(PREBUILT_DIR)
                    if _check_prebuilt_llama_bin(bin_path, ld_extra):
                        print(f"[remote] Restored prebuilt llama-server from Google Drive (rclone): {bin_path}", flush=True)
                        rclone_archive.unlink(missing_ok=True)
                        return bin_path, ld_extra
            except Exception:
                shutil.rmtree(PREBUILT_DIR, ignore_errors=True)
            finally:
                rclone_archive.unlink(missing_ok=True)

        driver_cuda = _detect_cuda_version()
        print(f"[remote] Checking prebuilt llama.cpp CUDA release (driver CUDA {driver_cuda[0]}.{driver_cuda[1]})...", flush=True)
        try:
            req = urllib.request.Request(
                "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8",
                headers={"User-Agent": "qwen4-colab-controller", "Accept": "application/vnd.github+json"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                releases = json.loads(resp.read().decode("utf-8"))

            selected_bin = None
            selected_cudart = None
            for rel in releases:
                assets = rel.get("assets") or []
                cuda_bins = []
                for a in assets:
                    name = a.get("name", "")
                    m = re.match(r"^llama-[^/]+-bin-ubuntu-cuda-(\\d+)\\.(\\d+)-x64\\.tar\\.gz$", name)
                    if m:
                        ver = (int(m.group(1)), int(m.group(2)))
                        cuda_bins.append((ver, a, assets))
                if not cuda_bins:
                    continue
                compatible = [x for x in cuda_bins if x[0] <= driver_cuda]
                chosen = max(compatible, key=lambda x: x[0]) if compatible else min(cuda_bins, key=lambda x: x[0])
                ver, bin_asset, all_assets = chosen
                selected_bin = bin_asset
                ver_str = f"{ver[0]}.{ver[1]}"
                selected_cudart = next(
                    (
                        a
                        for a in all_assets
                        if f"-bin-ubuntu-cuda-{ver_str}-x64.tar.gz" in a.get("name", "")
                        and a.get("name", "").startswith("cudart-llama-")
                    ),
                    None,
                )
                break

            if not selected_bin:
                return None

            if PREBUILT_DIR.exists():
                shutil.rmtree(PREBUILT_DIR, ignore_errors=True)
            PREBUILT_DIR.mkdir(parents=True, exist_ok=True)

            for asset in [x for x in (selected_cudart, selected_bin) if x]:
                tgz_path = PREBUILT_DIR / asset["name"]
                print(f"[remote] Downloading prebuilt {asset['name']} ...", flush=True)
                run(["curl", "-fSL", "--retry", "2", asset["browser_download_url"], "-o", str(tgz_path)])
                run(["tar", "-xzf", str(tgz_path), "-C", str(PREBUILT_DIR)])
                tgz_path.unlink(missing_ok=True)

            bin_path = next((p for p in PREBUILT_DIR.rglob("llama-server") if p.is_file()), None)
            if not bin_path:
                return None
            os.chmod(bin_path, 0o755)
            ld_extra = _collect_ld_path(PREBUILT_DIR)
            if not _check_prebuilt_llama_bin(bin_path, ld_extra):
                return None
            print(f"[remote] Prebuilt llama-server ready: {bin_path}", flush=True)
            if drive_root is not None and drive_prebuilt is not None and not drive_prebuilt.exists():
                try:
                    if shutil.disk_usage(drive_root).free >= 1024 ** 3:
                        tmp_arc = drive_prebuilt.with_suffix(".tar.gz.tmp")
                        run(["tar", "-czf", str(tmp_arc), "-C", str(PREBUILT_DIR), "."])
                        tmp_arc.replace(drive_prebuilt)
                        print("[remote] Cached prebuilt llama-server to Google Drive", flush=True)
                except Exception:
                    pass
            elif ENABLE_DRIVE_CACHE and DRIVE_RCLONE_TOKEN:
                tmp_arc = Path("/tmp/llama-prebuilt-upload.tar.gz")
                try:
                    subprocess.run(["tar", "-czf", str(tmp_arc), "-C", str(PREBUILT_DIR), "."], check=True)
                    _rclone_push(tmp_arc, "prebuilt/llama-prebuilt.tar.gz", overwrite=False, timeout=90)
                except Exception:
                    pass
                finally:
                    tmp_arc.unlink(missing_ok=True)
            return bin_path, ld_extra
        except Exception as exc:
            print(f"[remote] Prebuilt llama.cpp unavailable ({exc}), falling back to native CUDA source build...", flush=True)
            return None

    def ensure_llama_server() -> tuple[Path, str]:
        if LLAMA_BIN.exists():
            print(f"[remote] Reusing compiled llama-server: {LLAMA_BIN}", flush=True)
            return LLAMA_BIN, str(LLAMA_DIR / "build/bin")

        prebuilt = _try_install_prebuilt_llama()
        if prebuilt is not None:
            return prebuilt
        run(["apt-get", "-qq", "update"])
        run(["apt-get", "-qq", "install", "-y", "ninja-build", "cmake", "libcurl4-openssl-dev"])
        if not LLAMA_DIR.exists():
            run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(LLAMA_DIR)])
        else:
            run(["git", "-C", str(LLAMA_DIR), "pull"])
        run([
            "cmake", "-S", str(LLAMA_DIR), "-B", str(LLAMA_DIR / "build"), "-G", "Ninja",
            "-DGGML_CUDA=ON",
            "-DCMAKE_CUDA_ARCHITECTURES=native",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
        ])
        nproc = str(os.cpu_count() or 4)
        build_env = os.environ.copy()
        if Path("/usr/local/cuda").is_dir():
            build_env["CUDA_HOME"] = "/usr/local/cuda"
            build_env["CUDA_PATH"] = "/usr/local/cuda"
            build_env["PATH"] = f"/usr/local/cuda/bin:{build_env.get('PATH', '')}"
        build_env["NINJA_STATUS"] = "[%f/%t] "
        run(["cmake", "--build", str(LLAMA_DIR / "build"), "--target", "llama-server", "-j", nproc], env=build_env)
        return LLAMA_BIN, str(LLAMA_DIR / "build/bin")

    def _resolve_slot_save_dir() -> Path | None:
        if not ENABLE_KV_SLOT_PERSISTENCE:
            return None
        drive_root = _resolve_drive_cache()
        if drive_root is not None:
            try:
                if shutil.disk_usage(drive_root).free >= 4 * (1024 ** 3):
                    sdir = drive_root / "kv_slots"
                    sdir.mkdir(parents=True, exist_ok=True)
                    return sdir
            except Exception:
                pass
        local_dir = Path("/content/kv_slots")
        local_dir.mkdir(parents=True, exist_ok=True)
        return local_dir

    def start_llama_server(
        llama_bin: Path,
        extra_ld_path: str,
        model_path: Path,
        vram_gb: float = 40.0,
        ram_gb: float = 50.0,
        mmproj_path: Path | None = None,
        *,
        offload_ngram: bool | None = None,
        parallel_slots: str | None = None,
        context_size: str | None = None,
        slot_filename: str | None = None,
    ) -> bool:
        stage("loading")
        use_offload_ngram = OFFLOAD_NGRAM if offload_ngram is None else bool(offload_ngram)
        use_parallel = str(PARALLEL_SLOTS if parallel_slots is None else parallel_slots)
        use_ctx = str(CONTEXT_SIZE if context_size is None else context_size)
        eff_slot_fn = str(SLOT_FILENAME if slot_filename is None else slot_filename).strip()
        srv_env = os.environ.copy()
        if Path("/usr/local/cuda").is_dir():
            srv_env.setdefault("CUDA_HOME", "/usr/local/cuda")
            srv_env.setdefault("CUDA_PATH", "/usr/local/cuda")
            srv_env["PATH"] = f"/usr/local/cuda/bin:{srv_env.get('PATH', '')}"
        if extra_ld_path:
            srv_env["LD_LIBRARY_PATH"] = f"{extra_ld_path}:{srv_env.get('LD_LIBRARY_PATH', '')}".strip(":")
        srv_env["LLAMA_API_KEY"] = UPSTREAM_API_KEY

        help_out = subprocess.check_output([str(llama_bin), "--help"], text=True, stderr=subprocess.STDOUT, env=srv_env)
        if vram_gb >= 70.0:
            batch_sz = "4096"
            ubatch_sz = "2048"
        elif vram_gb >= 36.0:
            batch_sz = "4096"
            ubatch_sz = "1024"
        else:
            batch_sz = "2048" if mmproj_path is None else "1536"
            ubatch_sz = "512"
        logical_cpus = os.cpu_count() or 4
        gen_threads = str(max(2, min(8, logical_cpus // 2 if logical_cpus >= 4 else logical_cpus)))
        batch_threads = str(max(4, min(16, logical_cpus)))

        vision_args = []
        if mmproj_path is not None and "--mmproj" in help_out:
            vision_args = ["--mmproj", str(mmproj_path)]
            if "--image-min-tokens" in help_out:
                vision_args += ["--image-min-tokens", "1024"]
            if vram_gb < 30.0 and "--image-max-tokens" in help_out:
                vision_args += ["--image-max-tokens", "2048"]
            if vram_gb < 30.0 and "--mtmd-batch-max-tokens" in help_out:
                vision_args += ["--mtmd-batch-max-tokens", "512"]
            if vram_gb < 28.0 and "--no-mmproj-offload" in help_out:
                vision_args += ["--no-mmproj-offload"]

        total_model_bytes = 0
        try:
            shard_names = _expand_gguf_shards(model_path.name)
            for sn in shard_names:
                sp = model_path.parent / sn
                if sp.exists():
                    total_model_bytes += sp.stat().st_size
        except Exception:
            pass
        if total_model_bytes <= 0 and model_path.exists():
            total_model_bytes = model_path.stat().st_size
        total_model_gb = total_model_bytes / (1024 ** 3)
        use_f16_kv = (vram_gb >= 72.0) and ((vram_gb - total_model_gb) >= 26.0)
        kv_dtype = "f16" if use_f16_kv else "q8_0"
        print(f"[remote] llama.cpp model_size={total_model_gb:.2f} GiB, vram={vram_gb:.2f} GiB -> KV cache={kv_dtype}", flush=True)

        base_cmd = [
            str(llama_bin),
            "-m", str(model_path),
            "--host", "127.0.0.1",
            "--port", "8000",
            "--alias", MODEL_ALIAS,
            "-c", use_ctx,
            "--parallel", use_parallel,
            "-b", batch_sz,
            "-ub", ubatch_sz,
            "-t", gen_threads,
            "--flash-attn", "on",
            "--jinja",
            "--cache-type-k", kv_dtype,
            "--cache-type-v", kv_dtype,
        ]
        if "--threads-batch" in help_out:
            base_cmd += ["--threads-batch", batch_threads]
        if "--prio" in help_out:
            base_cmd += ["--prio", "2"]
        if "--no-ui" in help_out:
            base_cmd += ["--no-ui"]
        elif "--no-webui" in help_out:
            base_cmd += ["--no-webui"]
        if use_offload_ngram:
            base_cmd += ["-ot", "per_layer_token_embd=CPU"]
        if "--fit" in help_out:
            base_cmd += ["--fit", "on"]
            if "--fit-target" in help_out:
                if mmproj_path is not None and "--no-mmproj-offload" not in vision_args:
                    fit_target_mb = "2560" if vram_gb >= 60.0 else "3072"
                elif mmproj_path is not None:
                    fit_target_mb = "1536"
                else:
                    fit_target_mb = "1024"
                base_cmd += ["--fit-target", fit_target_mb]
        else:
            base_cmd += ["-ngl", "99"]
        is_drive_direct = str(model_path).startswith("/content/drive/")
        if "--lazy-mode" in help_out and (ram_gb < 45.0 or is_drive_direct):
            base_cmd += ["--lazy-mode", "on"]
        if "--cont-batching" in help_out:
            base_cmd += ["--cont-batching"]
        if "--metrics" in help_out:
            base_cmd += ["--metrics"]
        if "--slots" in help_out:
            base_cmd += ["--slots"]
        if "--api-key" in help_out and "LLAMA_API_KEY" not in help_out:
            base_cmd += ["--api-key", UPSTREAM_API_KEY]

        slot_dir = _resolve_slot_save_dir()
        kv_opt_args = []
        if "--kv-unified" in help_out:
            kv_opt_args += ["--kv-unified"]
        if "--cache-ram" in help_out:
            cache_ram_mb = "16384" if ram_gb >= 80.0 else ("8192" if ram_gb >= 45.0 else "0")
            kv_opt_args += ["--cache-ram", cache_ram_mb]
        if "--slot-prompt-similarity" in help_out:
            kv_opt_args += ["--slot-prompt-similarity", "0.1"]
        if not vision_args and "--cache-reuse" in help_out:
            kv_opt_args += ["--cache-reuse", "256"]
        if slot_dir is not None and "--slot-save-path" in help_out:
            kv_opt_args += ["--slot-save-path", str(slot_dir)]

        mtp_args = []
        if ENABLE_MTP and "--spec-type" in help_out and "draft-mtp" in help_out:
            mtp_args = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]

        attempts = []
        if vision_args:
            if vram_gb >= 28.0:
                if mtp_args:
                    attempts.append(("MTP + 视觉 + KV优化", base_cmd + vision_args + kv_opt_args + mtp_args, True))
                if kv_opt_args:
                    attempts.append(("标准解码 + 视觉 + KV优化", base_cmd + vision_args + kv_opt_args, True))
                if "--no-mmproj-offload" in help_out and "--no-mmproj-offload" not in vision_args:
                    attempts.append(
                        ("标准解码 + 视觉(CPU投影) + KV优化", base_cmd + vision_args + ["--no-mmproj-offload"] + kv_opt_args, True)
                    )
            else:
                # 24GB 级 (如 L4) 已开启 CPU 视觉投影，优先以标准解码一步到位就绪，避免 MTP 启动期争抢显存反复试错
                if kv_opt_args:
                    attempts.append(("标准解码 + 视觉(CPU投影) + KV优化", base_cmd + vision_args + kv_opt_args, True))
                if mtp_args:
                    attempts.append(("MTP + 视觉(CPU投影) + KV优化", base_cmd + vision_args + kv_opt_args + mtp_args, True))
                if "--no-mmproj-offload" in help_out and "--no-mmproj-offload" not in vision_args:
                    attempts.append(
                        ("标准解码 + 视觉(强制CPU投影) + KV优化", base_cmd + vision_args + ["--no-mmproj-offload"] + kv_opt_args, True)
                    )
        else:
            if mtp_args:
                attempts.append(("MTP + KV优化", base_cmd + kv_opt_args + mtp_args, False))
            if kv_opt_args:
                attempts.append(("标准解码 + KV优化", base_cmd + kv_opt_args, False))
        if use_f16_kv:
            q8_base = [
                "q8_0" if (i > 0 and base_cmd[i - 1] in ("--cache-type-k", "--cache-type-v")) else tok
                for i, tok in enumerate(base_cmd)
            ]
            if vision_args:
                attempts.append(("标准解码 + 视觉 + q8_0 KV 兜底", q8_base + vision_args + kv_opt_args, True))
            else:
                attempts.append(("标准解码 + q8_0 KV 兜底", q8_base + kv_opt_args, False))
        attempts.append(("稳健基础模式", base_cmd, False))

        def _parse_flag_val(cmd_list: list[str], flag: str, default: str = "") -> str:
            for i, tok in enumerate(cmd_list):
                if tok == flag and i + 1 < len(cmd_list):
                    return str(cmd_list[i + 1])
            return default

        last_tail = ""
        for idx, (label, cmd, using_vision) in enumerate(attempts):
            print(f"[remote] Launching llama-server ({label}): {' '.join(cmd)}", flush=True)
            log_file = open(LLAMA_SERVER_LOG, "w")
            proc = subprocess.Popen(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=srv_env,
                start_new_session=True,
                close_fds=True,
            )
            print("[remote] Waiting for llama-server /health ...", flush=True)
            deadline = time.time() + 360
            early_exit = False
            while time.time() < deadline:
                if proc.poll() is not None:
                    last_tail = LLAMA_SERVER_LOG.read_text(errors="replace")[-3000:]
                    early_exit = True
                    break
                try:
                    req = urllib.request.Request(
                        "http://127.0.0.1:8000/health",
                        headers={"Authorization": f"Bearer {UPSTREAM_API_KEY}"},
                    )
                    with urllib.request.urlopen(req, timeout=2) as resp:
                        if resp.status == 200:
                            log_snap = LLAMA_SERVER_LOG.read_text(errors="replace") if LLAMA_SERVER_LOG.exists() else ""
                            has_next_vision = any(a[2] for a in attempts[idx + 1:])
                            if (
                                using_vision
                                and has_next_vision
                                and ("cudaMalloc failed" in log_snap or "failed to allocate CUDA" in log_snap)
                            ):
                                print("[remote] 检测到视觉组件启动期 CUDA 显存不足，自动切换至 CPU 视觉投影方案重试...", flush=True)
                                last_tail = log_snap[-3000:]
                                early_exit = True
                                break
                            print(f"[remote] llama-server is healthy ({label})!", flush=True)
                            _warmup_inference()
                            if slot_dir is not None and eff_slot_fn:
                                slot_file = slot_dir / eff_slot_fn
                                if not (slot_file.is_file() and slot_file.stat().st_size > 1024):
                                    _rclone_pull(f"kv_slots/{eff_slot_fn}", slot_file, min_bytes=1024)
                                if slot_file.is_file() and slot_file.stat().st_size > 1024:
                                    try:
                                        r_req = urllib.request.Request(
                                            "http://127.0.0.1:8000/slots/0?action=restore",
                                            data=json.dumps({"filename": eff_slot_fn}).encode("utf-8"),
                                            headers={
                                                "Authorization": f"Bearer {UPSTREAM_API_KEY}",
                                                "Content-Type": "application/json",
                                            },
                                            method="POST",
                                        )
                                        with urllib.request.urlopen(r_req, timeout=20) as rr:
                                            if rr.status == 200:
                                                print(f"[remote] Restored KV cache slot from {eff_slot_fn}", flush=True)
                                    except Exception as exc:
                                        print(f"[remote] KV slot restore skipped ({exc})", flush=True)
                            globals()["_LAST_LLAMA_KV_DTYPE"] = _parse_flag_val(cmd, "--cache-type-k", kv_dtype)
                            return using_vision
                except Exception:
                    pass
                time.sleep(2)
            if early_exit and idx + 1 < len(attempts):
                tail_lines = [ln.strip() for ln in last_tail.splitlines() if ln.strip()][-3:]
                if tail_lines:
                    print(f"[remote] 方案「{label}」退出摘要: {' | '.join(tail_lines)}", flush=True)
                print(f"[remote] 启动方案「{label}」提前退出，自动降级至下一方案重试...", flush=True)
                subprocess.run(["pkill", "-f", "llama-server"], check=False)
                time.sleep(1)
                continue
            if not early_exit:
                last_tail = LLAMA_SERVER_LOG.read_text(errors="replace")[-3000:]
            break
        raise RuntimeError(f"llama-server failed to start:\\n{last_tail}")
    '''
).rstrip()


def render_llama_cpp_bootstrap_script(runtime_params: Mapping[str, object]) -> str:
    """Return the remote Python script for llama.cpp GGUF serving on Colab."""
    prelude = _encode_params_prelude(runtime_params)
    body = dedent(
        '''\
        import base64
        import json
        import os
        import re
        import shutil
        import subprocess
        import sys
        import threading
        import time
        import urllib.request
        import zipfile
        from pathlib import Path

        {PRELUDE}

        HF_REPO = _PARAMS["hf_repo"]
        MODEL_FILE = _PARAMS["model_file"]
        HF_TOKEN = str(_PARAMS.get("hf_token", "")).strip()
        UPSTREAM_API_KEY = _PARAMS["upstream_api_key"]
        MODEL_ALIAS = str(_PARAMS.get("model_alias", "qwen4-35b-a3b-abliterated"))
        CONTEXT_SIZE = str(_PARAMS.get("context_size", 131072))
        PARALLEL_SLOTS = str(_PARAMS.get("parallel_slots", 2))
        OFFLOAD_NGRAM = bool(_PARAMS.get("offload_ngram_cpu", True))
        ENABLE_MTP = bool(_PARAMS.get("enable_mtp", True))
        ENABLE_VISION = bool(_PARAMS.get("enable_vision", True))
        MMPROJ_FILE = str(_PARAMS.get("mmproj_file", "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf")).strip()
        ENABLE_DRIVE_CACHE = bool(_PARAMS.get("enable_drive_cache", False))
        DRIVE_CACHE_DIR = str(_PARAMS.get("drive_cache_dir", "/content/drive/MyDrive/colab-llm-cache")).strip()
        DRIVE_RCLONE_TOKEN = str(_PARAMS.get("drive_rclone_token", "")).strip()
        CF_TUNNEL_TOKEN = str(_PARAMS.get("cf_tunnel_token", "")).strip()
        CF_TUNNEL_PUBLIC_URL = str(_PARAMS.get("cf_tunnel_public_url", "")).strip().rstrip("/")
        FORCE_QUICK_TUNNEL = bool(_PARAMS.get("force_quick_tunnel", False))
        ENABLE_KV_SLOT_PERSISTENCE = bool(_PARAMS.get("enable_kv_slot_persistence", True))
        SLOT_FILENAME = str(_PARAMS.get("slot_filename", "slot0_default.bin")).strip()

        CLOUDFLARED_BIN = Path("/usr/local/bin/cloudflared")
        TUNNEL_LOG = Path("/content/cloudflared.log")

        def run(cmd, check=True, env=None):
            print(f"[remote] $ {' '.join(cmd)}", flush=True)
            return subprocess.run(cmd, check=check, env=env)

        def stage(name):
            print(f"QWEN4_STAGE:{name}", flush=True)

        def inspect_hardware():
            gpu_name = "Unknown GPU"
            vram_gb = 0.0
            compute_cap = 0.0
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
                if out:
                    first = out.splitlines()[0]
                    parts = [p.strip() for p in first.split(",")]
                    gpu_name = parts[0]
                    vram_gb = round(float(parts[1]) / 1024.0, 2)
                    if len(parts) >= 3:
                        compute_cap = float(parts[2])
            except Exception as exc:
                print(f"[remote] nvidia-smi check warning: {exc}", flush=True)

            disk = shutil.disk_usage("/content")
            free_gb = round(disk.free / (1024 ** 3), 1)
            ram_gb = 0.0
            try:
                with open("/proc/meminfo") as f:
                    for line in f:
                        if line.startswith("MemTotal:"):
                            ram_gb = round(int(line.split()[1]) / (1024 ** 2), 1)
                            break
            except Exception:
                pass
            print(f"[remote] Hardware: {gpu_name} | VRAM={vram_gb} GiB | CC={compute_cap} | RAM={ram_gb} GiB | DiskFree={free_gb} GiB", flush=True)
            return gpu_name, vram_gb, compute_cap, ram_gb, free_gb

        {RCLONE_HELPERS}

        def ensure_cloudflared():
            if CLOUDFLARED_BIN.exists():
                return
            print("[remote] Downloading cloudflared ...", flush=True)
            run([
                "curl", "-sSL",
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                "-o", str(CLOUDFLARED_BIN),
            ])
            os.chmod(CLOUDFLARED_BIN, 0o755)

        def stop_existing():
            subprocess.run(["pkill", "-f", "llama-server"], check=False)
            subprocess.run(["pkill", "-f", "vllm serve"], check=False)
            subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
            time.sleep(1)

        def _warmup_inference():
            print("[remote] Running pre-ready inference warmup ...", flush=True)
            t0 = time.time()
            try:
                w_req = urllib.request.Request(
                    "http://127.0.0.1:8000/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": MODEL_ALIAS,
                            "messages": [{"role": "user", "content": "Hi"}],
                            "max_tokens": 4,
                            "temperature": 0.0,
                            "stream": False,
                            "cache_prompt": False,
                        }
                    ).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {UPSTREAM_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(w_req, timeout=180) as wr:
                    wr.read()
                print(f"[remote] Inference warmup completed in {time.time() - t0:.1f}s!", flush=True)
            except Exception as exc:
                print(f"[remote] Inference warmup warning ({exc})", flush=True)

        {LLAMA_HELPERS}

        {TUNNEL_HELPERS}

        def main():
            _hb_stop = threading.Event()
            def _hb():
                while not _hb_stop.wait(45.0):
                    print("[remote] Bootstrap task active...", flush=True)
            threading.Thread(target=_hb, daemon=True).start()
            try:
                stage("bootstrapping")
                gpu_name, vram_gb, _cc, ram_gb, free_gb = inspect_hardware()
                stop_existing()
                model_path, drive_used = ensure_hf_download(vram_gb)
                mmproj_path = ensure_mmproj_download()
                llama_bin, extra_ld = ensure_llama_server()
                ensure_cloudflared()
                vision_active = start_llama_server(llama_bin, extra_ld, model_path, vram_gb, ram_gb, mmproj_path=mmproj_path)
                stage("tunneling")
                tunnel_url = start_tunnel()
                payload = {
                    "engine": "llama_cpp_gguf",
                    "tunnel_url": tunnel_url,
                    "gpu_name": gpu_name,
                    "vram_gb": vram_gb,
                    "ram_gb": ram_gb,
                    "disk_free_gb": free_gb,
                    "model_file": model_path.name,
                    "vision_enabled": bool(vision_active),
                    "drive_cache_used": bool(drive_used),
                    "kv_cache_dtype": globals().get("_LAST_LLAMA_KV_DTYPE", ""),
                }
                print("QWEN4_READY_JSON:" + json.dumps(payload), flush=True)
            finally:
                _hb_stop.set()

        if __name__ == "__main__":
            main()
        '''
    )
    return (
        body.replace("{PRELUDE}", prelude, 1)
        .replace("{RCLONE_HELPERS}", _REMOTE_RCLONE_HELPERS, 1)
        .replace("{LLAMA_HELPERS}", _REMOTE_LLAMA_ENGINE_HELPERS, 1)
        .replace("{TUNNEL_HELPERS}", _REMOTE_TUNNEL_HELPERS, 1)
    )


def render_vllm_bootstrap_script(runtime_params: Mapping[str, object]) -> str:
    """Return the remote Python script for native FP8 vLLM serving on Colab."""
    prelude = _encode_params_prelude(runtime_params)
    trusted_json = json.dumps(sorted(TRUSTED_REMOTE_CODE_REPOS))
    body = dedent(
        '''\
        import base64
        import json
        import os
        import re
        import shutil
        import subprocess
        import sys
        import threading
        import time
        import urllib.request
        import zipfile
        from pathlib import Path

        {PRELUDE}
        TRUSTED_REPOS = set({TRUSTED_JSON})

        HF_REPO = _PARAMS["hf_repo"]
        MODEL_FILE = str(_PARAMS.get("model_file", "Q6_K/Qwen4-35B-A3B-abliterated-Q6_K-00001-of-00002.gguf")).strip()
        HF_TOKEN = str(_PARAMS.get("hf_token", "")).strip()
        UPSTREAM_API_KEY = _PARAMS["upstream_api_key"]
        MODEL_ALIAS = str(_PARAMS.get("model_alias", "qwen4-35b-a3b-abliterated"))
        CONTEXT_SIZE = str(_PARAMS.get("context_size", 131072))
        PARALLEL_SLOTS = str(_PARAMS.get("parallel_slots", 2))
        OFFLOAD_NGRAM = bool(_PARAMS.get("offload_ngram_cpu", True))
        KV_CACHE_DTYPE = str(_PARAMS.get("kv_cache_dtype", "fp8"))
        GPU_MEM_UTIL = str(_PARAMS.get("gpu_memory_utilization", 0.90))
        ENABLE_MTP = bool(_PARAMS.get("enable_mtp", True))
        ENABLE_VISION = bool(_PARAMS.get("enable_vision", True))
        MMPROJ_FILE = str(_PARAMS.get("mmproj_file", "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf")).strip()
        MAX_NUM_SEQS = str(_PARAMS.get("max_num_seqs", 4))
        ALLOW_UNVERIFIED = bool(_PARAMS.get("allow_unverified_hf_repo", False))
        ENABLE_DRIVE_CACHE = bool(_PARAMS.get("enable_drive_cache", False))
        DRIVE_CACHE_DIR = str(_PARAMS.get("drive_cache_dir", "/content/drive/MyDrive/colab-llm-cache")).strip()
        DRIVE_RCLONE_TOKEN = str(_PARAMS.get("drive_rclone_token", "")).strip()
        CF_TUNNEL_TOKEN = str(_PARAMS.get("cf_tunnel_token", "")).strip()
        CF_TUNNEL_PUBLIC_URL = str(_PARAMS.get("cf_tunnel_public_url", "")).strip().rstrip("/")
        FORCE_QUICK_TUNNEL = bool(_PARAMS.get("force_quick_tunnel", False))
        ENABLE_KV_SLOT_PERSISTENCE = bool(_PARAMS.get("enable_kv_slot_persistence", True))
        SLOT_FILENAME = str(_PARAMS.get("slot_filename", "slot0_default.bin")).strip()

        VENV_DIR = Path("/content/vllm-venv")
        VLLM_BIN = VENV_DIR / "bin/vllm"
        CLOUDFLARED_BIN = Path("/usr/local/bin/cloudflared")
        SERVER_LOG = Path("/content/vllm_server.log")
        TUNNEL_LOG = Path("/content/cloudflared.log")
        _VLLM_COMPAT_LD = ""

        def run(cmd, check=True, env=None):
            print(f"[remote] $ {' '.join(cmd)}", flush=True)
            return subprocess.run(cmd, check=check, env=env)

        def stage(name):
            print(f"QWEN4_STAGE:{name}", flush=True)

        def inspect_hardware():
            gpu_name = "Unknown GPU"
            vram_gb = 0.0
            compute_cap = 0.0
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
                if out:
                    first = out.splitlines()[0]
                    parts = [p.strip() for p in first.split(",")]
                    gpu_name = parts[0]
                    vram_gb = round(float(parts[1]) / 1024.0, 2)
                    if len(parts) >= 3:
                        compute_cap = float(parts[2])
            except Exception as exc:
                print(f"[remote] nvidia-smi check warning: {exc}", flush=True)

            disk = shutil.disk_usage("/content")
            free_gb = round(disk.free / (1024 ** 3), 1)
            ram_gb = 0.0
            try:
                with open("/proc/meminfo") as f:
                    for line in f:
                        if line.startswith("MemTotal:"):
                            ram_gb = round(int(line.split()[1]) / (1024 ** 2), 1)
                            break
            except Exception:
                pass
            print(f"[remote] Hardware: {gpu_name} | VRAM={vram_gb} GiB | CC={compute_cap} | RAM={ram_gb} GiB | DiskFree={free_gb} GiB", flush=True)
            return gpu_name, vram_gb, compute_cap, ram_gb, free_gb

        {RCLONE_HELPERS}

        def stop_existing():
            subprocess.run(["pkill", "-f", "vllm serve"], check=False)
            subprocess.run(["pkill", "-f", "llama-server"], check=False)
            subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
            for _ in range(16):
                r1 = subprocess.run(["pgrep", "-f", "vllm serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                r2 = subprocess.run(["pgrep", "-f", "llama-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                if r1.returncode != 0 and r2.returncode != 0:
                    break
                time.sleep(0.5)
            else:
                subprocess.run(["pkill", "-9", "-f", "vllm serve"], check=False)
                subprocess.run(["pkill", "-9", "-f", "llama-server"], check=False)
                time.sleep(1)

        def _build_vllm_env(compute_cap: float = 0.0) -> dict[str, str]:
            env = os.environ.copy()
            venv_bin = str(VENV_DIR / "bin")
            path_parts = [venv_bin]
            if Path("/usr/local/cuda/bin").is_dir():
                path_parts.append("/usr/local/cuda/bin")
            if Path("/usr/local/cuda").is_dir():
                env.setdefault("CUDA_HOME", "/usr/local/cuda")
                env.setdefault("CUDA_PATH", "/usr/local/cuda")
            if env.get("PATH"):
                path_parts.append(env["PATH"])
            env["PATH"] = ":".join(path_parts)
            if _VLLM_COMPAT_LD:
                cur_ld = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = f"{_VLLM_COMPAT_LD}:{cur_ld}".strip(":")
            if int(compute_cap) == 12:
                env.setdefault("VLLM_USE_DEEP_GEMM", "0")
            env.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
            env["HF_XET_HIGH_PERFORMANCE"] = "1"
            env["HF_HUB_DISABLE_TELEMETRY"] = "1"
            env["VLLM_USE_RUST_FRONTEND"] = "1"
            env["VLLM_API_KEY"] = UPSTREAM_API_KEY
            if HF_TOKEN:
                env["HF_TOKEN"] = HF_TOKEN
            else:
                env.pop("HF_TOKEN", None)
                env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
                env["HF_HUB_VERBOSITY"] = "error"
            return env

        def _install_vllm_packages(uv_bin: str, pip_env: dict[str, str]) -> None:
            if not (VENV_DIR / "bin/python").exists():
                run([uv_bin, "venv", str(VENV_DIR), "--python", "3.12"])
            print("[remote] Installing vLLM nightly (CUDA 13 unified resolver), ninja & hf_xet ...", flush=True)
            run([
                uv_bin, "pip", "install",
                "--python", str(VENV_DIR / "bin/python"),
                "-U", "vllm", "ninja", "huggingface_hub[hf_xet]",
                "--extra-index-url", "https://wheels.vllm.ai/nightly",
            ], env=pip_env)

        def _ver_tuple(text: str) -> tuple[int, ...]:
            return tuple(int(x) for x in re.findall("[0-9]+", text))

        def _find_cuda_compat_dir() -> str:
            scored: list[tuple[tuple[int, ...], tuple[int, ...], str]] = []
            for p in Path("/usr/local").glob("cuda*/compat/libcuda.so.1"):
                if p.exists():
                    try:
                        real_name = p.resolve().name
                    except Exception:
                        real_name = p.name
                    scored.append((_ver_tuple(real_name), _ver_tuple(p.parent.parent.name), str(p.parent)))
            if not scored:
                return ""
            scored.sort(reverse=True)
            return scored[0][2]

        def _verify_vllm_cuda_runtime(uv_bin: str, pip_env: dict[str, str], compute_cap: float = 0.0) -> None:
            global _VLLM_COMPAT_LD
            probe_code = (
                "import torch\\n"
                "from vllm.platforms import current_platform\\n"
                "current_platform.import_kernels()\\n"
                "x = torch.zeros((4, 1, 64), device='cuda', dtype=torch.bfloat16)\\n"
                "cu = torch.tensor([0, 4], device='cuda', dtype=torch.int32)\\n"
                "try:\\n"
                "    from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func\\n"
                "except ImportError:\\n"
                "    flash_attn_varlen_func = None\\n"
                "if flash_attn_varlen_func is not None:\\n"
                "    flash_attn_varlen_func(x, x, x, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=4, max_seqlen_k=4)\\n"
                "torch.cuda.synchronize()\\n"
                "print('QWEN4_VLLM_CUDA_OK')\\n"
            )
            probe_cmd = [
                str(VENV_DIR / "bin/python"),
                "-c",
                probe_code,
            ]
            def _run_probe():
                return subprocess.run(
                    probe_cmd,
                    env=_build_vllm_env(compute_cap),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=60,
                    check=False,
                )

            res = _run_probe()
            if res.returncode == 0 and "QWEN4_VLLM_CUDA_OK" in (res.stdout or ""):
                print("[remote] vLLM CUDA / C++ runtime self-check passed.", flush=True)
                return

            out = (res.stdout or "").strip()
            low = out.lower()
            if "libcudart.so" in low or "undefined symbol" in low or "cannot open shared object" in low:
                print(f"[remote] 检测到 vLLM 与 PyTorch CUDA ABI 不一致 ({out.splitlines()[-1] if out else ''})，清理重建 venv ...", flush=True)
                shutil.rmtree(VENV_DIR, ignore_errors=True)
                _install_vllm_packages(uv_bin, pip_env)
                res = _run_probe()
                if res.returncode == 0 and "QWEN4_VLLM_CUDA_OK" in (res.stdout or ""):
                    print("[remote] vLLM CUDA runtime rebuilt & self-check passed.", flush=True)
                    return
                out = (res.stdout or "").strip()
                low = out.lower()

            if (
                "driver on your system is too old" in low
                or "cuda driver version is insufficient" in low
                or "error 803" in low
                or "system has unsupported display driver / cuda driver combination" in low
                or "unsupported toolchain" in low
                or "unsupportedptxversion" in low
                or "ptx was compiled" in low
                or "error 222" in low
            ):
                print("[remote] 检测到宿主机驱动与 CUDA/PTX 运行时存在代差，尝试挂载/升级 cuda-compat 前向兼容库...", flush=True)
                compat_dir = _find_cuda_compat_dir()
                if compat_dir:
                    _VLLM_COMPAT_LD = compat_dir
                    res = _run_probe()
                    if res.returncode == 0 and "QWEN4_VLLM_CUDA_OK" in (res.stdout or ""):
                        print(f"[remote] 已挂载 cuda-compat ({compat_dir}) 并通过 CUDA 运行时自检。", flush=True)
                        return
                    out = (res.stdout or "").strip()

                apt_env = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
                subprocess.run(["apt-get", "-qq", "update"], env=apt_env, check=False)
                cache_out = subprocess.run(
                    ["apt-cache", "search", "^cuda-compat-13"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    check=False,
                ).stdout or ""
                pkgs = sorted(
                    {ln.split()[0].strip() for ln in cache_out.splitlines() if ln.strip().startswith("cuda-compat-13")},
                    key=_ver_tuple,
                    reverse=True,
                )
                if pkgs:
                    print(f"[remote] Installing {pkgs[0]} ...", flush=True)
                    subprocess.run(["apt-get", "-qq", "install", "-y", pkgs[0]], env=apt_env, check=False)
                    new_compat = _find_cuda_compat_dir()
                    if new_compat:
                        _VLLM_COMPAT_LD = new_compat
                        res = _run_probe()
                        if res.returncode == 0 and "QWEN4_VLLM_CUDA_OK" in (res.stdout or ""):
                            print(f"[remote] 已安装并挂载 cuda-compat ({new_compat})，通过 CUDA / PTX 运行时自检。", flush=True)
                            return
                        out = (res.stdout or "").strip()
                _VLLM_COMPAT_LD = ""

            err_summary = _summarize_vllm_crash(out) if out else f"exit={res.returncode}"
            raise RuntimeError(f"vLLM CUDA 运行时初始化失败: {err_summary}")

        def ensure_vllm(compute_cap: float = 0.0):
            stage("installing")
            uv_bin = shutil.which("uv")
            if not uv_bin:
                run([sys.executable, "-m", "pip", "install", "-q", "-U", "uv"])
                uv_bin = shutil.which("uv") or "uv"

            pip_env = os.environ.copy()
            pip_env["UV_COMPILE_BYTECODE"] = "1"
            if ENABLE_DRIVE_CACHE and Path("/content/drive/MyDrive").is_dir():
                try:
                    uv_cache = Path(DRIVE_CACHE_DIR) / "uv_cache"
                    uv_cache.mkdir(parents=True, exist_ok=True)
                    if any(uv_cache.iterdir()) or shutil.disk_usage(uv_cache).free >= 5 * (1024 ** 3):
                        pip_env["UV_CACHE_DIR"] = str(uv_cache)
                        print(f"[remote] Using Google Drive uv wheel cache: {uv_cache}", flush=True)
                except Exception as exc:
                    print(f"[remote] Google Drive uv_cache skipped ({exc})", flush=True)

            if VLLM_BIN.exists():
                print(f"[remote] Reusing existing vLLM venv: {VLLM_BIN}", flush=True)
                if not (VENV_DIR / "bin/ninja").exists():
                    print("[remote] Installing missing ninja / hf_xet in vLLM venv ...", flush=True)
                    run([
                        uv_bin, "pip", "install",
                        "--python", str(VENV_DIR / "bin/python"),
                        "ninja", "huggingface_hub[hf_xet]",
                    ], env=pip_env, check=False)
            else:
                _install_vllm_packages(uv_bin, pip_env)

            _verify_vllm_cuda_runtime(uv_bin, pip_env, compute_cap)

            kernels_marker = VENV_DIR / ".kernels_ready"
            if not kernels_marker.exists():
                k_env = _build_vllm_env(compute_cap)
                print("[remote] Downloading / verifying FlashInfer prebuilt kernels (vllm download-kernels) ...", flush=True)
                res_k = subprocess.run([str(VLLM_BIN), "download-kernels", "--mode", "minimal"], env=k_env, check=False)
                if res_k.returncode != 0:
                    res_k = subprocess.run([str(VLLM_BIN), "download-kernels"], env=k_env, check=False)
                if res_k.returncode != 0:
                    subprocess.run([
                        uv_bin, "pip", "install",
                        "--python", str(VENV_DIR / "bin/python"),
                        "flashinfer-cubin",
                    ], env=pip_env, check=False)
                try:
                    kernels_marker.write_text("ok", encoding="utf-8")
                except Exception:
                    pass

        def ensure_cloudflared():
            if CLOUDFLARED_BIN.exists():
                return
            print("[remote] Downloading cloudflared ...", flush=True)
            run([
                "curl", "-sSL",
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                "-o", str(CLOUDFLARED_BIN),
            ])
            os.chmod(CLOUDFLARED_BIN, 0o755)

        def pick_parser(help_text: str, candidates: list[str], available: list[str] | None = None) -> str | None:
            avail_set = {str(x).strip() for x in (available or []) if str(x).strip()}
            for name in candidates:
                if name in avail_set:
                    return name
            for name in candidates:
                if re.search(rf"\\b{re.escape(name)}\\b", help_text):
                    return name
            return None

        def _summarize_vllm_crash(log_text: str) -> str:
            noise_markers = (
                "send sigterm to process enginecore",
                "process manager: send sigterm",
                "[shutdown]",
                "shutting down",
                "bootstrap task active",
                "process enginecore_dp",
            )
            cleaned = [
                ln.strip()
                for ln in (log_text or "").splitlines()
                if ln.strip() and not any(m in ln.lower() for m in noise_markers)
            ]
            if not cleaned:
                raw = [ln.strip() for ln in (log_text or "").splitlines() if ln.strip()]
                return " | ".join(raw[-3:])[-420:] if raw else "unknown exit"

            err_keywords = (
                "NotImplementedError",
                "RuntimeError",
                "ValueError",
                "ImportError",
                "OutOfMemoryError",
                "CUDA error",
                "AssertionError",
                "EngineCore failed",
                "Error:",
                "Exception:",
            )
            matched = []
            for ln in reversed(cleaned):
                if any(k in ln for k in err_keywords):
                    matched.append(ln)
                    if len(matched) >= 3:
                        break
            chosen = list(reversed(matched)) if matched else cleaned[-3:]
            return " | ".join(chosen)[-480:]

        def _probe_vllm_capabilities(srv_env: dict[str, str]) -> tuple[str, dict]:
            help_out = ""
            for hflag in ("--help=all", "--help"):
                try:
                    help_out = subprocess.check_output(
                        [str(VLLM_BIN), "serve", hflag],
                        text=True,
                        stderr=subprocess.STDOUT,
                        env=srv_env,
                        timeout=30,
                    )
                    if help_out:
                        break
                except Exception as exc:
                    if hasattr(exc, "output") and exc.output:
                        help_out = str(exc.output)
            probe_code = (
                "import inspect, json\\n"
                "info = {'tool_parsers': [], 'reasoning_parsers': [], 'mtp_index_share': False}\\n"
                "for mod_name in ('vllm.tool_parsers', 'vllm.entrypoints.openai.tool_parsers'):\\n"
                "    try:\\n"
                "        mod = __import__(mod_name, fromlist=['ToolParserManager'])\\n"
                "        mgr = getattr(mod, 'ToolParserManager', None)\\n"
                "        if mgr is not None:\\n"
                "            if hasattr(mgr, 'list_registered'):\\n"
                "                info['tool_parsers'] = list(mgr.list_registered())\\n"
                "            elif hasattr(mgr, 'tool_parsers'):\\n"
                "                info['tool_parsers'] = list(mgr.tool_parsers.keys())\\n"
                "        if info['tool_parsers']: break\\n"
                "    except Exception: pass\\n"
                "for mod_name in ('vllm.reasoning', 'vllm.entrypoints.openai.reasoning_parsers'):\\n"
                "    try:\\n"
                "        mod = __import__(mod_name, fromlist=['ReasoningParserManager'])\\n"
                "        mgr = getattr(mod, 'ReasoningParserManager', None)\\n"
                "        if mgr is not None:\\n"
                "            if hasattr(mgr, 'list_registered'):\\n"
                "                info['reasoning_parsers'] = list(mgr.list_registered())\\n"
                "            elif hasattr(mgr, 'reasoning_parsers'):\\n"
                "                info['reasoning_parsers'] = list(mgr.reasoning_parsers.keys())\\n"
                "        if info['reasoning_parsers']: break\\n"
                "    except Exception: pass\\n"
                "try:\\n"
                "    from vllm.config import SpeculativeConfig\\n"
                "    src = ''\\n"
                "    try: src = inspect.getsource(SpeculativeConfig)\\n"
                "    except Exception: pass\\n"
                "    fields = getattr(SpeculativeConfig, 'model_fields', {}) or getattr(SpeculativeConfig, '__dataclass_fields__', {})\\n"
                "    info['mtp_index_share'] = ('index_share_for_mtp_iteration' in fields) or ('index_share_for_mtp_iteration' in src)\\n"
                "except Exception: pass\\n"
                "print(json.dumps(info))\\n"
            )
            info = {"tool_parsers": [], "reasoning_parsers": [], "mtp_index_share": False}
            try:
                out = subprocess.check_output(
                    [str(VENV_DIR / "bin/python"), "-c", probe_code],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    env=srv_env,
                    timeout=20,
                ).strip()
                if out:
                    parsed = json.loads(out.splitlines()[-1])
                    if isinstance(parsed, dict):
                        info.update(parsed)
            except Exception as exc:
                print(f"[remote] vLLM python capability probe skipped ({exc})", flush=True)
            return help_out, info

        def _pre_download_vllm_weights(srv_env: dict[str, str]):
            print(f"[remote] Pre-downloading FP8 weights from {HF_REPO} ...", flush=True)
            dl_code = (
                "import os\\n"
                "from huggingface_hub import snapshot_download\\n"
                "kw = {'repo_id': os.environ['QWEN4_HF_REPO']}\\n"
                "tok = os.environ.get('HF_TOKEN', '').strip()\\n"
                "if tok: kw['token'] = tok\\n"
                "snapshot_download(**kw)\\n"
            )
            dl_env = dict(srv_env)
            dl_env["QWEN4_HF_REPO"] = HF_REPO
            res = subprocess.run([str(VENV_DIR / "bin/python"), "-c", dl_code], env=dl_env, check=False)
            if res.returncode != 0:
                print(f"[remote] Pre-download returned exit={res.returncode}, vLLM will resume weight fetch during load.", flush=True)

        def _warmup_inference():
            print("[remote] Running pre-ready inference warmup ...", flush=True)
            t0 = time.time()
            try:
                w_req = urllib.request.Request(
                    "http://127.0.0.1:8000/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": MODEL_ALIAS,
                            "messages": [{"role": "user", "content": "Hi"}],
                            "max_tokens": 4,
                            "temperature": 0.0,
                            "stream": False,
                        }
                    ).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {UPSTREAM_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(w_req, timeout=180) as wr:
                    wr.read()
                print(f"[remote] Inference warmup completed in {time.time() - t0:.1f}s!", flush=True)
            except Exception as exc:
                print(f"[remote] Inference warmup warning ({exc})", flush=True)

        def start_vllm_server(vram_gb: float, compute_cap: float):
            if HF_REPO not in TRUSTED_REPOS and not ALLOW_UNVERIFIED:
                raise RuntimeError(
                    f"拒绝为未验证仓库 '{HF_REPO}' 启用 trust-remote-code；如需使用请在配置中明确开启「允许未验证仓库」。"
                )
            if vram_gb > 0 and vram_gb < 48.0:
                print(f"QWEN4_VRAM_INSUFFICIENT:{vram_gb}", flush=True)
                raise RuntimeError(
                    f"当前分配显卡显存仅 {vram_gb} GiB，不足以运行 FP8 主干（至少需 80GB，如 G4 / H100 / A100 80G）；请切换 GGUF 引擎或重试申请高显存实例。"
                )

            effective_kv_dtype = KV_CACHE_DTYPE
            if compute_cap > 0 and compute_cap < 8.9 and effective_kv_dtype in ("fp8", "nvfp4"):
                print(f"[remote] GPU compute capability {compute_cap} < 8.9 (Ampere), 降级 KV Cache 为 auto", flush=True)
                effective_kv_dtype = "auto"
            elif compute_cap > 0 and (compute_cap < 10.0 or int(compute_cap) not in (8, 9, 10)) and effective_kv_dtype == "nvfp4":
                print(
                    f"[remote] GPU compute capability {compute_cap} (SM{int(compute_cap)}x) 不支持 QSA NVFP4 KV Cache，自动切换为 fp8",
                    flush=True,
                )
                effective_kv_dtype = "fp8"

            stage("loading")
            srv_env = _build_vllm_env(compute_cap)

            drive_used = False
            if ENABLE_DRIVE_CACHE and Path("/content/drive/MyDrive").is_dir():
                try:
                    vllm_cache = Path(DRIVE_CACHE_DIR) / "vllm_compile_cache"
                    vllm_cache.mkdir(parents=True, exist_ok=True)
                    if any(vllm_cache.iterdir()) or shutil.disk_usage(vllm_cache).free >= 4 * (1024 ** 3):
                        srv_env["VLLM_CACHE_ROOT"] = str(vllm_cache)
                        drive_used = True
                        print(f"[remote] Using Google Drive vLLM compile cache (VLLM_CACHE_ROOT): {vllm_cache}", flush=True)
                except Exception as exc:
                    print(f"[remote] Google Drive VLLM_CACHE_ROOT 配置失败 ({exc})", flush=True)

                try:
                    hf_home = Path(DRIVE_CACHE_DIR) / "hf_home"
                    hf_home.mkdir(parents=True, exist_ok=True)
                    has_cached = any(hf_home.glob("hub/models--*"))
                    free_drive = shutil.disk_usage(hf_home).free
                    if has_cached or free_drive >= 68 * (1024 ** 3):
                        srv_env["HF_HOME"] = str(hf_home)
                        drive_used = True
                        print(f"[remote] Using Google Drive HF cache: {hf_home}", flush=True)
                    else:
                        print(
                            f"[remote] Google Drive 剩余空间不足 68 GiB（当前 {free_drive / (1024**3):.1f} GiB），vLLM 模型权重保持使用本地磁盘",
                            flush=True,
                        )
                except Exception as exc:
                    print(f"[remote] Google Drive HF_HOME 配置失败 ({exc})，保持本地缓存", flush=True)
            elif ENABLE_DRIVE_CACHE and DRIVE_RCLONE_TOKEN:
                local_vllm_cache = Path("/content/vllm_compile_cache")
                local_vllm_cache.mkdir(parents=True, exist_ok=True)
                if not any(local_vllm_cache.iterdir()):
                    tmp_cc = Path("/tmp/vllm_cc.tar.gz")
                    if _rclone_pull("vllm/vllm_compile_cache.tar.gz", tmp_cc, min_bytes=1024):
                        try:
                            subprocess.run(["tar", "-xzf", str(tmp_cc), "-C", str(local_vllm_cache)], check=True)
                            drive_used = True
                        except Exception:
                            pass
                        finally:
                            tmp_cc.unlink(missing_ok=True)
                srv_env["VLLM_CACHE_ROOT"] = str(local_vllm_cache)

            help_out, cap_info = _probe_vllm_capabilities(srv_env)
            tool_parser = pick_parser(
                help_out,
                ["qwen4", "qwen4_moe", "qwen3_coder", "qwen3_xml", "hermes"],
                available=cap_info.get("tool_parsers"),
            )
            reasoning_parser = pick_parser(
                help_out,
                ["qwen4", "qwen3"],
                available=cap_info.get("reasoning_parsers"),
            )
            print(
                f"[remote] vLLM parser capability -> tool={tool_parser or 'none'}, "
                f"reasoning={reasoning_parser or 'none'}, mtp_index_share={bool(cap_info.get('mtp_index_share'))}",
                flush=True,
            )

            preferred_kv = effective_kv_dtype
            if int(compute_cap) == 10 and effective_kv_dtype == "nvfp4" and "nvfp4" in help_out:
                preferred_kv = "nvfp4"

            base_cmd = [
                str(VLLM_BIN), "serve", HF_REPO,
                "--host", "127.0.0.1",
                "--port", "8000",
                "--served-model-name", MODEL_ALIAS,
                "--trust-remote-code",
                "--tensor-parallel-size", "1",
                "--max-model-len", str(CONTEXT_SIZE),
                "--max-num-seqs", str(MAX_NUM_SEQS),
                "--gpu-memory-utilization", str(GPU_MEM_UTIL),
            ]
            if tool_parser:
                base_cmd += ["--enable-auto-tool-choice", "--tool-call-parser", tool_parser]
            if reasoning_parser:
                base_cmd += ["--reasoning-parser", reasoning_parser]

            common_perf = []
            if "--enable-prefix-caching" in help_out:
                common_perf += ["--enable-prefix-caching"]
            if "--disable-flashinfer-autotune" in help_out:
                common_perf += ["--disable-flashinfer-autotune"]
            if "--enable-chunked-prefill" in help_out:
                common_perf += ["--enable-chunked-prefill"]
            if vram_gb >= 70.0 and "--max-num-batched-tokens" in help_out:
                common_perf += ["--max-num-batched-tokens", "16384"]

            def _kv_args(kv_dt: str) -> list[str]:
                args: list[str] = []
                if kv_dt and kv_dt != "auto":
                    args += ["--kv-cache-dtype", kv_dt]
                if kv_dt in ("fp8", "nvfp4") and "--attention-config" in help_out:
                    args += ["--attention-config.indexer_kv_dtype", "fp8"]
                return args

            extra_opt_args = []
            if "--mamba-cache-mode" in help_out:
                extra_opt_args += ["--mamba-cache-mode", "align"]
            if "--enable-mamba-shared-prefix-checkpoint" in help_out:
                extra_opt_args += ["--enable-mamba-shared-prefix-checkpoint"]
            if "--prefix-match-unit" in help_out:
                extra_opt_args += ["--prefix-match-unit", "64"]

            mtp_args = []
            if ENABLE_MTP and "--speculative-config" in help_out:
                mtp_cfg = {"method": "mtp", "num_speculative_tokens": 3}
                if cap_info.get("mtp_index_share"):
                    mtp_cfg["index_share_for_mtp_iteration"] = True
                mtp_args = ["--speculative-config", json.dumps(mtp_cfg, separators=(",", ":"))]

            _pre_download_vllm_weights(srv_env)

            fallback_kv = "fp8" if preferred_kv == "nvfp4" else effective_kv_dtype
            auto_len_val = "auto" if ("--max-model-len" in help_out and "auto" in help_out) else str(min(int(CONTEXT_SIZE), 262144))
            auto_base_cmd = [
                auto_len_val if (i > 0 and base_cmd[i - 1] == "--max-model-len") else tok
                for i, tok in enumerate(base_cmd)
            ]
            disk_offload_args = ["--engram-config", '{"disk_offload":true}'] if "--engram-config" in help_out else []
            sdpa_mm_args = ["--mm-encoder-attn-backend", "TORCH_SDPA"] if "--mm-encoder-attn-backend" in help_out else []

            attempts = []
            attempts.append((
                "Qwen4 满血优化模式",
                base_cmd + common_perf + _kv_args(preferred_kv) + extra_opt_args + mtp_args,
            ))
            if preferred_kv == "nvfp4":
                attempts.append((
                    "FP8 KV + MTP 兼容优化模式",
                    base_cmd + common_perf + _kv_args("fp8") + extra_opt_args + mtp_args,
                ))
            if sdpa_mm_args:
                attempts.append((
                    "满血优化 + SDPA 视觉兼容模式",
                    base_cmd + common_perf + _kv_args(fallback_kv) + extra_opt_args + mtp_args + sdpa_mm_args,
                ))
            attempts.append((
                "自适应窗口 + MTP 高速模式",
                auto_base_cmd + common_perf + _kv_args(fallback_kv) + extra_opt_args + mtp_args + sdpa_mm_args,
            ))
            attempts.append((
                "标准无 MTP 稳健模式",
                base_cmd + common_perf + _kv_args(fallback_kv) + sdpa_mm_args,
            ))
            attempts.append((
                "自适应窗口与词表卸载保底模式",
                auto_base_cmd + common_perf + _kv_args(fallback_kv) + disk_offload_args + sdpa_mm_args,
            ))

            # 去重保持顺序
            dedup_attempts = []
            seen_cmds = set()
            for lbl, lcmd in attempts:
                sig = tuple(lcmd)
                if sig not in seen_cmds:
                    seen_cmds.add(sig)
                    dedup_attempts.append((lbl, lcmd))

            last_tail = ""
            last_crash_summary = ""
            for idx, (label, launch_cmd) in enumerate(dedup_attempts):
                print(f"[remote] Launching vLLM ({label}): {' '.join(launch_cmd)}", flush=True)
                log_file = open(SERVER_LOG, "w")
                proc = subprocess.Popen(
                    launch_cmd,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env=srv_env,
                    start_new_session=True,
                    close_fds=True,
                )

                print("[remote] Starting vLLM engine (please wait)...", flush=True)
                deadline = time.time() + 900
                last_log_line = ""
                last_echo_at = 0.0
                early_exit = False
                while time.time() < deadline:
                    if proc.poll() is not None:
                        last_tail = SERVER_LOG.read_text(errors="replace")[-3500:]
                        early_exit = True
                        break
                    try:
                        req = urllib.request.Request(
                            "http://127.0.0.1:8000/health",
                            headers={"Authorization": f"Bearer {UPSTREAM_API_KEY}"},
                        )
                        with urllib.request.urlopen(req, timeout=2) as resp:
                            if resp.status == 200:
                                print(f"[remote] vLLM server is healthy ({label})!", flush=True)
                                _warmup_inference()
                                if ENABLE_DRIVE_CACHE and DRIVE_RCLONE_TOKEN and not Path("/content/drive/MyDrive").is_dir():
                                    local_vllm_cache = Path("/content/vllm_compile_cache")
                                    if local_vllm_cache.is_dir() and any(local_vllm_cache.iterdir()):
                                        tmp_cc = Path("/tmp/vllm_cc_up.tar.gz")
                                        try:
                                            subprocess.run(["tar", "-czf", str(tmp_cc), "-C", str(local_vllm_cache), "."], check=True)
                                            if _rclone_push(tmp_cc, "vllm/vllm_compile_cache.tar.gz", overwrite=False, timeout=45):
                                                drive_used = True
                                        except Exception:
                                            pass
                                        finally:
                                            tmp_cc.unlink(missing_ok=True)
                                kv_used = effective_kv_dtype
                                for i, tok in enumerate(launch_cmd):
                                    if tok == "--kv-cache-dtype" and i + 1 < len(launch_cmd):
                                        kv_used = str(launch_cmd[i + 1])
                                        break
                                globals()["_LAST_VLLM_KV_DTYPE"] = kv_used
                                return drive_used
                    except Exception:
                        pass

                    now = time.time()
                    if now - last_echo_at >= 12.0 and SERVER_LOG.exists():
                        lines = [ln.strip() for ln in SERVER_LOG.read_text(errors="replace").splitlines() if ln.strip()]
                        if lines and lines[-1] != last_log_line:
                            last_log_line = lines[-1]
                            print(f"[vllm] {last_log_line[-180:]}", flush=True)
                        last_echo_at = now
                    time.sleep(3)

                if early_exit:
                    last_crash_summary = _summarize_vllm_crash(last_tail)
                    print(f"[remote] vLLM 方案「{label}」失败原因: {last_crash_summary}", flush=True)
                    if idx + 1 < len(dedup_attempts):
                        print(f"[remote] vLLM 启动方案「{label}」提前退出，自动降级至下一模式重试...", flush=True)
                        subprocess.run(["pkill", "-f", "vllm serve"], check=False)
                        time.sleep(1)
                        continue
                if not early_exit:
                    last_tail = SERVER_LOG.read_text(errors="replace")[-3500:]
                    last_crash_summary = _summarize_vllm_crash(last_tail)
                break

            raise RuntimeError(f"vLLM failed to start ({last_crash_summary}):\\n{last_tail}")

        {LLAMA_HELPERS}

        {TUNNEL_HELPERS}

        def _cleanup_vllm_artifacts_for_gguf() -> None:
            subprocess.run(["pkill", "-f", "vllm serve"], check=False)
            time.sleep(1)
            if shutil.disk_usage("/content").free < 85 * (1024 ** 3):
                if VENV_DIR.exists():
                    print("[remote] 清理 vLLM 虚拟环境以释放本地磁盘空间...", flush=True)
                    shutil.rmtree(VENV_DIR, ignore_errors=True)
                local_hf_hub = Path.home() / ".cache/huggingface/hub"
                if local_hf_hub.is_dir():
                    for md in local_hf_hub.glob("models--*FP8*"):
                        print(f"[remote] 清理本地 FP8 权重缓存以释放空间: {md.name}", flush=True)
                        shutil.rmtree(md, ignore_errors=True)

        def _fallback_to_llama_cpp(gpu_name: str, vram_gb: float, ram_gb: float, free_gb: float) -> None:
            _cleanup_vllm_artifacts_for_gguf()
            if vram_gb >= 72.0:
                gguf_repo = "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF"
                gguf_file = "Q6_K/Qwen4-35B-A3B-abliterated-Q6_K-00001-of-00002.gguf"
                offload_ng = False
                ctx_use = str(CONTEXT_SIZE)
                par_slots = "2"
            elif vram_gb >= 36.0:
                if HF_TOKEN:
                    gguf_repo = "orcarouter/Qwen4-35B-A3B-abliterated-GGUF"
                    gguf_file = "Qwen4-35B-A3B-abliterated-Mix-33G.gguf"
                else:
                    gguf_repo = "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF"
                    gguf_file = "Qwen4-35B-A3B-abliterated-Q4_K_M.gguf"
                offload_ng = True
                ctx_use = str(min(int(CONTEXT_SIZE), 262144))
                par_slots = "2"
            else:
                gguf_repo = "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF"
                gguf_file = "Qwen4-35B-A3B-abliterated-IQ4_NL.gguf"
                offload_ng = True
                ctx_use = str(min(int(CONTEXT_SIZE), 131072))
                par_slots = "2"

            model_path, drive_used = ensure_hf_download(vram_gb, hf_repo=gguf_repo, model_file=gguf_file)
            mmproj_path = ensure_mmproj_download(hf_repo=gguf_repo)
            llama_bin, extra_ld = ensure_llama_server()
            ensure_cloudflared()
            safe_stem = re.sub(r"[^a-zA-Z0-9_.-]", "_", model_path.stem)[:64] or "model"
            fb_slot_fn = f"slot0_{safe_stem}_ctx{int(ctx_use)}.bin"
            vision_active = start_llama_server(
                llama_bin,
                extra_ld,
                model_path,
                vram_gb,
                ram_gb,
                mmproj_path=mmproj_path,
                offload_ngram=offload_ng,
                parallel_slots=par_slots,
                context_size=ctx_use,
                slot_filename=fb_slot_fn,
            )
            stage("tunneling")
            tunnel_url = start_tunnel()
            payload = {
                "engine": "llama_cpp_gguf",
                "tunnel_url": tunnel_url,
                "gpu_name": gpu_name,
                "vram_gb": vram_gb,
                "ram_gb": ram_gb,
                "disk_free_gb": free_gb,
                "model_file": model_path.name,
                "vision_enabled": bool(vision_active),
                "drive_cache_used": bool(drive_used),
                "kv_cache_dtype": globals().get("_LAST_LLAMA_KV_DTYPE", ""),
            }
            print("QWEN4_READY_JSON:" + json.dumps(payload), flush=True)

        def main():
            _hb_stop = threading.Event()
            def _hb():
                while not _hb_stop.wait(45.0):
                    print("[remote] Bootstrap task active...", flush=True)
            threading.Thread(target=_hb, daemon=True).start()
            try:
                stage("bootstrapping")
                gpu_name, vram_gb, compute_cap, ram_gb, free_gb = inspect_hardware()
                if HF_REPO not in TRUSTED_REPOS and not ALLOW_UNVERIFIED:
                    raise RuntimeError(
                        f"拒绝为未验证仓库 '{HF_REPO}' 启用 trust-remote-code；如需使用请在配置中明确开启「允许未验证仓库」。"
                    )
                if 0 < vram_gb < 14.0:
                    print(f"QWEN4_VRAM_INSUFFICIENT:{vram_gb}", flush=True)
                    raise RuntimeError(
                        f"当前显卡 {gpu_name} (VRAM={vram_gb} GiB) 显存过小，无法部署 Qwen4 模型。"
                    )
                stop_existing()
                ensure_cloudflared()
                try:
                    if (0 < vram_gb < 48.0) or (0 < compute_cap < 8.9):
                        raise RuntimeError(
                            f"显卡 {gpu_name} (VRAM={vram_gb} GiB, CC={compute_cap}) 不支持原生 Block-FP8 vLLM"
                        )
                    ensure_vllm(compute_cap)
                    drive_used = start_vllm_server(vram_gb, compute_cap)
                    stage("tunneling")
                    tunnel_url = start_tunnel()
                    payload = {
                        "engine": "vllm_fp8",
                        "tunnel_url": tunnel_url,
                        "gpu_name": gpu_name,
                        "vram_gb": vram_gb,
                        "ram_gb": ram_gb,
                        "disk_free_gb": free_gb,
                        "model_file": HF_REPO,
                        "vision_enabled": True,
                        "drive_cache_used": bool(drive_used),
                        "kv_cache_dtype": globals().get("_LAST_VLLM_KV_DTYPE", KV_CACHE_DTYPE),
                    }
                    print("QWEN4_READY_JSON:" + json.dumps(payload), flush=True)
                except Exception as vllm_exc:
                    first_reason = str(vllm_exc).splitlines()[0][:240]
                    print(
                        f"[remote] 警告：vLLM 原生引擎启动未成功 ({first_reason})，"
                        f"正在保留当前 {gpu_name} 实例原地切换至兼容稳健的 llama.cpp GGUF 引擎...",
                        flush=True,
                    )
                    _fallback_to_llama_cpp(gpu_name, vram_gb, ram_gb, free_gb)
            finally:
                _hb_stop.set()

        if __name__ == "__main__":
            main()
        '''
    )
    return (
        body.replace("{PRELUDE}", prelude, 1)
        .replace("{TRUSTED_JSON}", trusted_json, 1)
        .replace("{RCLONE_HELPERS}", _REMOTE_RCLONE_HELPERS, 1)
        .replace("{LLAMA_HELPERS}", _REMOTE_LLAMA_ENGINE_HELPERS, 1)
        .replace("{TUNNEL_HELPERS}", _REMOTE_TUNNEL_HELPERS, 1)
    )


def render_bootstrap_script(engine: str = "vllm_fp8", runtime_params: Mapping[str, object] | None = None) -> str:
    params = runtime_params or {}
    if engine == "llama_cpp_gguf":
        return render_llama_cpp_bootstrap_script(params)
    return render_vllm_bootstrap_script(params)


def render_metrics_probe_script(upstream_api_key: str = "") -> str:
    """Lightweight read-only remote telemetry probe for CPU, RAM, disk, GPU, and KV cache stats."""
    prelude = _encode_params_prelude({"upstream_api_key": upstream_api_key})
    body = dedent(
        '''\
        import base64, json, os, re, shutil, subprocess, time, urllib.request

        {PRELUDE}
        UPSTREAM_API_KEY = str(_PARAMS.get("upstream_api_key", ""))

        def _cpu_pct():
            def _read():
                with open("/proc/stat") as f:
                    vals = [int(x) for x in f.readline().split()[1:8]]
                return sum(vals), vals[3]
            t1, i1 = _read()
            time.sleep(0.2)
            t2, i2 = _read()
            dt = max(1, t2 - t1)
            return round((1.0 - (i2 - i1) / dt) * 100.0, 1)

        def _mem():
            info = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    info[k.strip()] = int(v.strip().split()[0])
            total = info.get("MemTotal", 0)
            avail = info.get("MemAvailable", info.get("MemFree", 0))
            return round((total - avail) / (1024**2), 2), round(total / (1024**2), 2)

        def _probe_engine_kv():
            headers = {"Authorization": f"Bearer {UPSTREAM_API_KEY}"} if UPSTREAM_API_KEY else {}
            kv_pct = None
            req_running = None
            req_waiting = None
            kv_cache_dtype = None
            kv_cache_max_tokens = None
            engine_cache_hit_rate = None

            try:
                req = urllib.request.Request("http://127.0.0.1:8000/metrics", headers=headers)
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    if resp.status == 200:
                        text = resp.read().decode("utf-8", errors="replace")
                        for pat in (
                            r"^(?:vllm:gpu_cache_usage_perc|vllm:kv_cache_usage_perc|llamacpp:kv_cache_usage_ratio)(?:\\{[^}]*\\})?\\s+([0-9eE.+\\-]+)",
                        ):
                            m = re.search(pat, text, re.MULTILINE)
                            if m:
                                val = float(m.group(1))
                                kv_pct = round(min(100.0, val * 100.0 if val <= 1.0 else val), 1)
                                break
                        m_run = re.search(r"^(?:vllm:num_requests_running|llamacpp:requests_processing)(?:\\{[^}]*\\})?\\s+([0-9eE.+\\-]+)", text, re.MULTILINE)
                        if m_run:
                            req_running = int(float(m_run.group(1)))
                        m_wait = re.search(r"^(?:vllm:num_requests_waiting|llamacpp:requests_deferred)(?:\\{[^}]*\\})?\\s+([0-9eE.+\\-]+)", text, re.MULTILINE)
                        if m_wait:
                            req_waiting = int(float(m_wait.group(1)))
                        m_cfg = re.search(r"^vllm:cache_config_info\\{([^}]*)\\}", text, re.MULTILINE)
                        if m_cfg:
                            lbls = m_cfg.group(1)
                            m_dt = re.search(r'cache_dtype="([^"]+)"', lbls)
                            if m_dt:
                                kv_cache_dtype = m_dt.group(1)
                            m_sz = re.search(r'kv_cache_size_tokens="([0-9]+)"', lbls)
                            if m_sz:
                                kv_cache_max_tokens = int(m_sz.group(1))
                        hits_vals = re.findall(r"^(?:vllm:prompt_tokens_cached_total|vllm:prefix_cache_hits_total)(?:\\{[^}]*\\})?\\s+([0-9eE.+\\-]+)", text, re.MULTILINE)
                        qry_vals = re.findall(r"^vllm:prefix_cache_queries_total(?:\\{[^}]*\\})?\\s+([0-9eE.+\\-]+)", text, re.MULTILINE)
                        if hits_vals and qry_vals:
                            q_sum = sum(float(v) for v in qry_vals)
                            if q_sum > 0:
                                h_sum = sum(float(v) for v in hits_vals)
                                engine_cache_hit_rate = round(min(100.0, (h_sum / q_sum) * 100.0), 1)
            except Exception:
                pass

            if kv_pct is None or req_running is None:
                try:
                    req = urllib.request.Request("http://127.0.0.1:8000/slots", headers=headers)
                    with urllib.request.urlopen(req, timeout=1.5) as resp:
                        if resp.status == 200:
                            slots = json.loads(resp.read().decode("utf-8", errors="replace"))
                            if isinstance(slots, list) and slots:
                                if req_running is None:
                                    req_running = sum(1 for s in slots if s.get("is_processing"))
                                if kv_pct is None:
                                    total_ctx = sum(int(s.get("n_ctx") or 0) for s in slots)
                                    used_ctx = 0
                                    for s in slots:
                                        nt = s.get("next_token")
                                        if isinstance(nt, list) and nt and isinstance(nt[0], dict):
                                            used_ctx += int(nt[0].get("n_past") or 0)
                                        elif isinstance(s.get("n_past"), int):
                                            used_ctx += int(s["n_past"])
                                    if total_ctx > 0:
                                        kv_pct = round(min(100.0, (used_ctx / total_ctx) * 100.0), 1)
                except Exception:
                    pass

            out = {
                "kv_cache_pct": kv_pct,
                "requests_running": req_running,
                "requests_waiting": req_waiting,
            }
            if kv_cache_dtype is not None:
                out["kv_cache_dtype"] = kv_cache_dtype
            if kv_cache_max_tokens is not None:
                out["kv_cache_max_tokens"] = kv_cache_max_tokens
            if engine_cache_hit_rate is not None:
                out["engine_cache_hit_rate"] = engine_cache_hit_rate
            return out

        gpu = {}
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                def _f(v):
                    try: return float(v)
                    except Exception: return None
                gpu = {
                    "gpu_name": parts[0],
                    "gpu_util_pct": _f(parts[1]),
                    "vram_used_gb": round(_f(parts[2]) / 1024.0, 2) if _f(parts[2]) is not None else None,
                    "vram_total_gb": round(_f(parts[3]) / 1024.0, 2) if _f(parts[3]) is not None else None,
                    "gpu_temp_c": _f(parts[4]),
                    "gpu_power_w": _f(parts[5]),
                }
        except Exception:
            pass

        disk = shutil.disk_usage("/content")
        ram_used, ram_total = _mem()
        engine_kv = _probe_engine_kv()
        try:
            cpu_load_1m = round(os.getloadavg()[0], 2)
        except Exception:
            cpu_load_1m = None
        payload = {
            "cpu_pct": _cpu_pct(),
            "cpu_cores": os.cpu_count() or None,
            "cpu_load_1m": cpu_load_1m,
            "ram_used_gb": ram_used,
            "ram_total_gb": ram_total,
            "disk_used_gb": round(disk.used / (1024**3), 1),
            "disk_total_gb": round(disk.total / (1024**3), 1),
            "sampled_at": time.time(),
            **gpu,
            **engine_kv,
        }
        print("QWEN4_METRICS_JSON:" + json.dumps(payload), flush=True)
        '''
    )
    return body.replace("{PRELUDE}", prelude, 1)


def render_tunnel_heal_script(
    upstream_api_key: str,
    *,
    cf_tunnel_token: str = "",
    cf_tunnel_public_url: str = "",
) -> str:
    """Verify local inference engine health and restart cloudflared tunnel if alive."""
    prelude = _encode_params_prelude(
        {
            "upstream_api_key": upstream_api_key,
            "cf_tunnel_token": cf_tunnel_token.strip(),
            "cf_tunnel_public_url": cf_tunnel_public_url.strip().rstrip("/"),
        }
    )
    body = dedent(
        '''\
        import base64
        import json
        import os
        import re
        import subprocess
        import sys
        import time
        import urllib.request
        from pathlib import Path

        {PRELUDE}
        UPSTREAM_API_KEY = _PARAMS["upstream_api_key"]
        CF_TUNNEL_TOKEN = str(_PARAMS.get("cf_tunnel_token", "")).strip()
        CF_TUNNEL_PUBLIC_URL = str(_PARAMS.get("cf_tunnel_public_url", "")).strip().rstrip("/")
        FORCE_QUICK_TUNNEL = bool(_PARAMS.get("force_quick_tunnel", False))
        ENABLE_KV_SLOT_PERSISTENCE = bool(_PARAMS.get("enable_kv_slot_persistence", True))
        SLOT_FILENAME = str(_PARAMS.get("slot_filename", "slot0_default.bin")).strip()
        CLOUDFLARED_BIN = Path("/usr/local/bin/cloudflared")
        TUNNEL_LOG = Path("/content/cloudflared.log")

        def main():
            engine_ok = False
            last_err = ""
            for _ in range(2):
                try:
                    req = urllib.request.Request(
                        "http://127.0.0.1:8000/health",
                        headers={"Authorization": f"Bearer {UPSTREAM_API_KEY}"},
                    )
                    with urllib.request.urlopen(req, timeout=8) as resp:
                        if resp.status == 200:
                            engine_ok = True
                            break
                        last_err = f"HTTP {resp.status}"
                except Exception as exc:
                    last_err = str(exc)
                time.sleep(1.5)
            if not engine_ok:
                print(f"QWEN4_ENGINE_DEAD: {last_err}", flush=True)
                sys.exit(2)

            if not CLOUDFLARED_BIN.exists():
                print("QWEN4_TUNNEL_MISSING", flush=True)
                sys.exit(3)

            subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
            time.sleep(1)

            if CF_TUNNEL_TOKEN and CF_TUNNEL_PUBLIC_URL:
                t_env = os.environ.copy()
                t_env["TUNNEL_TOKEN"] = CF_TUNNEL_TOKEN
                log_file = open(TUNNEL_LOG, "w")
                proc = subprocess.Popen(
                    [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "run"],
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env=t_env,
                    start_new_session=True,
                    close_fds=True,
                )
                probe_headers = {
                    "Authorization": f"Bearer {UPSTREAM_API_KEY}",
                    "User-Agent": "Mozilla/5.0 (compatible; ColabController/1.0)",
                }
                deadline = time.time() + 45
                registered_at = None
                while time.time() < deadline:
                    if proc.poll() is not None:
                        break
                    if registered_at is None and TUNNEL_LOG.exists() and "Registered tunnel connection" in TUNNEL_LOG.read_text(errors="replace"):
                        registered_at = time.time()
                    try:
                        p_req = urllib.request.Request(f"{CF_TUNNEL_PUBLIC_URL}/health", headers=probe_headers)
                        with urllib.request.urlopen(p_req, timeout=3) as p_resp:
                            if p_resp.status == 200:
                                print("QWEN4_HEALED_TUNNEL:" + CF_TUNNEL_PUBLIC_URL, flush=True)
                                return
                    except Exception:
                        pass
                    if registered_at is not None and (time.time() - registered_at >= 18.0):
                        break
                    time.sleep(1.5)
                subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
                time.sleep(1)

            log_file = open(TUNNEL_LOG, "w")
            proc = subprocess.Popen(
                [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000"],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                close_fds=True,
            )
            deadline = time.time() + 45
            pattern = re.compile(r"(https://[a-zA-Z0-9-]+\\.trycloudflare\\.com)")
            while time.time() < deadline:
                if proc.poll() is not None:
                    sys.exit(4)
                if TUNNEL_LOG.exists():
                    content = TUNNEL_LOG.read_text(errors="replace")
                    match = pattern.search(content)
                    if match:
                        print("QWEN4_HEALED_TUNNEL:" + match.group(1), flush=True)
                        return
                time.sleep(1)
            sys.exit(5)

        if __name__ == "__main__":
            main()
        '''
    )
    return body.replace("{PRELUDE}", prelude, 1)


def render_named_tunnel_attach_script(
    upstream_api_key: str,
    cf_tunnel_token: str,
    cf_tunnel_public_url: str,
) -> str:
    """Attach a fixed Cloudflare Named Tunnel on a hot-upgraded node without disrupting quick tunnel."""
    prelude = _encode_params_prelude(
        {
            "upstream_api_key": upstream_api_key,
            "cf_tunnel_token": cf_tunnel_token.strip(),
            "cf_tunnel_public_url": cf_tunnel_public_url.strip().rstrip("/"),
        }
    )
    body = dedent(
        '''\
        import base64
        import json
        import os
        import subprocess
        import time
        import urllib.request
        from pathlib import Path

        {PRELUDE}
        UPSTREAM_API_KEY = str(_PARAMS.get("upstream_api_key", ""))
        CF_TUNNEL_TOKEN = str(_PARAMS.get("cf_tunnel_token", "")).strip()
        CF_TUNNEL_PUBLIC_URL = str(_PARAMS.get("cf_tunnel_public_url", "")).strip().rstrip("/")
        CLOUDFLARED_BIN = Path("/usr/local/bin/cloudflared")
        NAMED_LOG = Path("/content/cloudflared_named.log")

        def main():
            if not (CF_TUNNEL_TOKEN and CF_TUNNEL_PUBLIC_URL and CLOUDFLARED_BIN.exists()):
                return
            t_env = os.environ.copy()
            t_env["TUNNEL_TOKEN"] = CF_TUNNEL_TOKEN
            log_file = open(NAMED_LOG, "w")
            proc = subprocess.Popen(
                [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "run"],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=t_env,
                start_new_session=True,
                close_fds=True,
            )
            headers = {
                "Authorization": f"Bearer {UPSTREAM_API_KEY}",
                "User-Agent": "Mozilla/5.0 (compatible; ColabController/1.0)",
            }
            deadline = time.time() + 45
            while time.time() < deadline:
                if proc.poll() is not None:
                    return
                try:
                    req = urllib.request.Request(f"{CF_TUNNEL_PUBLIC_URL}/health", headers=headers)
                    with urllib.request.urlopen(req, timeout=3) as resp:
                        if resp.status == 200:
                            print("QWEN4_ATTACHED_TUNNEL:" + CF_TUNNEL_PUBLIC_URL, flush=True)
                            return
                except Exception:
                    pass
                time.sleep(1.5)

        if __name__ == "__main__":
            main()
        '''
    )
    return body.replace("{PRELUDE}", prelude, 1)


def render_slot_save_script(
    upstream_api_key: str,
    slot_filename: str,
    *,
    enable_drive_cache: bool = False,
    drive_cache_dir: str = "/content/drive/MyDrive/colab-llm-cache",
    drive_rclone_token: str = "",
) -> str:
    """Persist the warmest non-empty llama.cpp KV slot to disk/Drive before shutdown/redeploy."""
    prelude = _encode_params_prelude(
        {
            "upstream_api_key": upstream_api_key,
            "slot_filename": slot_filename,
            "enable_drive_cache": enable_drive_cache,
            "drive_cache_dir": drive_cache_dir,
            "drive_rclone_token": drive_rclone_token,
        }
    )
    body = dedent(
        '''\
        import base64
        import json
        import os
        import shutil
        import subprocess
        import sys
        import urllib.request
        import zipfile
        from pathlib import Path

        {PRELUDE}
        UPSTREAM_API_KEY = str(_PARAMS.get("upstream_api_key", ""))
        SLOT_FILENAME = str(_PARAMS.get("slot_filename", "")).strip()
        ENABLE_DRIVE_CACHE = bool(_PARAMS.get("enable_drive_cache", False))
        DRIVE_CACHE_DIR = str(_PARAMS.get("drive_cache_dir", "/content/drive/MyDrive/colab-llm-cache")).strip()
        DRIVE_RCLONE_TOKEN = str(_PARAMS.get("drive_rclone_token", "")).strip()

        {RCLONE_HELPERS}

        def main():
            if not SLOT_FILENAME:
                print("QWEN4_SLOT_SKIP:no_filename", flush=True)
                return
            headers = {"Authorization": f"Bearer {UPSTREAM_API_KEY}"} if UPSTREAM_API_KEY else {}
            try:
                req = urllib.request.Request("http://127.0.0.1:8000/slots", headers=headers)
                with urllib.request.urlopen(req, timeout=3) as resp:
                    if resp.status != 200:
                        print("QWEN4_SLOT_SKIP:slots_http", flush=True)
                        return
                    slots = json.loads(resp.read().decode("utf-8", errors="replace"))
            except Exception as exc:
                print(f"QWEN4_SLOT_SKIP:{exc}", flush=True)
                return

            if not isinstance(slots, list) or not slots:
                print("QWEN4_SLOT_SKIP:empty", flush=True)
                return

            best_id = None
            best_past = -1
            has_past_field = False
            for s in slots:
                if not isinstance(s, dict) or s.get("is_processing"):
                    continue
                sid = int(s.get("id", 0))
                past = 0
                if isinstance(s.get("n_past"), int):
                    past = int(s["n_past"])
                    has_past_field = True
                else:
                    nt = s.get("next_token")
                    if isinstance(nt, list) and nt and isinstance(nt[0], dict) and isinstance(nt[0].get("n_past"), int):
                        past = int(nt[0]["n_past"])
                        has_past_field = True
                if past > best_past:
                    best_past = past
                    best_id = sid

            if best_id is None:
                best_id = int(slots[0].get("id", 0)) if not slots[0].get("is_processing") else None
            if best_id is None or (has_past_field and best_past < 128):
                print("QWEN4_SLOT_SKIP:empty", flush=True)
                return

            try:
                s_headers = {**headers, "Content-Type": "application/json"}
                s_req = urllib.request.Request(
                    f"http://127.0.0.1:8000/slots/{best_id}?action=save",
                    data=json.dumps({"filename": SLOT_FILENAME}).encode("utf-8"),
                    headers=s_headers,
                    method="POST",
                )
                with urllib.request.urlopen(s_req, timeout=15) as s_resp:
                    if s_resp.status == 200:
                        if ENABLE_DRIVE_CACHE and DRIVE_RCLONE_TOKEN:
                            local_slot = Path("/content/kv_slots") / SLOT_FILENAME
                            _rclone_push(local_slot, f"kv_slots/{SLOT_FILENAME}", overwrite=True, timeout=25)
                        print(f"QWEN4_SLOT_SAVED:{SLOT_FILENAME}", flush=True)
                        return
            except Exception as exc:
                print(f"QWEN4_SLOT_SKIP:{exc}", flush=True)

        if __name__ == "__main__":
            main()
        '''
    )
    return (
        body.replace("{PRELUDE}", prelude, 1)
        .replace("{RCLONE_HELPERS}", _REMOTE_RCLONE_HELPERS, 1)
    )


def render_engine_log_tail_script(lines: int = 120) -> str:
    """Read tail lines of active remote inference engine & cloudflared log files."""
    prelude = _encode_params_prelude({"lines": max(10, min(int(lines), 500))})
    body = dedent(
        '''\
        import base64
        import json
        from collections import deque
        from pathlib import Path

        {PRELUDE}
        LINES = int(_PARAMS.get("lines", 120))

        def _tail(path: Path, n: int) -> str:
            if not path.is_file():
                return ""
            try:
                with path.open("r", encoding="utf-8", errors="replace") as f:
                    return "".join(deque(f, maxlen=n)).strip()
            except Exception as exc:
                return f"[读取失败: {exc}]"

        def main():
            candidates = [Path("/content/vllm_server.log"), Path("/content/llama_server.log")]
            existing = [p for p in candidates if p.is_file()]
            engine_file = ""
            engine_tail = ""
            if existing:
                newest = max(existing, key=lambda p: p.stat().st_mtime)
                engine_file = str(newest)
                engine_tail = _tail(newest, LINES)

            tunnel_tail = _tail(Path("/content/cloudflared.log"), 25)
            payload = {
                "engine_file": engine_file,
                "engine_tail": engine_tail,
                "tunnel_tail": tunnel_tail,
            }
            print("QWEN4_REMOTE_LOGS_JSON:" + json.dumps(payload, ensure_ascii=False), flush=True)

        if __name__ == "__main__":
            main()
        '''
    )
    return body.replace("{PRELUDE}", prelude, 1)
