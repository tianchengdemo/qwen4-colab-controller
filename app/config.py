from __future__ import annotations

import json
import os
import re
import secrets
import time
from collections import deque
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator

from app.notifier import mask_webhook_url, validate_public_https_url, validate_webhook_url
from app.security import hash_password

GpuType = Literal["T4", "L4", "A100", "A100_40G", "A100_80G", "G4", "H100"]

DEFAULT_CU_RATES: dict[str, float] = {
    "T4": 1.5,
    "L4": 2.5,
    "A100": 7.0,
    "A100_40G": 5.5,
    "A100_80G": 9.5,
    "G4": 8.8,
    "H100": 18.0,
}

AVAILABLE_MODEL_FILES: list[dict[str, str]] = [
    {
        "file": "Q6_K/Qwen4-35B-A3B-abliterated-Q6_K-00001-of-00002.gguf",
        "label": "Q6_K (47.8 GiB · A100 80G 最优 + 无损 f16 KV)",
        "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
    },
    {
        "file": "Qwen4-35B-A3B-abliterated-Mix-33G.gguf",
        "label": "Orca Mix-33G (30.8 GiB · A100 40G 最优 · 需 Token)",
        "hf_repo": "orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
    },
    {
        "file": "Qwen4-35B-A3B-abliterated-Mix-31G.gguf",
        "label": "Orca Mix-31G (28.8 GiB · L4 24G 最优 · 需 Token)",
        "hf_repo": "orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
    },
    {
        "file": "Qwen4-35B-A3B-abliterated-IQ4_NL.gguf",
        "label": "IQ4_NL (29.9 GiB · T4 16G / 免 Token 保底)",
        "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
    },
]

PRESETS: list[dict[str, Any]] = [
    {
        "id": "g4_fp8_abliterated",
        "label": "G4 · 原生 FP8 (96G 最优)",
        "desc": "96GB Blackwell (SM120) · vLLM 原生 FP8 + FP8 KV · 512K 上下文 + MTP + Tool Calling",
        "values": {
            "engine": "vllm_fp8",
            "gpu_type": "G4",
            "high_ram": False,
            "hf_repo": "slugger2333/Qwen4-35B-A3B-FP8-Abliterated",
            "model_alias": "qwen4-35b-a3b-abliterated",
            "context_size": 524288,
            "kv_cache_dtype": "fp8",
            "gpu_memory_utilization": 0.90,
            "enable_mtp": True,
            "max_num_seqs": 4,
            "enable_vision": True,
        },
    },
    {
        "id": "h100_fp8_abliterated",
        "label": "H100 · 原生 FP8 (80G 极速)",
        "desc": "80GB HBM3 · vLLM 原生 FP8 + FP8 KV · 512K 上下文最高并发 (~18.0 CU/h)",
        "values": {
            "engine": "vllm_fp8",
            "gpu_type": "H100",
            "high_ram": False,
            "hf_repo": "slugger2333/Qwen4-35B-A3B-FP8-Abliterated",
            "model_alias": "qwen4-35b-a3b-abliterated",
            "context_size": 524288,
            "kv_cache_dtype": "fp8",
            "gpu_memory_utilization": 0.90,
            "enable_mtp": True,
            "max_num_seqs": 8,
            "enable_vision": True,
        },
    },
    {
        "id": "a100_80g_q6k_optimal",
        "label": "A100 80G · Q6_K 无损KV (80G 最优)",
        "desc": "80GB HBM2e · Q6_K (47.8G) + 原生 f16 无损 KV · 满血 512K 上下文 + 视觉 (~9.5 CU/h)",
        "values": {
            "engine": "llama_cpp_gguf",
            "gpu_type": "A100_80G",
            "high_ram": True,
            "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
            "model_file": "Q6_K/Qwen4-35B-A3B-abliterated-Q6_K-00001-of-00002.gguf",
            "model_alias": "qwen4-35b-a3b-abliterated",
            "context_size": 524288,
            "parallel_slots": 2,
            "offload_ngram_cpu": False,
            "enable_vision": True,
        },
    },
    {
        "id": "a100_40g_gguf_mix33g",
        "label": "A100 40G · Mix-33G (40G 最优)",
        "desc": "40GB 标准版 · 30.8 GiB 混精计算层全进显存 + 256K 上下文 + 视觉 (需 Token, ~5.5 CU/h)",
        "values": {
            "engine": "llama_cpp_gguf",
            "gpu_type": "A100_40G",
            "high_ram": False,
            "hf_repo": "orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
            "model_file": "Qwen4-35B-A3B-abliterated-Mix-33G.gguf",
            "model_alias": "qwen4-35b-a3b-abliterated",
            "context_size": 262144,
            "parallel_slots": 2,
            "offload_ngram_cpu": True,
            "enable_vision": True,
        },
    },
    {
        "id": "l4_gguf_mix31g",
        "label": "L4 · Mix-31G (24G 最优)",
        "desc": "24GB 显存 · 28.8 GiB 混精 + CPU 视觉投影 + 128K 上下文 (需 Token, ~2.5 CU/h)",
        "values": {
            "engine": "llama_cpp_gguf",
            "gpu_type": "L4",
            "high_ram": False,
            "hf_repo": "orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
            "model_file": "Qwen4-35B-A3B-abliterated-Mix-31G.gguf",
            "model_alias": "qwen4-35b-a3b-abliterated",
            "context_size": 131072,
            "parallel_slots": 2,
            "offload_ngram_cpu": True,
            "enable_vision": True,
        },
    },
    {
        "id": "t4_gguf_iq4",
        "label": "T4 · IQ4_NL (16G 保底)",
        "desc": "16GB 显存 + High-RAM · 公开免 Token · 32K 上下文高可用保底 (~1.5 CU/h)",
        "values": {
            "engine": "llama_cpp_gguf",
            "gpu_type": "T4",
            "high_ram": True,
            "hf_repo": "Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
            "model_file": "Qwen4-35B-A3B-abliterated-IQ4_NL.gguf",
            "model_alias": "qwen4-35b-a3b-abliterated",
            "context_size": 32768,
            "parallel_slots": 2,
            "offload_ngram_cpu": True,
            "enable_vision": False,
        },
    },
]

GPU_OPTIMAL_PROFILES: dict[str, dict[str, dict[str, Any]]] = {
    "G4": {
        "default_engine": "vllm_fp8",
        "vllm_fp8": {
            "engine": "vllm_fp8",
            "high_ram": False,
            "context_size": 524288,
            "kv_cache_dtype": "fp8",
            "gpu_memory_utilization": 0.90,
            "max_num_seqs": 4,
            "enable_mtp": True,
        },
        "llama_cpp_gguf": {
            "engine": "llama_cpp_gguf",
            "high_ram": False,
            "model_file": "Q6_K/Qwen4-35B-A3B-abliterated-Q6_K-00001-of-00002.gguf",
            "context_size": 524288,
            "parallel_slots": 2,
            "offload_ngram_cpu": False,
            "enable_mtp": True,
        },
    },
    "H100": {
        "default_engine": "vllm_fp8",
        "vllm_fp8": {
            "engine": "vllm_fp8",
            "high_ram": False,
            "context_size": 524288,
            "kv_cache_dtype": "fp8",
            "gpu_memory_utilization": 0.90,
            "max_num_seqs": 8,
            "enable_mtp": True,
        },
        "llama_cpp_gguf": {
            "engine": "llama_cpp_gguf",
            "high_ram": False,
            "model_file": "Q6_K/Qwen4-35B-A3B-abliterated-Q6_K-00001-of-00002.gguf",
            "context_size": 524288,
            "parallel_slots": 4,
            "offload_ngram_cpu": False,
            "enable_mtp": True,
        },
    },
    "A100_80G": {
        "default_engine": "llama_cpp_gguf",
        "vllm_fp8": {
            "engine": "vllm_fp8",
            "high_ram": True,
            "context_size": 262144,
            "kv_cache_dtype": "auto",
            "gpu_memory_utilization": 0.90,
            "max_num_seqs": 4,
            "enable_mtp": True,
        },
        "llama_cpp_gguf": {
            "engine": "llama_cpp_gguf",
            "high_ram": True,
            "model_file": "Q6_K/Qwen4-35B-A3B-abliterated-Q6_K-00001-of-00002.gguf",
            "context_size": 524288,
            "parallel_slots": 2,
            "offload_ngram_cpu": False,
            "enable_mtp": True,
            "enable_vision": True,
            "mmproj_file": "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf",
        },
    },
    "A100_40G": {
        "default_engine": "llama_cpp_gguf",
        "llama_cpp_gguf": {
            "engine": "llama_cpp_gguf",
            "high_ram": False,
            "model_file": "Qwen4-35B-A3B-abliterated-Q4_K_M.gguf",
            "token_hf_repo": "orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
            "token_model_file": "Qwen4-35B-A3B-abliterated-Mix-33G.gguf",
            "context_size": 262144,
            "parallel_slots": 2,
            "offload_ngram_cpu": True,
            "enable_mtp": True,
            "enable_vision": True,
            "mmproj_file": "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf",
        },
    },
    "L4": {
        "default_engine": "llama_cpp_gguf",
        "llama_cpp_gguf": {
            "engine": "llama_cpp_gguf",
            "high_ram": False,
            "model_file": "Qwen4-35B-A3B-abliterated-IQ4_NL.gguf",
            "token_hf_repo": "orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
            "token_model_file": "Qwen4-35B-A3B-abliterated-Mix-31G.gguf",
            "context_size": 131072,
            "parallel_slots": 2,
            "offload_ngram_cpu": True,
            "enable_mtp": True,
            "enable_vision": True,
            "mmproj_file": "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf",
        },
    },
    "T4": {
        "default_engine": "llama_cpp_gguf",
        "llama_cpp_gguf": {
            "engine": "llama_cpp_gguf",
            "high_ram": True,
            "model_file": "Qwen4-35B-A3B-abliterated-IQ4_NL.gguf",
            "context_size": 32768,
            "parallel_slots": 2,
            "offload_ngram_cpu": True,
            "enable_mtp": True,
            "enable_vision": False,
            "mmproj_file": "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf",
        },
    },
}

_SESSION_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$")
_HF_REPO_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}/[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}$")
_MODEL_FILE_RE = re.compile(r"^(?:[a-zA-Z0-9][a-zA-Z0-9._-]{0,31}/)?[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}\.gguf$")
_ALIAS_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_PROXY_RE = re.compile(r"^(?:https?|socks5h?)://[^\s\x00-\x1f\x7f]{3,240}$")


def _validate_proxy(v: str) -> str:
    clean = v.strip()
    if not clean:
        return ""
    if not _PROXY_RE.match(clean):
        raise ValueError("colab_proxy 必须是合法的 http/https/socks5/socks5h 代理地址")
    host = (urlparse(clean).hostname or "").strip().lower().strip("[]")
    if not host or host in ("169.254.169.254", "metadata", "metadata.google.internal", "instance-data"):
        raise ValueError("禁止使用云元数据地址作为 colab_proxy")
    return clean


def mask_proxy_url(url: str) -> str:
    if not url:
        return ""
    masked = re.sub(r"^((?:https?|socks5h?)://[^/\s:@]+:)[^@\s]+(@)", r"\1***\2", url)
    masked = re.sub(r"^((?:https?|socks5h?)://)[^/\s:@]+(@)", r"\1***\2", masked)
    return re.sub(r"(?i)([?&](?:access_token|token|key|secret|password|auth)=)[^&\s]+", r"\1***", masked)


def _validate_session_name(v: str) -> str:
    if not _SESSION_RE.match(v):
        raise ValueError("colab_session_name 格式非法，只允许字母/数字/下划线/短横线，且不能以短横线开头")
    return v


def _validate_hf_repo(v: str) -> str:
    if ".." in v or not _HF_REPO_RE.match(v):
        raise ValueError("hf_repo 必须是合法的 owner/repo 格式且不能包含 '..'")
    return v


def _validate_model_file(v: str) -> str:
    if ".." in v or not _MODEL_FILE_RE.match(v):
        raise ValueError("model_file 必须是合法的 .gguf 文件名且不能包含路径或 '..'")
    return v


def _validate_optional_gguf_file(v: str) -> str:
    clean = v.strip()
    if not clean:
        return ""
    return _validate_model_file(clean)


def _validate_drive_cache_dir(v: str) -> str:
    clean = v.strip()
    if not clean:
        return "/content/drive/MyDrive/colab-llm-cache"
    clean = clean.rstrip("/")
    if (
        not clean.startswith("/content/drive/")
        or len(clean) > 200
        or ".." in clean
        or "\\" in clean
        or any(ch in clean for ch in ("'", '"', "\n", "\r"))
        or any(ord(ch) < 32 for ch in clean)
    ):
        raise ValueError("Google Drive 缓存路径必须位于 /content/drive/ 下且不含非法字符")
    return clean


def _validate_cf_tunnel_url(v: str) -> str:
    clean = v.strip().rstrip("/")
    if not clean:
        return ""
    return validate_public_https_url(clean, label="固定隧道域名")


def _normalize_cf_tunnel_token(v: str) -> str:
    clean = v.strip()
    if not clean or clean == "__CLEAR__":
        return clean
    m = re.search(r"(eyJ[A-Za-z0-9_.-]{20,}=*)", clean)
    if m:
        return m.group(1)
    return clean


def _validate_drive_rclone_token(v: str) -> str:
    clean = v.strip()
    if not clean or clean == "__CLEAR__":
        return clean
    if not (clean.startswith("{") and clean.endswith("}")):
        m = re.search(r"(\{[\s\S]*\})", clean)
        if m:
            clean = m.group(1).strip()
    try:
        obj = json.loads(clean)
    except Exception as exc:
        raise ValueError("Google Drive 凭据必须是 rclone authorize 生成的合法 JSON 对象") from exc
    if not isinstance(obj, dict) or not any(k in obj for k in ("refresh_token", "access_token", "type")):
        raise ValueError("Google Drive 凭据 JSON 缺少 refresh_token / access_token / type 字段")
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _validate_hhmm(v: str) -> str:
    clean = v.strip()
    if not clean:
        return ""
    m = re.match(r"^(\d{1,2}):([0-5]\d)$", clean)
    if not m:
        raise ValueError("时间格式必须为 HH:MM（00:00 - 23:59）")
    hour = int(m.group(1))
    if hour < 0 or hour > 23:
        raise ValueError("时间小时数必须在 00 到 23 之间")
    return f"{hour:02d}:{m.group(2)}"


def _validate_model_alias(v: str) -> str:
    if not _ALIAS_RE.match(v):
        raise ValueError("model_alias 格式非法")
    return v


def _generate_gateway_key() -> str:
    return f"sk-vibe-{secrets.token_urlsafe(24)}"


class ApiKeyEntry(BaseModel):
    """Additional client API key with independent usage stats, quotas & revocation toggle."""

    id: str
    name: str = Field(min_length=1, max_length=40)
    key: str
    enabled: bool = True
    created_at: float
    request_count: int = 0
    last_used_at: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    rpm_limit: int = Field(default=0, ge=0, le=10000)
    token_quota: int = Field(default=0, ge=0, le=100_000_000_000)

    @field_validator("name")
    @classmethod
    def normalize_name(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("密钥备注名不能为空")
        return clean

    def to_public(self) -> dict[str, Any]:
        total_tokens = self.prompt_tokens + self.completion_tokens
        return {
            "id": self.id,
            "name": self.name,
            "key_masked": mask_secret(self.key),
            "enabled": self.enabled,
            "created_at": self.created_at,
            "request_count": self.request_count,
            "last_used_at": self.last_used_at,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "total_tokens": total_tokens,
            "rpm_limit": self.rpm_limit,
            "token_quota": self.token_quota,
            "quota_exceeded": self.token_quota > 0 and total_tokens >= self.token_quota,
        }


class FallbackTarget(BaseModel):
    """Single fallback GPU target with independent optimal parameters."""

    enabled: bool = True
    gpu_type: GpuType
    engine: Literal["vllm_fp8", "llama_cpp_gguf"] = "vllm_fp8"
    high_ram: bool = True
    hf_repo: str = "slugger2333/Qwen4-35B-A3B-FP8-Abliterated"
    model_file: str = "Qwen4-35B-A3B-abliterated-Q4_K_M.gguf"
    model_alias: str = "qwen4-35b-a3b-abliterated"
    context_size: int = Field(default=131072, ge=4096, le=1048576)
    kv_cache_dtype: Literal["auto", "fp8", "nvfp4"] = "fp8"
    gpu_memory_utilization: float = Field(default=0.90, ge=0.5, le=0.98)
    max_num_seqs: int = Field(default=4, ge=1, le=32)
    enable_mtp: bool = True
    parallel_slots: int = Field(default=2, ge=1, le=8)
    offload_ngram_cpu: bool = True
    enable_vision: bool = True
    mmproj_file: str = "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf"

    @field_validator("hf_repo")
    @classmethod
    def check_hf_repo(cls, v: str) -> str:
        return _validate_hf_repo(v)

    @field_validator("model_file")
    @classmethod
    def check_model_file(cls, v: str) -> str:
        return _validate_model_file(v)

    @field_validator("mmproj_file")
    @classmethod
    def check_mmproj_file(cls, v: str) -> str:
        return _validate_optional_gguf_file(v)

    @field_validator("model_alias")
    @classmethod
    def check_model_alias(cls, v: str) -> str:
        return _validate_model_alias(v)


def _default_fallback_chain() -> list[FallbackTarget]:
    return [
        FallbackTarget(
            enabled=True,
            gpu_type="H100",
            engine="vllm_fp8",
            high_ram=False,
            hf_repo="slugger2333/Qwen4-35B-A3B-FP8-Abliterated",
            model_alias="qwen4-35b-a3b-abliterated",
            context_size=524288,
            kv_cache_dtype="fp8",
            gpu_memory_utilization=0.90,
            max_num_seqs=8,
            enable_mtp=True,
        ),
        FallbackTarget(
            enabled=True,
            gpu_type="A100_80G",
            engine="llama_cpp_gguf",
            high_ram=True,
            hf_repo="Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
            model_file="Q6_K/Qwen4-35B-A3B-abliterated-Q6_K-00001-of-00002.gguf",
            model_alias="qwen4-35b-a3b-abliterated",
            context_size=524288,
            parallel_slots=2,
            offload_ngram_cpu=False,
        ),
        FallbackTarget(
            enabled=True,
            gpu_type="A100_40G",
            engine="llama_cpp_gguf",
            high_ram=False,
            hf_repo="Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
            model_file="Qwen4-35B-A3B-abliterated-Q4_K_M.gguf",
            model_alias="qwen4-35b-a3b-abliterated",
            context_size=262144,
            parallel_slots=2,
            offload_ngram_cpu=True,
        ),
        FallbackTarget(
            enabled=True,
            gpu_type="L4",
            engine="llama_cpp_gguf",
            high_ram=False,
            hf_repo="Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF",
            model_file="Qwen4-35B-A3B-abliterated-IQ4_NL.gguf",
            model_alias="qwen4-35b-a3b-abliterated",
            context_size=131072,
            parallel_slots=2,
            offload_ngram_cpu=True,
        ),
    ]


def mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


class AppConfig(BaseModel):
    """Persisted controller configuration."""

    engine: Literal["vllm_fp8", "llama_cpp_gguf"] = "vllm_fp8"
    colab_session_name: str = "qwen4-vibe"
    colab_auth_mode: Literal["oauth2", "adc"] = "oauth2"
    gpu_type: GpuType = "G4"
    high_ram: bool = False
    hf_repo: str = "slugger2333/Qwen4-35B-A3B-FP8-Abliterated"
    model_file: str = "Qwen4-35B-A3B-abliterated-Q4_K_M.gguf"
    hf_token: str = ""
    context_size: int = Field(default=524288, ge=4096, le=1048576)
    parallel_slots: int = Field(default=2, ge=1, le=8)
    offload_ngram_cpu: bool = True
    kv_cache_dtype: Literal["auto", "fp8", "nvfp4"] = "fp8"
    gpu_memory_utilization: float = Field(default=0.90, ge=0.5, le=0.98)
    enable_mtp: bool = True
    max_num_seqs: int = Field(default=4, ge=1, le=32)
    idle_auto_stop_enabled: bool = True
    idle_timeout_minutes: int = Field(default=20, ge=0, le=1440)
    deploy_timeout_minutes: int = Field(default=20, ge=5, le=90)
    auto_wake_on_request: bool = False
    gateway_api_key: str = Field(default_factory=_generate_gateway_key)
    model_alias: str = "qwen4-35b-a3b-abliterated"
    cu_rates: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_CU_RATES))
    enable_gpu_fallback: bool = True
    fallback_chain: list[FallbackTarget] = Field(default_factory=_default_fallback_chain)
    max_allocation_rounds: int = Field(default=12, ge=1, le=120)
    retry_round_interval_seconds: int = Field(default=20, ge=2, le=300)
    adopt_existing_gpu_session: bool = True
    colab_proxy: str = ""
    rewrite_model_alias: bool = True
    auto_inject_stream_usage: bool = True
    webhook_url: str = ""
    api_keys: list[ApiKeyEntry] = Field(default_factory=list)
    enable_vision: bool = True
    mmproj_file: str = "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf"
    enable_drive_cache: bool = False
    drive_cache_dir: str = "/content/drive/MyDrive/colab-llm-cache"
    drive_rclone_token: str = Field(default="", max_length=8192)
    min_cu_balance: float = Field(default=0.0, ge=0.0, le=50000.0)
    max_session_hours: float = Field(default=0.0, ge=0.0, le=168.0)
    cf_tunnel_token: str = Field(default="", max_length=2048)
    cf_tunnel_public_url: str = Field(default="", max_length=512)
    enable_kv_slot_persistence: bool = True
    schedule_enabled: bool = False
    schedule_start_time: str = ""
    schedule_stop_time: str = ""
    schedule_weekdays_only: bool = False
    auto_clean_orphan_sessions: bool = False
    auto_recover_on_preempt: bool = False
    max_auto_recoveries: int = Field(default=3, ge=1, le=20)
    auto_upgrade_gpu: bool = True
    auto_upgrade_interval_seconds: int = Field(default=180, ge=30, le=3600)

    # Security settings
    admin_password_hash: str = ""
    session_secret: str = Field(default_factory=lambda: secrets.token_hex(32))
    session_ttl_hours: int = Field(default=12, ge=1, le=168)
    trust_proxy_headers: bool = False
    allow_unverified_hf_repo: bool = False

    @field_validator("colab_session_name")
    @classmethod
    def check_session_name(cls, v: str) -> str:
        return _validate_session_name(v)

    @field_validator("hf_repo")
    @classmethod
    def check_hf_repo(cls, v: str) -> str:
        return _validate_hf_repo(v)

    @field_validator("model_file")
    @classmethod
    def check_model_file(cls, v: str) -> str:
        return _validate_model_file(v)

    @field_validator("mmproj_file")
    @classmethod
    def check_mmproj_file(cls, v: str) -> str:
        return _validate_optional_gguf_file(v)

    @field_validator("drive_cache_dir")
    @classmethod
    def check_drive_cache_dir(cls, v: str) -> str:
        return _validate_drive_cache_dir(v)

    @field_validator("cf_tunnel_public_url")
    @classmethod
    def check_cf_tunnel_public_url(cls, v: str) -> str:
        return _validate_cf_tunnel_url(v)

    @field_validator("cf_tunnel_token")
    @classmethod
    def check_cf_tunnel_token(cls, v: str) -> str:
        return _normalize_cf_tunnel_token(v)

    @field_validator("drive_rclone_token")
    @classmethod
    def check_drive_rclone_token(cls, v: str) -> str:
        return _validate_drive_rclone_token(v)

    @field_validator("schedule_start_time", "schedule_stop_time")
    @classmethod
    def check_schedule_time(cls, v: str) -> str:
        return _validate_hhmm(v)

    @field_validator("model_alias")
    @classmethod
    def check_model_alias(cls, v: str) -> str:
        return _validate_model_alias(v)

    @field_validator("colab_proxy")
    @classmethod
    def check_colab_proxy(cls, v: str) -> str:
        return _validate_proxy(v)

    @field_validator("webhook_url")
    @classmethod
    def check_webhook_url(cls, v: str) -> str:
        return validate_webhook_url(v)

    def to_public_dict(self) -> dict[str, Any]:
        """Return config safe for authenticated frontend display (never exposes secrets)."""
        data = self.model_dump(
            exclude={
                "admin_password_hash",
                "session_secret",
                "hf_token",
                "gateway_api_key",
                "colab_proxy",
                "webhook_url",
                "cf_tunnel_token",
                "drive_rclone_token",
                "api_keys",
            }
        )
        token = self.effective_hf_token()
        data["hf_token"] = ""
        data["hf_token_configured"] = bool(token)
        data["hf_token_masked"] = mask_secret(token)
        data["colab_proxy"] = mask_proxy_url(self.colab_proxy)
        data["colab_proxy_configured"] = bool(self.colab_proxy)
        data["webhook_url"] = mask_webhook_url(self.webhook_url)
        data["webhook_configured"] = bool(self.webhook_url)
        data["cf_tunnel_token"] = ""
        data["cf_tunnel_token_configured"] = bool(self.cf_tunnel_token)
        data["cf_tunnel_token_masked"] = mask_secret(self.cf_tunnel_token)
        data["drive_rclone_token"] = ""
        data["drive_rclone_token_configured"] = bool(self.drive_rclone_token)
        data["drive_rclone_token_masked"] = "已绑定 rclone 凭据" if self.drive_rclone_token else "未配置"
        data["api_keys"] = [item.to_public() for item in self.api_keys]
        data["gateway_api_key_masked"] = mask_secret(self.gateway_api_key)
        data["available_model_files"] = AVAILABLE_MODEL_FILES
        return data

    def effective_hf_token(self) -> str:
        return (self.hf_token or os.environ.get("HF_TOKEN", "")).strip()

    def requires_hf_token(self) -> bool:
        return self.hf_repo.strip().lower().startswith("orcarouter/")


class ConfigUpdate(BaseModel):
    """Partial configuration update payload."""

    engine: Literal["vllm_fp8", "llama_cpp_gguf"] | None = None
    colab_session_name: str | None = None
    colab_auth_mode: Literal["oauth2", "adc"] | None = None
    gpu_type: GpuType | None = None
    high_ram: bool | None = None
    hf_repo: str | None = None
    model_file: str | None = None
    hf_token: str | None = None
    context_size: int | None = Field(default=None, ge=4096, le=1048576)
    parallel_slots: int | None = Field(default=None, ge=1, le=8)
    offload_ngram_cpu: bool | None = None
    kv_cache_dtype: Literal["auto", "fp8", "nvfp4"] | None = None
    gpu_memory_utilization: float | None = Field(default=None, ge=0.5, le=0.98)
    enable_mtp: bool | None = None
    max_num_seqs: int | None = Field(default=None, ge=1, le=32)
    idle_auto_stop_enabled: bool | None = None
    idle_timeout_minutes: int | None = Field(default=None, ge=0, le=1440)
    deploy_timeout_minutes: int | None = Field(default=None, ge=5, le=90)
    auto_wake_on_request: bool | None = None
    model_alias: str | None = None
    cu_rates: dict[str, float] | None = None
    enable_gpu_fallback: bool | None = None
    fallback_chain: list[FallbackTarget] | None = None
    max_allocation_rounds: int | None = Field(default=None, ge=1, le=120)
    retry_round_interval_seconds: int | None = Field(default=None, ge=2, le=300)
    adopt_existing_gpu_session: bool | None = None
    colab_proxy: str | None = None
    rewrite_model_alias: bool | None = None
    auto_inject_stream_usage: bool | None = None
    webhook_url: str | None = None
    enable_vision: bool | None = None
    mmproj_file: str | None = None
    enable_drive_cache: bool | None = None
    drive_cache_dir: str | None = None
    drive_rclone_token: str | None = Field(default=None, max_length=8192)
    min_cu_balance: float | None = Field(default=None, ge=0.0, le=50000.0)
    max_session_hours: float | None = Field(default=None, ge=0.0, le=168.0)
    cf_tunnel_token: str | None = Field(default=None, max_length=2048)
    cf_tunnel_public_url: str | None = Field(default=None, max_length=512)
    enable_kv_slot_persistence: bool | None = None
    schedule_enabled: bool | None = None
    schedule_start_time: str | None = None
    schedule_stop_time: str | None = None
    schedule_weekdays_only: bool | None = None
    auto_clean_orphan_sessions: bool | None = None
    auto_recover_on_preempt: bool | None = None
    max_auto_recoveries: int | None = Field(default=None, ge=1, le=20)
    auto_upgrade_gpu: bool | None = None
    auto_upgrade_interval_seconds: int | None = Field(default=None, ge=30, le=3600)
    session_ttl_hours: int | None = Field(default=None, ge=1, le=168)
    trust_proxy_headers: bool | None = None
    allow_unverified_hf_repo: bool | None = None

    @field_validator("colab_session_name")
    @classmethod
    def check_session_name(cls, v: str | None) -> str | None:
        return _validate_session_name(v) if v is not None else None

    @field_validator("hf_repo")
    @classmethod
    def check_hf_repo(cls, v: str | None) -> str | None:
        return _validate_hf_repo(v) if v is not None else None

    @field_validator("model_file")
    @classmethod
    def check_model_file(cls, v: str | None) -> str | None:
        return _validate_model_file(v) if v is not None else None

    @field_validator("mmproj_file")
    @classmethod
    def check_mmproj_file(cls, v: str | None) -> str | None:
        return _validate_optional_gguf_file(v) if v is not None else None

    @field_validator("drive_cache_dir")
    @classmethod
    def check_drive_cache_dir(cls, v: str | None) -> str | None:
        return _validate_drive_cache_dir(v) if v is not None else None

    @field_validator("cf_tunnel_public_url")
    @classmethod
    def check_cf_tunnel_public_url(cls, v: str | None) -> str | None:
        if v is None:
            return None
        clean = v.strip()
        if not clean or clean == "__CLEAR__":
            return clean
        return _validate_cf_tunnel_url(clean)

    @field_validator("cf_tunnel_token")
    @classmethod
    def check_cf_tunnel_token(cls, v: str | None) -> str | None:
        return _normalize_cf_tunnel_token(v) if v is not None else None

    @field_validator("drive_rclone_token")
    @classmethod
    def check_drive_rclone_token(cls, v: str | None) -> str | None:
        return _validate_drive_rclone_token(v) if v is not None else None

    @field_validator("schedule_start_time", "schedule_stop_time")
    @classmethod
    def check_schedule_time(cls, v: str | None) -> str | None:
        if v is None:
            return None
        clean = v.strip()
        if clean == "__CLEAR__":
            return ""
        return _validate_hhmm(clean)

    @field_validator("model_alias")
    @classmethod
    def check_model_alias(cls, v: str | None) -> str | None:
        return _validate_model_alias(v) if v is not None else None

    @field_validator("colab_proxy")
    @classmethod
    def check_colab_proxy(cls, v: str | None) -> str | None:
        if v is None:
            return None
        clean = v.strip()
        if not clean or clean == "__CLEAR__":
            return clean
        if ":***@" in clean:
            return clean
        return _validate_proxy(clean)

    @field_validator("webhook_url")
    @classmethod
    def check_webhook_url(cls, v: str | None) -> str | None:
        if v is None:
            return None
        clean = v.strip()
        if not clean or clean == "__CLEAR__":
            return clean
        if "/..." in clean:
            return clean
        return validate_webhook_url(clean)


class UsageStats(BaseModel):
    """Persisted cumulative runtime & CU estimation stats."""

    total_runtime_seconds: float = 0.0
    total_estimated_cu: float = 0.0
    total_requests: int = 0
    sessions_count: int = 0
    last_stop_reason: str = ""
    last_stopped_at: float | None = None


class ConfigStore:
    """JSON persistence for config, security credentials, and usage stats."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.data_dir, 0o700)
        except OSError:
            pass
        self.config_path = self.data_dir / "config.json"
        self.stats_path = self.data_dir / "stats.json"
        self.initial_password_path = self.data_dir / "admin_initial_password.txt"
        self._config = self._load_config()
        self._ensure_admin_password()
        self._stats = self._load_stats()
        self._last_key_flush_at: float = 0.0
        self._stats_dirty: bool = False
        self._last_stats_flush_at: float = time.time()
        self._subkey_rpm_windows: dict[str, deque[float]] = {}

    def _load_config(self) -> AppConfig:
        if self.config_path.exists():
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                merged_rates = dict(DEFAULT_CU_RATES)
                if isinstance(raw.get("cu_rates"), dict):
                    merged_rates.update(raw["cu_rates"])
                raw["cu_rates"] = merged_rates
                return AppConfig.model_validate(raw)
            except Exception:
                pass
        cfg = AppConfig()
        self._save_json(self.config_path, cfg.model_dump())
        return cfg

    def _ensure_admin_password(self) -> None:
        if self._config.admin_password_hash:
            return
        env_pw = os.environ.get("QWEN4_ADMIN_PASSWORD", "").strip()
        initial_pw = env_pw if len(env_pw) >= 8 else secrets.token_urlsafe(15)
        self._config = self._config.model_copy(
            update={"admin_password_hash": hash_password(initial_pw)}
        )
        self._save_json(self.config_path, self._config.model_dump())
        if not env_pw:
            tmp = self.initial_password_path.with_suffix(".tmp")
            tmp.write_text(initial_pw + "\n", encoding="utf-8")
            os.chmod(tmp, 0o600)
            tmp.replace(self.initial_password_path)

    def _load_stats(self) -> UsageStats:
        if self.stats_path.exists():
            try:
                raw = json.loads(self.stats_path.read_text(encoding="utf-8"))
                return UsageStats.model_validate(raw)
            except Exception:
                pass
        stats = UsageStats()
        self._save_json(self.stats_path, stats.model_dump())
        return stats

    @staticmethod
    def _save_json(path: Path, payload: dict[str, Any]) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(path)

    @property
    def config(self) -> AppConfig:
        return self._config

    @property
    def stats(self) -> UsageStats:
        return self._stats

    def update_config(self, patch: ConfigUpdate) -> AppConfig:
        updates = patch.model_dump(exclude_none=True)
        if "hf_token" in updates:
            token_val = updates["hf_token"].strip()
            if token_val == "__CLEAR__":
                updates["hf_token"] = ""
            elif token_val == "":
                updates.pop("hf_token")
            else:
                updates["hf_token"] = token_val

        if "colab_proxy" in updates:
            proxy_val = updates["colab_proxy"].strip()
            if ":***@" in proxy_val:
                updates.pop("colab_proxy")
            elif proxy_val == "__CLEAR__":
                updates["colab_proxy"] = ""
            else:
                updates["colab_proxy"] = proxy_val

        if "webhook_url" in updates:
            wh_val = updates["webhook_url"].strip()
            if "/..." in wh_val:
                updates.pop("webhook_url")
            elif wh_val == "__CLEAR__":
                updates["webhook_url"] = ""
            else:
                updates["webhook_url"] = wh_val

        if "cf_tunnel_token" in updates:
            cf_tok = updates["cf_tunnel_token"].strip()
            if cf_tok == "__CLEAR__":
                updates["cf_tunnel_token"] = ""
            elif cf_tok == "":
                updates.pop("cf_tunnel_token")
            else:
                updates["cf_tunnel_token"] = cf_tok

        if "cf_tunnel_public_url" in updates:
            cf_url = updates["cf_tunnel_public_url"].strip()
            if cf_url == "__CLEAR__":
                updates["cf_tunnel_public_url"] = ""
            else:
                updates["cf_tunnel_public_url"] = cf_url.rstrip("/")

        if "drive_rclone_token" in updates:
            rclone_tok = updates["drive_rclone_token"].strip()
            if rclone_tok == "__CLEAR__":
                updates["drive_rclone_token"] = ""
            elif rclone_tok == "":
                updates.pop("drive_rclone_token")
            else:
                updates["drive_rclone_token"] = rclone_tok

        merged = self._config.model_dump()
        if "cu_rates" in updates:
            rates = dict(merged.get("cu_rates", DEFAULT_CU_RATES))
            rates.update(updates.pop("cu_rates"))
            merged["cu_rates"] = rates
        merged.update(updates)
        self._config = AppConfig.model_validate(merged)
        self._save_json(self.config_path, self._config.model_dump())
        return self._config

    def set_admin_password(self, new_password: str) -> None:
        self._config = self._config.model_copy(
            update={"admin_password_hash": hash_password(new_password)}
        )
        self._save_json(self.config_path, self._config.model_dump())
        if self.initial_password_path.exists():
            try:
                self.initial_password_path.unlink()
            except OSError:
                pass

    def rotate_gateway_key(self) -> str:
        new_key = _generate_gateway_key()
        self._config = self._config.model_copy(update={"gateway_api_key": new_key})
        self._save_json(self.config_path, self._config.model_dump())
        return new_key

    def create_api_key(self, name: str, *, rpm_limit: int = 0, token_quota: int = 0) -> ApiKeyEntry:
        if len(self._config.api_keys) >= 50:
            raise ValueError("最多允许创建 50 把子密钥")
        entry = ApiKeyEntry(
            id=f"k_{secrets.token_hex(4)}",
            name=name,
            key=_generate_gateway_key(),
            enabled=True,
            created_at=time.time(),
            rpm_limit=max(0, int(rpm_limit)),
            token_quota=max(0, int(token_quota)),
        )
        updated_keys = [*self._config.api_keys, entry]
        self._config = self._config.model_copy(update={"api_keys": updated_keys})
        self._save_json(self.config_path, self._config.model_dump())
        return entry

    def toggle_api_key(self, key_id: str, enabled: bool) -> ApiKeyEntry | None:
        target: ApiKeyEntry | None = None
        new_keys: list[ApiKeyEntry] = []
        for item in self._config.api_keys:
            if item.id == key_id:
                target = item.model_copy(update={"enabled": enabled})
                new_keys.append(target)
            else:
                new_keys.append(item)
        if target is None:
            return None
        self._config = self._config.model_copy(update={"api_keys": new_keys})
        self._save_json(self.config_path, self._config.model_dump())
        return target

    def update_api_key_limits(
        self,
        key_id: str,
        *,
        name: str | None = None,
        rpm_limit: int | None = None,
        token_quota: int | None = None,
    ) -> ApiKeyEntry | None:
        target: ApiKeyEntry | None = None
        new_keys: list[ApiKeyEntry] = []
        for item in self._config.api_keys:
            if item.id == key_id:
                patch: dict[str, Any] = {}
                if name is not None:
                    patch["name"] = ApiKeyEntry.normalize_name(name)
                if rpm_limit is not None:
                    patch["rpm_limit"] = max(0, int(rpm_limit))
                if token_quota is not None:
                    patch["token_quota"] = max(0, int(token_quota))
                target = item.model_copy(update=patch)
                new_keys.append(target)
            else:
                new_keys.append(item)
        if target is None:
            return None
        self._config = self._config.model_copy(update={"api_keys": new_keys})
        self._save_json(self.config_path, self._config.model_dump())
        return target

    def reset_api_key_usage(self, key_id: str) -> ApiKeyEntry | None:
        target: ApiKeyEntry | None = None
        new_keys: list[ApiKeyEntry] = []
        for item in self._config.api_keys:
            if item.id == key_id:
                target = item.model_copy(
                    update={
                        "request_count": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "cached_tokens": 0,
                    }
                )
                new_keys.append(target)
            else:
                new_keys.append(item)
        if target is None:
            return None
        self._subkey_rpm_windows.pop(key_id, None)
        self._config = self._config.model_copy(update={"api_keys": new_keys})
        self._save_json(self.config_path, self._config.model_dump())
        return target

    def delete_api_key(self, key_id: str) -> bool:
        new_keys = [item for item in self._config.api_keys if item.id != key_id]
        if len(new_keys) == len(self._config.api_keys):
            return False
        self._subkey_rpm_windows.pop(key_id, None)
        self._config = self._config.model_copy(update={"api_keys": new_keys})
        self._save_json(self.config_path, self._config.model_dump())
        return True

    def authenticate_gateway_key_detailed(
        self, provided_key: str, *, consume_rpm: bool = True
    ) -> dict[str, Any] | None:
        """Validate primary or enabled sub-key with RPM & token quota checks."""
        if not provided_key:
            return None
        if secrets.compare_digest(provided_key, self._config.gateway_api_key):
            return {"status": "ok", "key_id": "primary", "key_name": "默认主密钥"}

        for item in self._config.api_keys:
            if item.enabled and secrets.compare_digest(provided_key, item.key):
                used_tokens = item.prompt_tokens + item.completion_tokens
                if item.token_quota > 0 and used_tokens >= item.token_quota:
                    return {
                        "status": "quota_exceeded",
                        "key_id": item.id,
                        "key_name": item.name,
                        "token_quota": item.token_quota,
                        "used_tokens": used_tokens,
                    }

                now = time.time()
                if consume_rpm and item.rpm_limit > 0:
                    win = self._subkey_rpm_windows.setdefault(item.id, deque())
                    cutoff = now - 60.0
                    while win and win[0] <= cutoff:
                        win.popleft()
                    if len(win) >= item.rpm_limit:
                        retry_after = max(1, int(60.0 - (now - win[0])) + 1)
                        return {
                            "status": "rpm_exceeded",
                            "key_id": item.id,
                            "key_name": item.name,
                            "rpm_limit": item.rpm_limit,
                            "retry_after": retry_after,
                        }
                    win.append(now)

                item.request_count += 1
                item.last_used_at = now
                if item.request_count % 20 == 1 or (now - self._last_key_flush_at >= 30.0):
                    self._last_key_flush_at = now
                    self._save_json(self.config_path, self._config.model_dump())
                return {"status": "ok", "key_id": item.id, "key_name": item.name}
        return None

    def authenticate_gateway_key(self, provided_key: str) -> str | None:
        """Validate either primary gateway key or any enabled sub-key; return matched key label."""
        info = self.authenticate_gateway_key_detailed(provided_key, consume_rpm=True)
        if info and info.get("status") == "ok":
            return str(info["key_name"])
        return None

    def record_api_key_tokens(
        self,
        key_id: str,
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        cached_tokens: int | None = None,
    ) -> None:
        """Accumulate prompt, completion, and cached token billing for a sub-key."""
        if not key_id or key_id == "primary":
            return
        pt = max(0, int(prompt_tokens or 0))
        ct = max(0, int(completion_tokens or 0))
        cached = max(0, int(cached_tokens or 0))
        if pt == 0 and ct == 0 and cached == 0:
            return
        for item in self._config.api_keys:
            if item.id == key_id:
                item.prompt_tokens += pt
                item.completion_tokens += ct
                item.cached_tokens += cached
                self._last_key_flush_at = time.time()
                self._save_json(self.config_path, self._config.model_dump())
                return

    def export_backup(self) -> dict[str, Any]:
        """Export sanitized controller configuration backup (never exports any secrets or keys)."""
        exclude_fields = {
            "admin_password_hash",
            "session_secret",
            "hf_token",
            "gateway_api_key",
            "colab_proxy",
            "webhook_url",
            "cf_tunnel_token",
            "drive_rclone_token",
            "api_keys",
        }
        cfg_data = self._config.model_dump(exclude=exclude_fields)
        return {
            "schema_version": 1,
            "exported_at": round(time.time(), 3),
            "config": cfg_data,
        }

    def import_backup(self, backup: dict[str, Any]) -> AppConfig:
        """Validate and apply sanitized configuration parameters while always preserving local secrets."""
        if not isinstance(backup, dict):
            raise ValueError("备份数据格式必须是 JSON 对象")
        raw_cfg = backup.get("config") if isinstance(backup.get("config"), dict) else backup
        if not isinstance(raw_cfg, dict) or not raw_cfg:
            raise ValueError("备份文件中未找到有效的 config 对象")

        candidate = dict(raw_cfg)
        secret_fields = (
            "admin_password_hash",
            "session_secret",
            "hf_token",
            "gateway_api_key",
            "colab_proxy",
            "webhook_url",
            "cf_tunnel_token",
            "drive_rclone_token",
            "api_keys",
        )
        current_dump = self._config.model_dump()
        for field in secret_fields:
            candidate[field] = current_dump.get(field)

        merged = dict(current_dump)
        merged.update(candidate)
        merged["admin_password_hash"] = self._config.admin_password_hash
        merged["session_secret"] = self._config.session_secret

        rates = dict(DEFAULT_CU_RATES)
        if isinstance(merged.get("cu_rates"), dict):
            rates.update(merged["cu_rates"])
        merged["cu_rates"] = rates

        validated = AppConfig.model_validate(merged)
        self._config = validated
        self._save_json(self.config_path, self._config.model_dump())
        return self._config

    def record_session_usage(
        self, duration_seconds: float, estimated_cu: float, stop_reason: str, stopped_at: float
    ) -> UsageStats:
        self._stats.total_runtime_seconds += max(0.0, duration_seconds)
        self._stats.total_estimated_cu += max(0.0, estimated_cu)
        self._stats.sessions_count += 1
        self._stats.last_stop_reason = stop_reason
        self._stats.last_stopped_at = stopped_at
        self._stats_dirty = False
        self._last_stats_flush_at = time.time()
        self._save_json(self.stats_path, self._stats.model_dump())
        return self._stats

    def increment_requests(self) -> None:
        self._stats.total_requests += 1
        self._stats_dirty = True
        now = time.time()
        if now - self._last_stats_flush_at >= 15.0:
            self.flush_stats()

    def flush_stats(self) -> None:
        if not self._stats_dirty:
            return
        self._stats_dirty = False
        self._last_stats_flush_at = time.time()
        self._save_json(self.stats_path, self._stats.model_dump())
