# Qwen4 Colab Controller

[![CI & Docker Publish](https://github.com/Xiaobin2333/qwen4-colab-controller/actions/workflows/docker-publish.yml/badge.svg)](https://github.com/Xiaobin2333/qwen4-colab-controller/actions/workflows/docker-publish.yml)
[![Docker Image](https://img.shields.io/badge/ghcr.io-qwen4--colab--controller-blue?logo=docker)](https://github.com/Xiaobin2333/qwen4-colab-controller/pkgs/container/qwen4-colab-controller)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

基于 **FastAPI + Google Colab CLI** 构建的 GPU 大模型自动化推理调度控制器与 **多协议 AI 兼容反向代理网关**（同时支持 **OpenAI Chat Completions**、**OpenAI Responses API** 与 **Anthropic Messages API**）。支持双引擎（`vLLM FP8` + `llama.cpp GGUF`）多卡自适应调度、后台影子槽位零中断热升配、按需冷启动唤醒、超长上下文前缀缓存监控与多子密钥配额账单管理。

---

## 系统架构

```mermaid
flowchart LR
    Client["多协议 AI 客户端\n(Claude Code / Codex CLI / Cursor / Chatbox / SDK)"] -->|HTTPS + Bearer 或 x-api-key| Gateway["Colab 控制器网关 (:8790)\nChat · Responses · Messages 适配 / 鉴权 / 配额 / 自动唤醒"]
    Admin["Web 控制台\n(公开状态大盘 + 管理员后台)"] <--> Gateway
    Gateway -->|Cloudflare Tunnel| Colab["Google Colab GPU 运行时\n(G4 / H100 / A100 / L4 / T4)"]
    Colab -->|vLLM FP8 或 llama.cpp GGUF| Model["推理引擎 + 视觉多模态 + KV Cache"]
    Gateway -.->|后台影子探测| Upgrade["高顺位 GPU 零中断热升配"]
    Gateway -.->|状态事件| Webhook["多平台 Webhook 告警\n(飞书 / 钉钉 / 企微 / Telegram / Bark)"]
```

---

## 核心特性

### 1. 双引擎自适应调度与 PTX / CUDA 兼容自愈
- **vLLM 原生 FP8 引擎**：面向 `G4 (96GB Blackwell)`、`H100 (80GB)` 与 `A100 80G`，支持 FP8 权重与 FP8 KV Cache、Prefix Caching、MTP 投机解码以及多模态视觉输入。
- **Blackwell (SM120) 自愈**：针对 `G4` 宿主机驱动与 `vLLM` FlashAttention PTX 工具链代差，自动探测并挂载最新版 `cuda-compat-13-*`，内置 `TORCH_SDPA` 视觉编码器后端兜底，确保大显存稳定拉起满血 512K 上下文。
- **llama.cpp GGUF 引擎**：面向 `A100`、`L4`、`T4`，自动开启 `--kv-unified`、`--cache-ram`、Mamba Shared Prefix Checkpoint 与 `--mmproj` 视觉识图。

### 2. 多顺位抢卡、无损热升配与容器热接管
- **库存回退与多轮抢卡**：首选 GPU 暂无库存时自动按优先顺位降级拉起可用显卡先提供服务，不浪费等待窗口。
- **后台影子零中断升配**：在低顺位卡稳定服务期间，后台影子会话按配置间隔自动探测高顺位显卡（如从 `A100` 升配至 `G4`），抢到并完成模型预热后毫秒级热切换上游隧道再释放旧卡，业务请求零感知。
- **原地热重载保护**：在线修改上下文、并发槽位、量化/模型参数支持直接复用现有 GPU 实例原地重载，且与会话累计开机时长解耦，避免长时间运行后重载触发误删卡。
- **容器重启无损接管**：控制器服务重启或镜像升级后自动探测云端存活 Colab 会话与隧道健康状态，无缝接管继续服务。

### 3. 按需冷启动、空闲休眠与算力护栏
- **API 请求自动唤醒**：开启后，当机器处于休眠状态时收到 `/v1/chat/completions` 等推理请求会自动拉起 GPU 并转发请求。
- **三重成本护栏**：支持 **无调用空闲自动停机**、**最低算力余额 (CU) 阈值停机**、**单次最长连续运行时间保护**。

### 4. 多协议全兼容网关与超长上下文缓存观测
- **三大主流协议开箱即用**：完整支持 **OpenAI Chat Completions (`/v1/chat/completions`)**、**OpenAI Responses API (`/v1/responses` & `/v1/responses/compact`)** 与 **Anthropic Messages API (`/v1/messages` & `/v1/messages/count_tokens`)**，直接对接 Claude Code、Codex CLI、Cursor、Chatbox 及官方 Python/JS SDK。
- **Codex CLI 与 Claude Code 深度适配（`vLLM` + `llama.cpp` 双引擎）**：
  - **Responses 双向可逆工具桥接**：自动将 Codex 自定义自由文本/Lark 语法工具（`type: "custom"`, 如 `apply_patch`）、`tool_search` 延迟发现工具、`namespace` 分组工具、`additional_tools` 与 `agent_message` 透明降级并剥离客户端私有字段（即使在 `>=64KB` 大上下文载荷下），出站流式/非流式再实时增量还原为 `custom_tool_call`（`response.custom_tool_call_input.delta/.done`）、`tool_search_call` 与 `namespace` 调用；并在原生不支持 `/v1/responses/compact` 时自动摘要压缩兜底。
  - **Anthropic Messages 与 Chat 鲁棒兼容**：自动修正 `thinking.budget_tokens` 与 `max_tokens` 约束、补齐内置工具 Schema 与 `thinking.signature`/`signature_delta` 闭环、为无参流式工具补齐 `{}`、在 `llama.cpp` 下规范化 `developer` 角色、合并并行工具调用以及适配 `max_completion_tokens`。
- **原生直通优先 + 智能回退双保险**：上游引擎原生支持对应端点时零开销直通；遇到 `404`/`405`/`501`（按会话记住）或 `400`/`422` 协议反序列化/Schema 不兼容（严格区分于上下文超长错误）时，自动无缝切换至内置 `/v1/chat/completions` 转换通道重试，完整支持 Thinking 思考块、Tool Calling、多模态视觉与 `count_tokens` 离线秒回。
- **精细化客户端容错与兼容**：同时支持 `Authorization: Bearer` 与 `x-api-key` 鉴权、CORS 跨域预检、`llama.cpp` `store=true` 参数清洗、Python 默认 `User-Agent` 清洗防 Cloudflare 403，并自动归一化 `/v1/v1/messages` 重复前缀或无 `/v1` 根路径请求。
- **全协议缓存观测与计量**：统一采集 `llama.cpp` (`usage`/`timings`) 与 `vLLM` `/metrics`（Prefix Cache Hits / Queries 差值），对 Chat、Responses 与 Anthropic Messages 均能精准统计 TTFT、输出速度 (`tok/s`)、缓存命中率与子密钥 Token 账单。

### 5. 双视图控制台与多子密钥审计
- **公开状态大盘（免登录）**：对访客展示实时 GPU/显存、CPU 核数与负载、系统内存 (RAM)、磁盘/并发槽位、当前运行模型与量化等级、平均 TTFT 与输出速度，**严格隔离**账号邮箱、算力余额、代理、Webhook 与密钥等任何敏感字段。
- **多子密钥配额账单**：支持签发多个子 `Bearer Token`，独立配置 RPM 限流、Token 配额上限、启停开关与用量审计报表。
- **便携配置迁移**：支持脱敏配置导出与含密钥迁移包导入，支持飞书、钉钉、企业微信、Telegram、Bark、自定义 JSON Webhook 告警。

---

## Colab GPU 最优档位预设参考

控制器内置面向不同显存规格的开箱即用预设（可在 Web 控制台一键切换或自定义 HuggingFace 仓库与量化权重）：

| GPU 规格 | 显存 | 推荐引擎 | 推荐权重 / 量化 | KV Cache 精度 | 默认上下文 | 参考消耗 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **G4 (Blackwell SM120)** | 96 GB | `vLLM` | 原生 FP8 | `fp8` | 512K (`524288`) | ~8.8 CU/h |
| **H100 (Hopper)** | 80 GB | `vLLM` | 原生 FP8 | `fp8` | 512K (`524288`) | ~18.0 CU/h |
| **A100 80G** | 80 GB | `llama.cpp` / `vLLM` | `Q6_K` GGUF | `f16` 无损 | 512K (`524288`) | ~9.5 CU/h |
| **A100 40G** | 40 GB | `llama.cpp` | `Mix-33G` / `Q4_K_M` | `f16` | 256K (`262144`) | ~5.5 CU/h |
| **L4** | 24 GB | `llama.cpp` | `Mix-31G` / `IQ4_NL` | `f16` | 128K (`131072`) | ~2.5 CU/h |
| **T4** | 16 GB | `llama.cpp` | `IQ4_NL` (High-RAM) | `f16` | 32K (`32768`) | ~1.5 CU/h |

---

## 快速部署

> **部署地域建议**：Google Colab 按请求发起服务器 IP 分配算力池，强烈建议部署在 **美国区域 VPS** 以直连北美高配算力池；若部署在其他地区，可在控制台配置 **Colab CLI 代理**（支持 HTTP / SOCKS5）。

### 方式一：Docker / Docker Compose 部署（推荐）

镜像由 GitHub Actions 自动构建并发布至 GitHub Container Registry：
`ghcr.io/xiaobin2333/qwen4-colab-controller:latest`

#### 1. 使用预构建镜像一键启动

```bash
git clone https://github.com/Xiaobin2333/qwen4-colab-controller.git
cd qwen4-colab-controller
cp .env.example .env

# 创建持久化目录（保存配置、子密钥账单与 Colab OAuth2 登录态）
mkdir -p data/python_keyring_cfg data/python_keyring_data data/colab_cli

docker compose up -d
```

> 如需基于本地源码自行构建镜像，可执行 `docker compose up -d --build`。

#### 2. 完成 Google Colab CLI 首次授权

在容器内运行授权命令，按终端提示在浏览器打开链接并粘贴授权码即可：

```bash
docker exec -it qwen4-colab-controller colab usage
```

> 若本地电脑已有浏览器并登录过 `colab-cli`，也可在本地运行 `bash deploy/export_colab_auth.sh` 打包登录态并上传到服务器解压，免浏览器完成迁移。详见 [DEPLOY.md](./DEPLOY.md)。

#### 3. 登录 Web 控制台

- 浏览器访问 `http://<你的服务器IP>:8790`
- 查看首次启动生成的管理员密码（若已在 `.env` 中预设 `QWEN4_ADMIN_PASSWORD` 则使用预设密码）：
  ```bash
  cat ./data/admin_initial_password.txt
  ```

---

### 方式二：源码部署（Linux / macOS）

需要 **Python 3.11+** 与 `uv`（或 `pip`）。

#### A. Linux 服务器一键安装为 `systemd` 常驻服务

```bash
git clone https://github.com/Xiaobin2333/qwen4-colab-controller.git /opt/qwen4-colab-controller
cd /opt/qwen4-colab-controller
sudo bash deploy/install.sh
```

安装完成后按终端提示执行一次 Colab 授权并查看管理员初始密码：

```bash
/root/.local/bin/colab usage
cat /opt/qwen4-colab-controller/data/admin_initial_password.txt
```

#### B. 手动运行（开发 / macOS / 自定义环境）

```bash
git clone https://github.com/Xiaobin2333/qwen4-colab-controller.git
cd qwen4-colab-controller

# 1. 安装 google-colab-cli（含无头明文 keyring 与 SOCKS 代理支持）
uv tool install --with keyrings.alt --with pysocks google-colab-cli

# 2. 创建项目虚拟环境并安装依赖
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"

# 3. 完成 Colab CLI 授权后启动服务
colab usage
./run.sh
```

---

## 环境变量与目录说明

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `HOST` | `0.0.0.0` | Uvicorn 服务监听地址 |
| `PORT` | `8790` | 控制台与 OpenAI 网关端口 |
| `BIND_HOST` | `0.0.0.0` | Docker Compose 宿主机端口绑定地址（搭配反代建议改为 `127.0.0.1`） |
| `QWEN4_DATA_DIR` | `./data` (容器内 `/app/data`) | 配置、审计日志、子密钥账单与管理员密码持久化目录 |
| `QWEN4_ADMIN_PASSWORD` | 空（自动随机生成） | 首次初始化管理员密码（至少 10 位字符） |
| `HF_TOKEN` | 空 | 可选，HuggingFace Access Token（也可在控制台保存） |
| `HTTP_PROXY` / `HTTPS_PROXY` | 空 | 可选，为容器内 `colab` CLI 指定 HTTP / SOCKS5 代理 |
| `SSL_CERTFILE` / `SSL_KEYFILE` | 空 | 可选，直接启用 Uvicorn 本地 HTTPS 证书路径 |

---

## 公网 HTTPS 反向代理建议

生产环境公网访问请配置 Nginx / OpenResty / Caddy 反向代理以启用 HTTPS，本仓库已内置配置模板：
- **Nginx / OpenResty**：[deploy/nginx-openresty.conf](./deploy/nginx-openresty.conf)
- **Caddy（自动 HTTPS）**：[deploy/Caddyfile](./deploy/Caddyfile)

关键注意点：
1. 务必关闭代理缓冲（Nginx `proxy_buffering off;` / Caddy `flush_interval -1`），保证 SSE 流式输出逐 Token 实时返回；
2. 将 `proxy_read_timeout` 设为 `600s` 以上，以兼容超长上下文 Prefill 与按需冷启动唤醒耗时；
3. 在 `.env` 中将 `BIND_HOST=127.0.0.1` 仅允许本机反代访问，并在 Web 控制台开启 **「信任本地反代头 (XFF/HTTPS)」**。

---

## 多协议 API 接入示例

- **OpenAI / Responses Base URL**：`https://your-domain.example.com/v1`
- **Anthropic (Claude Code) Base URL**：`https://your-domain.example.com`（不带 `/v1`；即使误加 `/v1` 导致发出 `/v1/v1/messages`，网关也会自动容错归一化）
- **API Key**：在 Web 控制台「多协议 API 接入」查看主密钥或创建独立配额的子密钥
- **Model ID**：默认 `qwen4-35b-a3b-abliterated`（若开启了别名重写，客户端任意模型名均会自动映射至当前实例）

### 1. Claude Code / Anthropic SDK (`Messages API`)

```bash
export ANTHROPIC_BASE_URL="https://your-domain.example.com"
export ANTHROPIC_AUTH_TOKEN="sk-your-gateway-key"
export ANTHROPIC_MODEL="qwen4-35b-a3b-abliterated"
claude
```

```bash
curl https://your-domain.example.com/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: sk-your-gateway-key" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "qwen4-35b-a3b-abliterated",
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

### 2. Codex CLI / OpenAI Responses SDK (`Responses API`)

```bash
export OPENAI_BASE_URL="https://your-domain.example.com/v1"
export OPENAI_API_KEY="sk-your-gateway-key"
```

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://your-domain.example.com/v1",
    api_key="sk-your-gateway-key",
)

resp = client.responses.create(
    model="qwen4-35b-a3b-abliterated",
    instructions="Answer concisely.",
    input="Explain prefix caching briefly.",
)
print(resp.output_text)
```

### 3. Cursor / Chatbox / 标准 OpenAI SDK (`Chat Completions API`)

```bash
curl https://your-domain.example.com/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-your-gateway-key" \
  -d '{
    "model": "qwen4-35b-a3b-abliterated",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://your-domain.example.com/v1",
    api_key="sk-your-gateway-key",
)

resp = client.chat.completions.create(
    model="qwen4-35b-a3b-abliterated",
    messages=[{"role": "user", "content": "Explain prefix caching briefly."}],
)
print(resp.choices[0].message.content)
```

---

## 开发测试

```bash
.venv/bin/pytest -v -W default
node --check static/app.js
```

## 开源许可

本项目基于 [MIT License](./LICENSE) 开源发布。
