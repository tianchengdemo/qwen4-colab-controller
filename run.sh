#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOME_DIR="${HOME:-/root}"
export HOME="$HOME_DIR"
export PATH="$HOME_DIR/.local/bin:/root/.local/bin:$PATH"

# 确保无头环境下的 PlaintextKeyring 与 Colab CLI 持久化目录就绪（兼容空卷挂载）
KEYRING_CFG_DIR="$HOME_DIR/.config/python_keyring"
KEYRING_DATA_DIR="$HOME_DIR/.local/share/python_keyring"
COLAB_CLI_DIR="$HOME_DIR/.config/colab-cli"
mkdir -p "$KEYRING_CFG_DIR" "$KEYRING_DATA_DIR" "$COLAB_CLI_DIR"
chmod 700 "$KEYRING_CFG_DIR" "$KEYRING_DATA_DIR" "$COLAB_CLI_DIR" 2>/dev/null || true

if [[ ! -f "$KEYRING_CFG_DIR/keyringrc.cfg" ]]; then
  cat > "$KEYRING_CFG_DIR/keyringrc.cfg" <<'EOF'
[backend]
default-keyring=keyrings.alt.file.PlaintextKeyring
EOF
  chmod 600 "$KEYRING_CFG_DIR/keyringrc.cfg" 2>/dev/null || true
fi

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8790}"

ARGS=(app.main:app --host "$HOST" --port "$PORT" --no-server-header)
if [[ -n "${SSL_CERTFILE:-}" && -n "${SSL_KEYFILE:-}" ]]; then
  ARGS+=(--ssl-certfile "$SSL_CERTFILE" --ssl-keyfile "$SSL_KEYFILE")
fi

if [[ -x "$DIR/.venv/bin/uvicorn" ]]; then
  exec "$DIR/.venv/bin/uvicorn" "${ARGS[@]}"
elif command -v uvicorn >/dev/null 2>&1; then
  exec uvicorn "${ARGS[@]}"
else
  echo "错误：未找到 uvicorn，请先创建虚拟环境并安装依赖（uv venv .venv && uv pip install --python .venv/bin/python -e .）。" >&2
  exit 1
fi
