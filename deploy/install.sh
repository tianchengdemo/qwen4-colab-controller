#!/usr/bin/env bash
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "请使用 root 权限运行: sudo bash deploy/install.sh"
  exit 1
fi

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_NAME="${SERVICE_NAME:-colab-controller}"
PORT="${PORT:-8790}"

echo "[1/5] 检查基础依赖 (python3 / curl / uv)..."
if command -v apt-get >/dev/null 2>&1; then
  apt-get update -qq
  apt-get install -y -qq python3 python3-venv curl ca-certificates
elif command -v dnf >/dev/null 2>&1; then
  dnf install -y -q python3 curl ca-certificates
elif command -v yum >/dev/null 2>&1; then
  yum install -y -q python3 curl ca-certificates
fi

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="/root/.local/bin:/usr/local/bin:$PATH"

echo "[2/5] 安装 google-colab-cli 与 keyrings.alt / pysocks..."
uv tool install --force --with keyrings.alt --with pysocks google-colab-cli

mkdir -p /root/.config/python_keyring /root/.local/share/python_keyring
chmod 700 /root/.local/share/python_keyring
cat > /root/.config/python_keyring/keyringrc.cfg <<'EOF'
[backend]
default-keyring=keyrings.alt.file.PlaintextKeyring
EOF
chmod 600 /root/.config/python_keyring/keyringrc.cfg

echo "[3/5] 初始化项目虚拟环境与依赖..."
cd "$APP_DIR"
if [[ ! -d .venv ]]; then
  uv venv .venv --python 3.12 || uv venv .venv
fi
uv pip install --python .venv/bin/python -e .
chmod +x "$APP_DIR/run.sh"

echo "[4/5] 写入并启动 systemd 服务 (${SERVICE_NAME}.service)..."
cat > "/etc/systemd/system/${SERVICE_NAME}.service" <<EOF
[Unit]
Description=Colab Controller & OpenAI Proxy
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=root
Group=root
WorkingDirectory=${APP_DIR}
Environment=HOME=/root
Environment=PATH=/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
Environment=HOST=0.0.0.0
Environment=PORT=${PORT}
EnvironmentFile=-/etc/default/${SERVICE_NAME}
ExecStart=${APP_DIR}/run.sh
Restart=always
RestartSec=5
TimeoutStopSec=15
UMask=0077
NoNewPrivileges=true
ProtectSystem=full
PrivateTmp=true
LimitNOFILE=65535

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now "${SERVICE_NAME}.service"
sleep 3

echo "[5/5] 安装完成！"
systemctl status "${SERVICE_NAME}.service" --no-pager -n 6 || true
echo ""
echo "------------------------------------------------------------"
echo "Web 控制台地址: http://<你的服务器IP>:${PORT}"
if [[ -f "${APP_DIR}/data/admin_initial_password.txt" ]]; then
  echo "初始管理员密码: $(cat "${APP_DIR}/data/admin_initial_password.txt")"
fi
echo "如未从本机迁移登录态，请执行以下命令完成一次 Google Colab 授权："
echo "  /root/.local/bin/colab usage"
echo "------------------------------------------------------------"
