#!/usr/bin/env bash
set -euo pipefail

HOME_DIR="${HOME:-/root}"
OUT_FILE="${1:-$HOME_DIR/colab-auth-bundle.tar.gz}"
STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_DIR"' EXIT

mkdir -p "$STAGE_DIR/.config/python_keyring" "$STAGE_DIR/.local/share/python_keyring"

if [[ -f "$HOME_DIR/.config/python_keyring/keyringrc.cfg" ]]; then
  cp "$HOME_DIR/.config/python_keyring/keyringrc.cfg" "$STAGE_DIR/.config/python_keyring/"
fi
if [[ -f "$HOME_DIR/.local/share/python_keyring/keyring_pass.cfg" ]]; then
  cp "$HOME_DIR/.local/share/python_keyring/keyring_pass.cfg" "$STAGE_DIR/.local/share/python_keyring/"
else
  echo "错误：未找到 $HOME_DIR/.local/share/python_keyring/keyring_pass.cfg，请先运行 colab usage 完成授权。" >&2
  exit 1
fi

umask 077
tar -czf "$OUT_FILE" -C "$STAGE_DIR" .
chmod 600 "$OUT_FILE"

echo "已打包 Colab 登录凭据（权限 0600，注意保密勿上传公开仓库）："
echo "  $OUT_FILE"
echo ""
echo "传到新服务器后，执行以下命令即可免浏览器登录恢复："
echo "  # 1) 裸机部署恢复（默认运行用户为 root）："
echo "  tar -xzf $(basename "$OUT_FILE") -C /root && chmod 600 /root/.config/python_keyring/keyringrc.cfg /root/.local/share/python_keyring/keyring_pass.cfg && /root/.local/bin/colab whoami"
echo ""
echo "  # 2) Docker Compose 部署恢复："
echo "  mkdir -p ./data/python_keyring_cfg ./data/python_keyring_data && tar -xzf $(basename "$OUT_FILE") -C ./data && \\"
echo "    mv ./data/.config/python_keyring/* ./data/python_keyring_cfg/ && \\"
echo "    mv ./data/.local/share/python_keyring/* ./data/python_keyring_data/ && \\"
echo "    rm -rf ./data/.config ./data/.local"
