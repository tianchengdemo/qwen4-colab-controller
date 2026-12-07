# 生产环境部署与迁移指南

> **为什么推荐部署在海外（尤其美国西海岸/东海岸）VPS？**
> Google Colab 会依据发起请求服务器的出口 IP 所在地域分配算力池。将本控制器部署在美国节点后，无需代理即可直连北美大容量 GPU 池，高峰期申请 `G4 (96GB)`、`H100 (80GB)`、`A100` 的成功率显著高于亚太节点；若部署在非美区节点，也可在控制台的 **「Colab CLI 代理」** 配置美国 HTTP/SOCKS5 代理。

---

## 方式一：Docker Compose 容器部署（推荐）

默认使用 GitHub Actions 自动构建发布的 GHCR 镜像，无需本地安装 Python 环境：

```bash
git clone https://github.com/Xiaobin2333/qwen4-colab-controller.git
cd qwen4-colab-controller
cp .env.example .env
mkdir -p data/python_keyring_cfg data/python_keyring_data data/colab_cli
docker compose up -d
```

如需基于本地源码自行构建镜像：
```bash
docker compose up -d --build
```

完成 Google Colab OAuth2 首次授权（在容器内运行）：
```bash
docker exec -it qwen4-colab-controller colab usage
```

查看首次启动自动生成的管理员密码：
```bash
cat ./data/admin_initial_password.txt
```

---

## 方式二：Linux 裸机一键安装（systemd 常驻）

1. 克隆项目至目标目录（例如 `/opt/qwen4-colab-controller`）：
   ```bash
   git clone https://github.com/Xiaobin2333/qwen4-colab-controller.git /opt/qwen4-colab-controller
   cd /opt/qwen4-colab-controller
   sudo bash deploy/install.sh
   ```
   脚本会自动安装 `uv`、`google-colab-cli`（含 `keyrings.alt` 和 `pysocks`）、配置无头 `PlaintextKeyring`、安装项目依赖并注册开机自启的 `colab-controller.service`。
2. 如需免浏览器重新登录，可参考下方「免浏览器迁移 Colab 登录态」。

---

## 免浏览器迁移 Colab 登录态

在本地有浏览器或已登录的机器上执行打包脚本（生成的包权限为 `0600`，含 Google OAuth Refresh Token，请妥善保管）：

```bash
bash deploy/export_colab_auth.sh
```

把生成的 `colab-auth-bundle.tar.gz` 通过 `scp` 传到新服务器并恢复：

```bash
# 1) 裸机部署恢复：
tar -xzf colab-auth-bundle.tar.gz -C /root
chmod 600 /root/.config/python_keyring/keyringrc.cfg /root/.local/share/python_keyring/keyring_pass.cfg
/root/.local/bin/colab whoami

# 2) Docker Compose 部署恢复：
mkdir -p ./data/python_keyring_cfg ./data/python_keyring_data
tar -xzf colab-auth-bundle.tar.gz -C ./data
mv ./data/.config/python_keyring/* ./data/python_keyring_cfg/
mv ./data/.local/share/python_keyring/* ./data/python_keyring_data/
rm -rf ./data/.config ./data/.local
docker compose restart
```

---

## 公网 HTTPS 域名接入（Nginx / OpenResty / Caddy）

1. 如果服务只通过本机反向代理暴露给公网：
   - **Docker 部署**：在 `.env` 中设置 `BIND_HOST=127.0.0.1` 后执行 `docker compose up -d`。
   - **裸机 systemd 部署**：编辑 `/etc/systemd/system/colab-controller.service` 将 `HOST=0.0.0.0` 改为 `HOST=127.0.0.1`，执行 `systemctl daemon-reload && systemctl restart colab-controller`。
2. 参考仓库自带模板配置 HTTPS 反代：
   - **Nginx / OpenResty**：使用 [nginx-openresty.conf](deploy/nginx-openresty.conf)（关键配置：`proxy_buffering off;`、`proxy_read_timeout 600s;`、`X-Forwarded-Proto https;`）。
   - **Caddy（自动申请 TLS 证书）**：使用 [Caddyfile](deploy/Caddyfile)（内置 `flush_interval -1` 零缓冲流式转发）。
3. 登录 Web 控制台 -> 勾选 **「信任本地反代头 (XFF/HTTPS)」** -> 点击 **「保存配置」**，系统即可精确识别访客真实 IP 进行防爆破限流，并为会话 Cookie 自动附加 `Secure` 属性。
