FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/Xiaobin2333/qwen4-colab-controller" \
      org.opencontainers.image.description="Automated Google Colab GPU LLM Controller & OpenAI-Compatible Reverse Proxy" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Shanghai \
    HOME=/root \
    PATH="/root/.local/bin:/usr/local/bin:$PATH" \
    HOST=0.0.0.0 \
    PORT=8790 \
    QWEN4_DATA_DIR=/app/data

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
      curl ca-certificates bash tzdata \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv \
    && uv tool install --force --with keyrings.alt --with pysocks google-colab-cli \
    && mkdir -p /root/.config/python_keyring /root/.local/share/python_keyring /root/.config/colab-cli /app/data \
    && printf "[backend]\ndefault-keyring=keyrings.alt.file.PlaintextKeyring\n" > /root/.config/python_keyring/keyringrc.cfg \
    && chmod 600 /root/.config/python_keyring/keyringrc.cfg

COPY pyproject.toml README.md ./
COPY app ./app
COPY static ./static
COPY run.sh ./run.sh
RUN uv venv /app/.venv \
    && uv pip install --python /app/.venv/bin/python . \
    && chmod +x /app/run.sh

EXPOSE 8790

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8790/health >/dev/null || exit 1

CMD ["/app/run.sh"]
