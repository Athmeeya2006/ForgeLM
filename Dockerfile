# ForgeLM Privacy Firewall: one container, two processes (C++ engine + proxy).
#
#   docker build -t forgelm/firewall .
#   docker run --rm -p 8080:8080 forgelm/firewall
#
# Weights: if weights/model.bin + weights/tokenizer.bin exist in the build
# context they are baked in and the SLM tier runs; otherwise the image starts
# in regex + secrets mode (still useful, documented in /health as engine:down).
# Mount your own at runtime with -v $PWD/weights:/app/weights:ro.

# ---------------------------------------------------------------- engine ---
FROM debian:bookworm-slim AS engine
ARG TARGETARCH
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ cmake make libgomp1 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY engine ./engine
RUN ARCH=$([ "$TARGETARCH" = "arm64" ] && echo armv8-a || echo x86-64-v3) \
 && cmake -B build -DCMAKE_BUILD_TYPE=Release -DFORGE_ARCH=$ARCH >/dev/null \
 && cmake --build build -j4 --target server \
 && strip build/server

# --------------------------------------------------------------- runtime ---
FROM python:3.12-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 libmagic1 curl \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 forge
WORKDIR /app
COPY requirements-firewall.txt ./
RUN pip install --no-cache-dir -r requirements-firewall.txt
COPY --from=engine /src/build/server /usr/local/bin/forge-engine
COPY configs/slm.yaml ./configs/slm.yaml
COPY train/tokenizer.py ./train/
COPY proxy ./proxy
COPY policies ./policies
# weights are optional. A COPY whose only source is an unmatched glob fails,
# so slm.yaml rides along as an always-present source (harmless extra file).
COPY configs/slm.yaml weights* ./weights/
RUN rm -rf proxy/tests && mkdir -p /data && chown forge /data \
 && printf '#!/bin/sh\nexec python -m proxy.cli "$@"\n' > /usr/local/bin/forge-redact \
 && printf '#!/bin/sh\nexec python -m proxy.serve "$@"\n' > /usr/local/bin/forge-firewall \
 && chmod +x /usr/local/bin/forge-redact /usr/local/bin/forge-firewall

ENV PYTHONPATH=/app \
    OMP_NUM_THREADS=4 \
    PYTHONDONTWRITEBYTECODE=1 \
    FIREWALL_HOST=0.0.0.0 \
    FIREWALL_PORT=8080 \
    FORGE_ENGINE_BIN=/usr/local/bin/forge-engine \
    FIREWALL_AUDIT_LOG=/data/audit.jsonl \
    PYTHONUNBUFFERED=1
USER forge
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["python", "-m", "proxy.serve"]
