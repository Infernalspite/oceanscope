# The whole platform in one image: the viewer is built with Node, then served by the Python service.
# Build from the repository root:  docker compose --env-file .env -f deploy/docker-compose.yml build app
FROM node:24-slim AS web
WORKDIR /web
COPY web/package*.json ./
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUTF8=1 PIP_NO_CACHE_DIR=1
# libgomp is needed by LightGBM and scikit-learn
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements.lock ./
# same versions as the tested environment, without the Windows-only and graphics-card packages
RUN grep -viE '^(--|torch==|torchvision|pywin32|nvidia-|cuda-)' requirements.lock > /tmp/constraints.txt \
    && pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt -c /tmp/constraints.txt
COPY pyproject.toml ./
COPY src/ src/
COPY scripts/ scripts/
COPY configs/ configs/
RUN pip install -e . --no-deps && useradd --create-home --uid 1000 oceanscope && mkdir -p data reports \
    && chown -R oceanscope data reports
COPY --from=web /web/dist web/dist
USER oceanscope
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/meta', timeout=8)"
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
