FROM node:22-bookworm-slim AS dashboard
WORKDIR /build/dashboard
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/index.html dashboard/vite.config.js dashboard/tsconfig.json ./
COPY dashboard/src ./src
RUN npm run build

FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    QUANTRANK_DASHBOARD_ROOT=/opt/quantrank/dashboard \
    QUANTRANK_ARTIFACT_ROOT=/opt/quantrank/artifacts
WORKDIR /opt/quantrank
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir . \
    && mkdir -p /opt/quantrank/artifacts
COPY --from=dashboard /build/dashboard/dist ./dashboard
USER 65534:65534
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=5 CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=2).close()"]
CMD ["python", "-m", "uvicorn", "quantrank_ai.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
