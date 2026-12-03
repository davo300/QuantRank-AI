# Research dashboard and local deployment

The React and TypeScript dashboard uses the same versioned API as the research assistant. It supports a strategy-versus-benchmark equity curve, dated model rankings and rank comparison, SHAP drill-downs, portfolio weights, and held-out execution history. Run settings select the artifacts, decision, model, replay window, and transaction assumptions. Reports show snapshot and ranking hashes for traceability.

## Docker Compose

Install the Python package with the explanation extra and stage the synthetic demonstration. The generator requires no vendor credentials or PostgreSQL and refuses to overwrite existing demo artifacts.

```sh
python -m pip install -e ".[dev,explain]"
python examples/dashboard_demo.py artifacts/api
docker compose up --build --wait
python scripts/smoke_dashboard.py http://127.0.0.1:8000
```

Open `http://127.0.0.1:8000`. The default research context matches the generated synthetic dataset. Stop the local stack with `docker compose down`.

The container serves the built dashboard and FastAPI on one origin. Compose binds the host port to loopback, mounts artifacts read-only, and runs the API as an unprivileged user. The default runtime needs only saved snapshots and ranking reports. Training, ingestion, and optional NLP scoring run separately. Use `QUANTRANK_PORT` for another host port and `QUANTRANK_ARTIFACT_ROOT` for another artifact directory. Files need to be readable by the container user. See the [API guide](API.md) for artifact layout.

### Optional local assistant

The dashboard detects whether a local model is configured. For native serving, use the existing Ollama setup and export `QUANTRANK_OLLAMA_MODEL` before starting FastAPI. For Compose, the optional `assistant` profile runs a local Ollama sidecar in the API container's network namespace so the loopback-only model connection works. Choose a tool-capable local model.

```sh
export QUANTRANK_OLLAMA_MODEL='YOUR_TOOL_CAPABLE_MODEL'
docker compose --profile assistant up --build -d
docker compose --profile assistant exec ollama ollama pull "$QUANTRANK_OLLAMA_MODEL"
```

Stop this profile with `docker compose --profile assistant down`. The profile keeps downloaded model weights in a local named volume. Await the model pull before using the Assistant tab. The main dashboard works independently of the model. [Assistant guide](ASSISTANT.md)

## Native development

From the project root, stage the artifacts as above, then start Uvicorn and Vite in separate terminals.

```sh
python -m uvicorn quantrank_ai.api.app:app --host 127.0.0.1 --port 8000
npm ci --prefix dashboard
npm run dev --prefix dashboard
```

Vite proxies local API requests to port 8000. For a native production build, run `npm run build --prefix dashboard` and set `QUANTRANK_DASHBOARD_ROOT=dashboard/dist` before starting Uvicorn. Use Node 22 for builds. CI checks the TypeScript build and starts the Compose app with synthetic artifacts to test loaded assets, dated scores and SHAP, aligned risk, portfolio construction, and replay.

## Research and operating boundaries

The dashboard reads served research artifacts. Personalized discovery still depends on the separate recommendation milestones. The local service does not provide authentication or public hosting. Synthetic demo figures illustrate the interface and accounting. For studies using market data, stage licensed artifacts and keep the verification and interpretation requirements in the [research protocol](RESEARCH.md).
