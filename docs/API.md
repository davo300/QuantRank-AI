# Local research API

Phase 6 serves versioned research endpoints through FastAPI. The server reads operator-managed JSON artifacts and uses the same feature, allocation, and backtest functions as the command-line tools. Ranking responses serve dated outputs from trained research runs. Training and artifact publication happen through the CLI.

## Run locally

Install the package with `python -m pip install -e ".[dev]"`. Use the [ranking workflow](RANKING.md) to produce a snapshot and matching ranking report. To exercise mean-variance, set the ranking horizon to one session before generating the ranking report.

```sh
mkdir -p artifacts/api/snapshots artifacts/api/rankings
cp artifacts/ranking-demo/snapshot.json artifacts/api/snapshots/demo.json
cp artifacts/ranking-demo/report.json artifacts/api/rankings/demo.json
export QUANTRANK_ARTIFACT_ROOT=artifacts/api
python -m uvicorn quantrank_ai.api.app:app --host 127.0.0.1 --port 8000
```

Open the interactive schema at `http://127.0.0.1:8000/docs`. The liveness endpoint is `GET /health`. PostgreSQL is used when generating snapshots. Serving the exported artifacts is file-based.

| Endpoint | Inputs and output |
| --- | --- |
| `POST /v1/features` | Snapshot ID, decision timestamp, session, venue, benchmark, instrument IDs, and optional windows or clock. Returns a Phase 2 panel and aligned risk estimates. |
| `POST /v1/rankings` | Snapshot ID, ranking artifact ID, model, decision timestamp, and optional fold. Returns rank scores, optional return forecasts, fit cutoff, horizon, and provenance. |
| `POST /v1/explanations` | Ranking request plus instrument. Returns an attribution report when the artifact contains that dated row. |
| `POST /v1/allocations` | Feature request plus optional method, constraints, previous weights, or a ranking forecast reference. Returns solver status, weights when feasible, and risk diagnostics. Mean-variance needs a matching one-session forecast. |
| `POST /v1/backtests` | Snapshot and ranking IDs, model, start and end dates, and optional execution and allocation settings. Returns held-out replay results, daily NAV, orders, and benchmark metrics. |

```sh
curl -sS http://127.0.0.1:8000/v1/rankings \
  -H 'Content-Type: application/json' \
  -d '{"snapshot_id":"demo","ranking_id":"demo","model":"ridge","decision_at":"2024-02-07T22:00:00Z"}'
```

The API matches ranking artifacts to the exact snapshot hash. The ranking response returns the selected date's model outputs without the forward labels. A score-only model can select securities for replay or minimum variance. Mean-variance needs an explicit return forecast from a compatible model.

Request validation errors use HTTP 422. Missing artifacts, dates, or models use 404. Malformed snapshots and incompatible ranking provenance use 409. A valid allocation request can return an infeasible result with HTTP 200 and null weights. Artifact identifiers are bounded names, and each JSON file is limited to 16 MiB. Feature requests support up to 100 instruments, and replay requests support up to 252 sessions and 100 scored instruments per signal.

The server is intended for trusted local use with operator-managed files and a loopback bind. Authentication, public deployment, and personalized discovery are later milestones. Request and response schemas are documented in the generated OpenAPI specification. [FastAPI response models](https://fastapi.tiangolo.com/tutorial/response-model/)
