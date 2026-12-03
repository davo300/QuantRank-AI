# QuantRank AI

QuantRank AI is an independent MSc computer science portfolio project for quantitative equity research and historical portfolio simulation. It will combine personalized asset discovery, quantitative asset ranking, constrained portfolio construction, and reproducible backtests using timestamp-aware financial data. The research API exposes the quantitative workflows. A local AI research assistant calls deterministic tools for numerical work. A local dashboard presents traceable ranking, allocation, and backtest results. The platform is for research and historical simulation only.

## Current status

Phase 10 adds the React and TypeScript dashboard and a local Docker Compose package for the quantitative research workflows. The local tool-calling assistant serves the quantitative workflows through the FastAPI research service. `quantrank-data` imports daily OHLCV CSV files into PostgreSQL and exports snapshots. `quantrank-features` generates point-in-time features and aligned risk estimates. `quantrank-rank` compares momentum, return regressors, and a pairwise ranker. `quantrank-allocate` constructs portfolio targets from dated covariance and optional explicit return forecasts. `quantrank-backtest` simulates next-close fills and holdings drift. Verification uses synthetic data. Personalized recommendations remain planned.

## Architecture and research

- **Personalized discovery** starts with content-based similarity between a user's research interests and financial asset feature vectors. Learned embeddings, collaborative filtering, and hybrid reranking follow as data and evaluation support them.
- **Quantitative ranking** estimates relative future performance from point-in-time financial factors and optional financial NLP features. Experiments compare learned models with momentum.
- **Portfolio research** compares allocation rules and historical execution under common risk and cost assumptions. Mean-variance allocation requires an explicit expected return estimate. Preference scores describe research relevance.
- **Research assistant** calls validated tools for discovery, quantitative analysis, and simulation, with provenance attached to numerical outputs.

- [Architecture](docs/ARCHITECTURE.md) describes the planned modules and data contracts.
- [Feature guide](docs/FEATURES.md) describes calculations, timing assumptions, and the reproducible exploratory example.
- [Ranking experiments](docs/RANKING.md) describes the experiment command, label timing, and metrics.
- [Portfolio allocation](docs/ALLOCATION.md) describes the solver, constraints, and comparison command.
- [Historical replay](docs/BACKTEST.md) describes execution timing, cost accounting, and benchmark metrics.
- [Research API](docs/API.md) covers local serving, artifact setup, and endpoint contracts.
- [Research assistant](docs/ASSISTANT.md) covers the local model, tool contracts, and grounded reporting.
- [News sentiment](docs/SENTIMENT.md) covers local FinBERT and the matched ranking ablation.
- [Explainability](docs/EXPLAINABILITY.md) covers SHAP, feature importance, and dated retrieval.
- [Dashboard and local deployment](docs/DASHBOARD.md) covers setup, synthetic demo artifacts, and the container smoke test.
- [Roadmap](docs/ROADMAP.md) lists milestones, dependencies, and acceptance criteria.
- [Research protocol](docs/RESEARCH.md) defines hypotheses, evaluation, and simulation assumptions.
- [Decision record](docs/DECISIONS.md) records design choices and their rationale.
- [Agent instructions](AGENTS.md) covers contribution and verification practices.

Python source lives in `src/quantrank_ai/`. Tests live in `tests/`, and CI lives in `.github/workflows/`.

## Technology stack

| Area | Current and planned tools |
| --- | --- |
| Historical data | Python, PostgreSQL, and Psycopg |
| Financial features | Python standard-library statistics for Phase 2. NumPy, pandas, and SciPy are available choices for later workloads |
| Recommendation | NumPy and scikit-learn for exact content baselines, PostgreSQL with pgvector for candidate retrieval, PyTorch for learned embeddings and two-tower models, and HNSW when benchmarks justify it |
| Quantitative ranking and simulation | scikit-learn and optional XGBoost for ranking, and CVXPY with CLARABEL for allocation. MLflow is planned |
| NLP and explanations | Local Hugging Face Transformers, FinBERT, and optional SHAP |
| Application | FastAPI, React, TypeScript, validated LLM tool calling, Docker, and GitHub Actions |

Setuptools, pytest, Ruff, and GitHub Actions support local development and CI. FastAPI and Pydantic support local serving, with React and TypeScript for the local dashboard.

## Local development

Use Python 3.12 or later. CI is configured for Python 3.12, 3.13, and 3.14. From the project root on macOS or Linux, run:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

On Windows, use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell. Use `python -m ruff format .` to apply formatting. CI uses a regular install to check package discovery and metadata. Database integration tests run when `QUANTRANK_TEST_DATABASE_URL` is set. See the [data guide](docs/DATA.md) for PostgreSQL setup, the CSV contract, and an import and snapshot example.
