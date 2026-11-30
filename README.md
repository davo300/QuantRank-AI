# QuantRank AI

QuantRank AI is an independent MSc computer science portfolio project for quantitative equity research and historical portfolio simulation. It will combine timestamp-aware financial data, cross-sectional asset ranking, constrained portfolio construction, and reproducible backtests. Later phases will expose those capabilities through an API, a dashboard, and an AI research assistant that uses deterministic tools for numerical work. The platform is for research and historical simulation only.

## Current status

Phase 0 provides an installable Python package, two packaging smoke tests, Ruff checks, a GitHub Actions workflow, and design documentation. Market data, features, trained models, portfolio optimization, backtesting, and application interfaces are planned. No financial experiments have been run.

## Architecture and research

The planned research flow takes versioned market data through point-in-time features, ranking models, portfolio construction, and historical simulation. The first comparisons will test momentum against learned rankings and equal weighting against constrained allocations under shared execution assumptions. Later experiments will evaluate sentiment, model explanations, and research tool orchestration.

- [Architecture](docs/ARCHITECTURE.md) describes the planned modules and data contracts.
- [Roadmap](docs/ROADMAP.md) lists milestones, dependencies, and acceptance criteria.
- [Research protocol](docs/RESEARCH.md) defines hypotheses, evaluation, and simulation assumptions.
- [Decision record](docs/DECISIONS.md) records design choices and their rationale.
- [Agent instructions](AGENTS.md) covers contribution and verification practices.

Python source lives in `src/quantrank_ai/`. Tests live in `tests/`, and CI lives in `.github/workflows/`.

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

On Windows, use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell. Use `python -m ruff format .` to apply formatting. CI uses a regular install to check package discovery and metadata. Phase 0 requires no environment variables or external services at runtime.
