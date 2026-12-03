# Roadmap

Phase 10 delivers the local research dashboard and container package. The recommendation milestones remain open, alongside validation on licensed market and news data. Discovery serving depends on R2. The recommendation milestones run alongside the original quantitative research roadmap once shared data and features are available.

## Shared platform and quantitative research

| Phase | Deliverables | Dependencies | Acceptance criteria |
| --- | --- | --- | --- |
| 0. Foundation | Source layout, documentation, packaging, smoke tests, Ruff, CI | Python 3.12+ | Clean install imports the package, tests and Ruff pass, and the CI workflow defines the same checks |
| 1. Data | Normalized daily OHLCV CSV adapter, validated incremental imports, PostgreSQL schema, and snapshot export | Phase 0, usable source and PostgreSQL | Repeated ingestion is idempotent, declared bad records are handled, and a fixture produces a verifiable snapshot |
| 2. Features | Returns, momentum, volatility, moving averages, relative strength, volume, beta, covariance, liquidity, normalization, and exploratory analysis | Phase 1 | Hand-calculated examples agree and adding future rows leaves earlier features unchanged |
| 3. Quantitative ranking | Momentum, regularized regression, tree ensembles, and learning-to-rank experiments | Phase 2 | Reproducible chronological runs report per-date rank metrics and applicable forecast errors on common folds |
| 4. Allocation | Equal weight, minimum variance, mean-variance, covariance shrinkage, exposure and turnover controls | Phases 2–3 | Formulations and units are documented, feasible solutions satisfy constraints within tolerance, and infeasible cases surface solver status |
| 5. Simulation | Walk-forward replay, scheduled rebalances, transaction costs, slippage, and benchmarks | Phases 1–4 | Hand-checked fixtures verify execution timing, holdings, fees, turnover, and metrics. Held-out comparisons report limitations |
| 6. Serving | FastAPI research endpoints and model/artifact loading | Phase 5 and R2 for discovery endpoints | Integration tests cover typed responses, invalid requests, and missing or incompatible artifacts |
| 7. Assistant | Separate discovery and financial research tools, structured reports, execution budgets, logs, and evaluation | Phase 6 | Evaluation measures tool selection, numerical grounding, and handling of timeouts or missing data |
| 8. NLP | News ingestion, entity mapping, FinBERT sentiment, and feature fusion | Phases 1–3 and 5 | Availability-time tests pass and a matched-fold ablation reports sentiment's incremental effect |
| 9. Explainability | SHAP analysis, global importance, and asset-level explanations | Phase 3, Phase 7 for assistant integration | Outputs trace to exact model and feature versions and pass model-appropriate explanation checks |
| 10. Application | React and TypeScript dashboard, interactive reports, Docker deployment, and operating docs | Phase 6 and relevant research endpoints from Phases 7–9 | Containerized smoke test covers a complete research workflow and the interface displays traceable results |

## Recommendation milestones

| Milestone | Deliverables | Dependencies | Acceptance criteria |
| --- | --- | --- | --- |
| R1. Content baseline | Point-in-time asset vectors, watchlist and preference profiles, exact cosine and dot-product scoring, cold-start defaults | Phase 2 and eligible asset metadata | Deterministic fixtures cover scoring, missing values, new users and assets, and stable ties. Evaluation distinguishes authored judgments from observed interactions |
| R2. Vector retrieval | Versioned vectors and exact candidate queries in PostgreSQL with pgvector. Evaluate HNSW as an optional index | R1 and Phase 1 | Exact database queries match the reference on filtered fixtures. An HNSW decision records recall against exact retrieval, latency percentiles, and index costs under representative workloads |
| R3. Learned representations | Neural asset embeddings, profile embeddings from watchlists and preferences, and PyTorch two-tower training using authorized interaction history when available | R1–R2, suitable content and sufficient interactions for interaction-supervised training | Asset and query embeddings are version-compatible. Compare with R1 on shared temporal splits and cold-start cohorts when genuine relevance data is available |
| R4. Collaborative and hybrid models | Matrix factorization, collaborative filtering, candidate blending, and relevance learning-to-rank | R1–R3 and sufficient authorized interaction coverage for collaborative training and held-out evaluation | Compare content-only, collaborative, and hybrid approaches on the same eligible catalog. Report relevance, diversity, catalog coverage, and retrieval latency with dataset limitations |

Review user and item support, sparsity, event quality, exposure logging, and holdout coverage before advancing interaction-dependent work. Keep content discovery available if the interaction data gate remains unmet.

Deep reinforcement learning and market regime detection are optional future research extensions. Pursue either after establishing reproducible baselines and an evaluation protocol.
