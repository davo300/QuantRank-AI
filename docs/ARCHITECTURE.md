# Architecture

Phase 5 implements historical replay in `quantrank_ai.backtest`. It consumes dated held-out ranking outputs and calls the portfolio optimizer at scheduled decisions. Phase 6 adds the local FastAPI transport in `quantrank_ai.api`, backed by validated snapshot and ranking artifacts. Phase 7 adds a local research assistant in `quantrank_ai.assistant`. Its planner calls validated research tools and the reporting layer publishes deterministic evidence. Phase 8 adds normalized financial news, FinBERT scores, and point-in-time entity mapping in `quantrank_ai.news`. Phase 9 computes SHAP explanations during ranking fits and serves them through the research API and assistant. Phase 10 adds a React and TypeScript dashboard. Its built files can be served by the same FastAPI process, with Docker Compose providing a local deployment. Discovery interfaces describe planned work.

| Component | Responsibility | Output contract |
| --- | --- | --- |
| Ingestion and storage | Adapt provider feeds, validate and deduplicate OHLCV, track revisions, and persist normalized records in PostgreSQL | Versioned observations and immutable export snapshots with provenance |
| Features | Verify snapshot integrity, select visible revisions, and align trailing features and risk to benchmark sessions | Panel keyed by asset, session, and decision time, with snapshot checksum, normalized features, coverage, and aligned risk |
| Labels | Construct forward targets separately from feature computation | Dated outcomes with explicit label intervals |
| Recommendation | Build user profiles from preferences, watchlists, and eligible history. Retrieve and rerank assets for research discovery | Candidate asset IDs, preference relevance scores, reasons, and profile/model provenance |
| Quantitative ranking | Fit momentum baselines and supervised models using financial factors and optional time-aligned NLP features | Dated ranking scores, optional return forecasts with explicit horizon and units, and model metadata |
| Portfolio construction | Compute weights for an explicit universe using equal weight or constrained CVXPY optimization | Target weights, estimated risk, turnover, feasibility status, and solver diagnostics |
| Backtesting | Simulate rebalances, execution, costs, cash, and mark-to-market accounting | Positions, fills, turnover, return series, benchmarks, and metrics |
| NLP and explainability | Aggregate available news and explain fitted model outputs | Timestamped sentiment features and explanations tied to model and input versions |
| API, dashboard, and assistant | Expose validated research operations and display attributable results | Typed requests, structured results, artifact references, and explicit failures |

## Recommendation pipeline

1. **Content baseline.** Build versioned asset feature vectors from point-in-time financial attributes and descriptors. Apply a documented scaling and missing-value policy. Build a user profile from declared interests and an aggregate of eligible watchlist vectors. Use exact cosine similarity as the reference and compare dot-product scoring with a documented normalization policy. Define zero-vector handling and stable tie-breaking.
2. **Candidate retrieval.** Move versioned asset vectors into PostgreSQL with pgvector. Scope retrieval to the eligible catalog and pin the snapshot, encoder version, dimension, and distance metric. Benchmark exact retrieval first. Evaluate HNSW against exact neighbors under representative catalog sizes, filters, and query loads before adopting it.
3. **Representation learning.** Train neural asset embeddings from available asset content. Add user embeddings from preferences, watchlists, and consented interaction history available at request time. Compare a PyTorch two-tower model with separate user and asset encoders that project into a shared space. Use dot product or cosine similarity to retrieve candidates and precompute asset embeddings for each compatible model version.
4. **Collaborative and hybrid models.** Evaluate matrix factorization and collaborative filtering when authorized interactions have sufficient user and item support. Use content and collaborative candidates in a hybrid system and evaluate a learning-to-rank reranker trained on recommendation relevance. Preserve retrieval and reranking scores for analysis.
5. **Cold start.** For new users, use explicit preferences or a diversified default over the eligible catalog. For new assets, use their available content. Apply metadata fallbacks when feature vectors are incomplete and report cold-start outcomes separately.

Keep user preferences and interaction records access-controlled under pseudonymous IDs. Track event type, event and availability timestamps, and impressions where possible. Define consent, retention, and deletion behavior for source data and derived user profiles before collecting interactions. Keep raw user events out of shared research logs and artifacts.

## Interfaces between recommendation and financial research

A recommendation result carries a preference score and can supply explicit asset IDs for further research. Quantitative ranking independently produces a dated relative-performance score or an explicitly typed return forecast. Portfolio optimization consumes a declared universe and point-in-time risk estimates, plus horizon-compatible expected returns for objectives that require them. Backtests use a recorded universe selection rule and simulate execution and costs. The assistant exposes separate discovery, ranking, allocation, and backtest operations and labels results by their objective and provenance.

## Data and execution boundaries

Store stable instrument identifiers, venue/session, event time, source availability time, and ingestion time. Normalize timestamps to UTC while retaining exchange calendar semantics. Preserve source revisions and corporate-action policy in the data lineage. Use as-of joins when reliable availability times are present. A snapshot manifest should record the source and coverage, schema and adjustment policy, cutoff, and content checksum.

Research runs consume explicit snapshots and configurations. Feature generation excludes future observations, training consumes separately constructed labels, and portfolio construction consumes dated scores or forecasts together with risk estimates available at the rebalance. Simulation applies targets at the next eligible execution event and manages holdings and costs independently of model fitting.

Keep computation callable through Python interfaces. Future FastAPI endpoints and assistant tools should share those interfaces and validate inputs at the boundary. The assistant should enforce limits on universe, history, and runtime, and associate numerical statements with tool results and run IDs. Structured logs should carry dataset, experiment, or request identifiers when available.

The Phase 1 schema and CSV adapter use Psycopg and run through a local CLI. The snapshot carries visible revisions in deterministic order so downstream consumers can select the latest applicable revision per session at each research decision time. See the [data guide](DATA.md) for the current contracts and limits.
