# Architecture decisions

Record the context, choice, and consequences of significant changes here. Add a new entry when a decision is superseded.

## 001. Start with an installable Python package

**Accepted in Phase 0.** Use a setuptools-backed `src/` layout and require Python 3.12 or later. Testing the installed package catches discovery and metadata issues. Phase 0 has zero runtime dependencies, with pytest and Ruff in a development extra. Add libraries as their use cases arrive.

## 002. Use explicit timestamp and snapshot contracts

**Accepted for future implementation.** Use PostgreSQL for normalized historical observations and immutable, versioned snapshots as run inputs. Keep event, availability, and ingestion timestamps distinct so research can replay the information set available at a decision. Source coverage and revision semantics will determine where that guarantee is achievable.

## 003. Separate ranking, allocation, and simulation

**Accepted for future implementation.** Keep scores distinct from return forecasts, construction distinct from execution, and benchmarks subject to documented assumptions. This supports controlled comparisons across models and allocation rules while keeping each component independently testable.

## 004. Reuse research computation across interfaces

**Accepted for future implementation.** Implement validated Python research operations before exposing them through FastAPI and assistant tools. Persist run provenance and require tool results for numerical claims. Defer workflow orchestration and distributed infrastructure until a concrete requirement justifies them.

## 005. Make personalized discovery a first-class research component

**Accepted for future implementation.** Give recommendation a separate relevance objective, data contract, and evaluation protocol. Users can pass discovered asset IDs to quantitative analysis. Portfolio objectives use explicit financial inputs. This preserves the meaning of each output and supports independent experiments on recommendation relevance and historical strategy performance.

## 006. Establish exact retrieval before adding model and index complexity

**Accepted for future implementation.** Begin with content vectors and exact similarity, then use pgvector to benchmark candidate retrieval within the existing PostgreSQL design. Adopt HNSW only when measured recall and latency justify the trade-off. Use content and preference fallbacks with sparse data. Require evidence of sufficient authorized interactions before training collaborative or interaction-supervised neural models for personalization evaluation.

## 007. Start historical ingestion with normalized CSV batches

**Implemented in Phase 1.** Use a provider-neutral CSV contract so the first ingestion path can be verified without credentials or live network access. Store append-only revisions using Psycopg and explicit SQL. Export all visible revisions so a research run can reconstruct its information set across decision dates. Dataset licensing, vendor acquisition, and adjustment coverage depend on the source supplied by the operator.

## 008. Align feature and risk calculations to observable benchmark sessions

**Implemented in Phase 2.** Require an explicit venue, benchmark, eligible universe, target session, and decision timestamp. Use the benchmark's visible session dates as a provisional grid until exchange calendars are available. Keep asset gaps missing and use a common return window for the covariance matrix so its entries describe the same period. Package feature and coverage reports together with snapshot provenance. Generate forward labels separately when ranking work begins.

## 009. Fix ranking label timing and fit boundaries before comparison

**Implemented in Phase 3.** Require an explicit session calendar and universe by decision. Use first-observable close prices for fixed-horizon post-decision labels and wait for each outcome to mature before fitting. Compare seeded fixed models on chronological validation and test folds, preserving score and return forecast semantics. Use scikit-learn for the default boosted model and expose XGBoost as an opt-in estimator to accommodate its native runtime requirement.

## 010. Use verified long-only targets and cash-inclusive turnover

**Implemented in Phase 4.** Use full investment, a common asset cap, optional turnover limits, and deterministic diagonal shrinkage. Measure turnover from pre-rebalance holdings and include cash deployment and forced liquidation. Use CLARABEL for constrained objectives and independently verify feasibility before exposing target weights. Keep execution timing and costs in the simulation layer.

## 011. Replay held-out signals with cash-funded next-close execution

**Implemented in Phase 5.** Keep model fitting, decision-time target construction, and execution distinct. Use a declared calendar and the first source-published close as an execution proxy. Pay proportional fees and slippage from portfolio NAV, retain shares between rebalances, and stop on missing held-asset marks. An expanding fit may consume prior outcomes only after their availability time. Store hashes of the snapshot and replay inputs with the results.

## 012. Serve versioned research artifacts through a local API

**Implemented in Phase 6.** Resolve logical artifact IDs under an operator-managed directory, validate snapshot provenance, and serve dated rankings from JSON. Keep training offline and use the existing deterministic engines for features, allocations, and replay. This gives the assistant and dashboard a shared research interface before deployment or discovery integration.

## 013. Let the local model plan and publish tool evidence directly

**Implemented in Phase 7.** Use an operator-configured Ollama model for tool selection. Validate arguments against the existing research API contracts, bind calls to fixed loopback endpoints, and apply a total deadline and call budget. Publish structured evidence from validated engine responses so generated prose cannot add numerical claims. Keep personalized discovery unavailable until its own research backend is ready.

## 014. Score news revisions offline and join them as of each decision

**Implemented in Phase 8.** Keep the normalized news export, local checkpoint, and dated entity map independently traceable. Score article revisions once, then aggregate only revisions and entity bindings visible on the selected clock. Reuse the ranking candidate and label dataset for both ablation arms. Keep missing sentiment explicit when no mapped news is available.

## 015. Explain scores while their fitted models are in memory

**Implemented in Phase 9.** Compute permutation SHAP using a bounded, seeded sample of each fit's training data. Store attributions with the ranking output and verify additive reconstruction and feature provenance before serving a local explanation. Keep score units explicit and derive the explanation summary from the recorded contributions.

## 016. Serve the dashboard and research API from one local origin

**Implemented in Phase 10.** Build React separately and serve the static bundle alongside FastAPI. Package the service in a loopback-bound Compose stack with read-only research artifacts. Keep model inference optional and exercise the same dated workflows with synthetic artifacts in the container smoke check.
