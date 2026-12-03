# QuantRank AI agent instructions

- Read the README, roadmap, research protocol, and relevant decisions before editing. Inspect scoped Git status and preserve existing user work.
- Work within the requested phase. Add modules and dependencies when a concrete deliverable needs them. Keep ingestion, features, recommendation, quantitative ranking, allocation, simulation, and application code independently testable.
- Use typed Python interfaces, clear docstrings, structured logging for operational events, and environment variables for secrets. Document supported configuration in `.env.example` using safe examples. Keep credentials, vendor data, and generated research artifacts out of version control.
- Validate external data at ingestion. Record data provenance, availability times, snapshot identifiers, experiment configurations, seeds, and dependency versions. Define how revisions, delistings, and historical universe membership are handled.
- Use only information available at each decision timestamp. Fit learned preprocessing inside training folds, purge overlapping label windows at split boundaries, and preserve a final holdout. Test timing rules with explicit timestamps.
- Give preference scores, quantitative ranking scores, and expected returns distinct types and provenance. Restrict personalized recommendations to research discovery. Start with a content baseline, use authorized interaction data, and label synthetic fixtures and simulations explicitly. Report synthetic evaluation only as evidence about the fixture or simulation.
- Keep ranking scores and expected returns distinct. Compare experiments against declared baselines, account for execution timing and costs, and report negative results and limitations. Support financial claims with reproducible evidence.
- Ground research assistant calculations in validated, deterministic tools with bounded execution and traceable outputs. Keep the platform limited to historical simulation and research. Exclude live orders and personalized investment advice.
- Add focused unit and integration tests as functionality is introduced. Run `python -m pytest`, `python -m ruff check .`, and `python -m ruff format --check .`. Report blocked checks and synchronize documentation with actual behavior.
- Obtain explicit authorization before committing, pushing, deploying, purchasing services, or adding paid API dependencies.
