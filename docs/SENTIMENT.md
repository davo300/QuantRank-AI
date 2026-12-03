# Point-in-time financial news sentiment

Phase 8 imports normalized English news exports, scores article revisions with a local FinBERT checkpoint, resolves publisher entity names to stable market instrument IDs, and compares quantitative-only and news-augmented ranking on the same candidates and folds.

## Contracts and timing

- The news input is JSONL. Each row supplies `source`, `article_id`, `text`, `entities` (publisher-supplied identifiers or names), `published_at`, `available_at`, and `ingested_at`. Timestamp strings require explicit UTC offsets. The three timestamps must be ordered. An article can have multiple revisions with distinct availability times and the same original publication time. Identical revisions collapse. A conflicting key rejects the import.
- The entity map is a JSON object with `schema_version: 1` and a `bindings` array. Each row supplies `entity`, `instrument_id`, `venue`, `effective_from`, optional exclusive `effective_until`, `available_at`, and `ingested_at`. Bindings must cover the article's publication time and be known at the decision. Matching is case- and whitespace-normalized. The latest available compatible binding wins. Conflicting latest mappings fail explicitly. Automatic named-entity extraction is a future extension.
- The source clock uses source availability. The ingestion clock also requires the article revision and mapping to have been ingested by the decision. The latest visible revision per source and article contributes only within the trailing original publication window. An article counts once per resolved instrument, even when two aliases match.
- The three added features are article count, mean positive-minus-negative probability, and mean negative probability. No news yields zero count and null sentiment means. The rankers fit imputation and scaling inside their existing chronological training folds.
- FinBERT scores the first 256 tokens in CPU batches. The scored output retains probabilities, metadata, hashes, and runtime versions without the raw text. No remote inference service is used. Use authorized exports and verify availability, revisions, and entity mapping against your source.

## Reproduce with synthetic data

Install with `python -m pip install -e ".[dev,nlp]"`. Supply a local FinBERT directory containing configuration, tokenizer, and safetensors weights. Record the exact checkpoint release time. The ProsusAI checkpoint is published with noncommercial terms. [FinBERT model card and license](https://huggingface.co/ProsusAI/finbert)

Create the PostgreSQL schema by following the [data guide](DATA.md). This demo uses an invented calendar, prices, and headlines. Its start is after the example checkpoint date.

```sh
python examples/ranking_demo.py artifacts/sentiment-demo --start 2026-10-19 --with-news
quantrank-data ingest --source sentiment-demo artifacts/sentiment-demo/bars.csv
quantrank-data snapshot --source sentiment-demo \
  --available-through 2026-12-02T23:00:00Z \
  --ingested-through "$(python -c 'from datetime import UTC, datetime; print(datetime.now(UTC).isoformat())')" \
  artifacts/sentiment-demo/snapshot.json

quantrank-news artifacts/sentiment-demo/news.jsonl "$FINBERT_CHECKPOINT_DIR" \
  --checkpoint-name 'ProsusAI/finbert@0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031' \
  --checkpoint-available-at 2026-10-12T09:04:17Z \
  > artifacts/sentiment-demo/scored.json

quantrank-sentiment-ablation artifacts/sentiment-demo/snapshot.json \
  artifacts/sentiment-demo/experiment.json artifacts/sentiment-demo/scored.json \
  artifacts/sentiment-demo/entities.json > artifacts/sentiment-demo/ablation.json
```

Set `FINBERT_CHECKPOINT_DIR` to the directory for the stated revision or adjust the checkpoint metadata to match the weights supplied. The model and mapping artifacts can be reused across experiments. The ablation report includes per-decision coverage, baseline and enhanced model reports, and enhanced-minus-baseline metrics computed on dates where both values exist for the same model. The two arms share candidate membership, outcomes, hyperparameters, and chronological fit boundaries. No test outcomes are used for tuning.

## Interpretation

The demo checks orchestration and timing. Synthetic deltas provide no evidence of financial benefit. News sentiment is document-level and can differ across entities mentioned in the same story. Syndicated copies with different source IDs can contribute separately. Historical results depend on source coverage, timestamps, and whether the pretrained checkpoint and training corpus were contemporaneous with the experiment. The availability check enforces the declared checkpoint release time. It cannot verify a corpus cutoff or reconstruct live scoring latency.
