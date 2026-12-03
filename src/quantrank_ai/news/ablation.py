"""Compare quantitative-only and news-augmented ranking on matched folds."""

import argparse
import json
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from quantrank_ai.data.snapshot import Snapshot, read_snapshot
from quantrank_ai.ranking.cli import (
    add_explanation_options,
    decode_config,
    explanation_option,
    implementation_sha256,
    json_date,
)
from quantrank_ai.ranking.dataset import Decision
from quantrank_ai.ranking.experiment import (
    ExperimentConfig,
    evaluate_queries,
    prepare_queries,
)
from quantrank_ai.ranking.explain import ExplanationSpec

from .data import EntityMap, ScoredNews
from .features import NEWS_FEATURES, NewsFeatures


def _paired_metrics(baseline: dict, enhanced: dict) -> dict:
    """Summarize enhanced-minus-baseline differences only where both are defined."""
    result = {}
    for fold in ("validation", "test"):
        dates = zip(
            baseline["folds"][fold]["evaluation_dates"],
            enhanced["folds"][fold]["evaluation_dates"],
            strict=True,
        )
        comparisons: dict[str, dict[str, list[float]]] = {}
        for left, right in dates:
            for name, model in left["models"].items():
                metrics = comparisons.setdefault(name, {})
                for metric in (
                    "rank_ic",
                    "ndcg_at_k",
                    "mae",
                    "mse",
                    "top_k_gross_return",
                ):
                    values = metrics.setdefault(metric, [])
                    before, after = (
                        model["metrics"][metric],
                        right["models"][name]["metrics"][metric],
                    )
                    if before is not None and after is not None:
                        values.append(after - before)
        result[fold] = {
            name: {
                metric: {
                    "mean_delta": fmean(values) if values else None,
                    "matched_dates": len(values),
                }
                for metric, values in metrics.items()
            }
            for name, metrics in comparisons.items()
        }
    return result


def run_ablation(
    snapshot: Snapshot,
    decisions: tuple[Decision, ...],
    config: ExperimentConfig,
    news: ScoredNews,
    entity_map: EntityMap,
    lookback_hours: int,
    *,
    explanation: ExplanationSpec | None = None,
) -> dict:
    """Share decisions, labels, candidates, and folds between both feature sets."""
    features = NewsFeatures(news, entity_map, config.venue, lookback_hours)
    queries = prepare_queries(snapshot, decisions, config)
    enhanced_queries = []
    coverage = []
    for query in queries:
        scores = features.at(
            query.decision.at,
            tuple(asset.instrument for asset in query.candidates),
            config.clock,
        )
        enhanced_queries.append(
            replace(
                query,
                candidates=tuple(
                    replace(
                        asset, features=(*asset.features, *scores[asset.instrument])
                    )
                    for asset in query.candidates
                ),
            )
        )
        coverage.append(
            {
                "decision_at": query.decision.at,
                "candidates": len(scores),
                "with_news": sum(values[0] > 0 for values in scores.values()),
            }
        )
    baseline = evaluate_queries(snapshot, config, queries)
    enhanced = evaluate_queries(
        snapshot,
        replace(config, feature_names=(*config.feature_names, *NEWS_FEATURES)),
        enhanced_queries,
        explanation=explanation,
    )
    enhanced["news_checkpoint"] = news.checkpoint.model_dump(mode="json")
    return {
        "schema_version": 1,
        "news_lookback_hours": lookback_hours,
        "checkpoint": news.checkpoint.model_dump(mode="json"),
        "articles_sha256": news.articles_sha256,
        "news_coverage": coverage,
        "baseline": baseline,
        "enhanced": enhanced,
        "paired_metrics": _paired_metrics(baseline, enhanced),
    }


def main() -> int:
    """Write both matched ranking runs, coverage, and paired metric changes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("specification", type=Path)
    parser.add_argument("scored_news", type=Path)
    parser.add_argument("entity_map", type=Path)
    parser.add_argument("--lookback-hours", type=int, default=72)
    add_explanation_options(parser)
    args = parser.parse_args()
    try:
        spec, news, mapping = (
            path.read_bytes()
            for path in (
                args.specification,
                args.scored_news,
                args.entity_map,
            )
        )
        config, decisions = decode_config(json.loads(spec))
        report = run_ablation(
            read_snapshot(args.snapshot),
            decisions,
            config,
            ScoredNews.model_validate_json(news),
            EntityMap.model_validate_json(mapping),
            args.lookback_hours,
            explanation=explanation_option(args),
        )
        report["specification_sha256"] = sha256(spec).hexdigest()
        report["scored_news_sha256"] = sha256(news).hexdigest()
        report["entity_map_sha256"] = sha256(mapping).hexdigest()
        report["implementation_sha256"] = implementation_sha256(
            *Path(__file__).parent.glob("*.py")
        )
        report["enhanced"]["feature_artifacts"] = {
            "scored_news_sha256": report["scored_news_sha256"],
            "entity_map_sha256": report["entity_map_sha256"],
            "specification_sha256": report["specification_sha256"],
            "implementation_sha256": report["implementation_sha256"],
            "news_lookback_hours": args.lookback_hours,
        }
        encoded = json.dumps(report, default=json_date, sort_keys=True, allow_nan=False)
    except (ValueError, OSError) as error:
        print(
            json.dumps({"event": "sentiment_ablation", "error": str(error)}),
            file=sys.stderr,
        )
        return 1
    print(encoded)
    return 0
