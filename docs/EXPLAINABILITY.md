# Explain quantitative rankings

Phase 9 adds per-asset SHAP attributions, cohort-level feature importance, and a deterministic description of the strongest signed contribution. Explanations are generated during the same fit that produces the recorded score.

## Generate an explanation artifact

Install `python -m pip install -e ".[dev,explain]"` and prepare a snapshot and experiment using the [ranking guide](RANKING.md).

```sh
quantrank-rank artifacts/ranking-demo/snapshot.json \
  artifacts/ranking-demo/experiment.json \
  --explain random_forest --explain-fold test --explain-max-rows 24 \
  > artifacts/ranking-demo/explained.json
```

Supported models are `linear`, `ridge`, `random_forest`, `pairwise_rank`, and the configured boosted-tree model (`gradient_boosting` or `xgboost`). The momentum baseline already exposes its underlying factor directly. The fold defaults to test. The seeded sample defaults to 30 rows and can be set from 1 to 100. Use the artifact's `explanations.rows` to find dates and instruments in that sample.

`quantrank-sentiment-ablation` accepts the same flags and puts explanations in the `enhanced` arm. To serve it, export that arm as the ranking JSON file. It contains its news checkpoint and input hashes. See the [sentiment guide](SENTIMENT.md) for producing the inputs.

## Meaning and provenance

The explainer uses seeded permutation SHAP and at most 24 background observations from each individual fit's training data. It applies the scoring function to model-space inputs after fold-fitted imputation and scaling. Both the raw value and transformed value appear in the report, so missing inputs remain identifiable. The implementation checks that the base value equals the background mean score and that all signed contributions reconstruct the exact recorded score within tolerance. [SHAP permutation explainer](https://shap.readthedocs.io/en/latest/generated/shap.PermutationExplainer.html)

Regression contributions are in decimal simple-return units. Pairwise contributions are in ranking margin units. The artifact records the snapshot, specification, implementation, training inputs, background sample, feature hashes, fit cutoffs, package versions, and score. Fit cutoffs remain specific to each walk-forward chunk.

Global importance is the mean absolute SHAP value across the explained cohort. Mean signed contributions and missing-value counts provide additional context. Rankings describe model behavior relative to the sampled background. Feature dependence and interactions can affect attribution estimates. The results support model inspection. Causal effects, expected returns from margin scores, and investment recommendations require separate evidence.

## Retrieve through the API or assistant

Stage the explained artifact alongside its original snapshot using the [API guide](API.md). Submit the standard ranking request plus `instrument` to `POST /v1/explanations`. The API checks the instrument, decision, fold, fit cutoff, feature digest and score reconstruction before returning an explanation. A valid instrument outside the scored explanation sample returns 404. The assistant exposes the same endpoint as `explain_ranking` and publishes the verified tool output.

```json
{
  "snapshot_id": "demo",
  "ranking_id": "demo",
  "model": "random_forest",
  "fold": "test",
  "decision_at": "2024-02-07T22:00:00Z",
  "instrument": "ALPHA"
}
```
