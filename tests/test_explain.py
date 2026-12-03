"""Check SHAP against an analytical linear score and the reported feature ordering."""

from datetime import UTC, date, datetime

import numpy as np
import pytest

from quantrank_ai.ranking.dataset import Candidate, Decision, Query
from quantrank_ai.ranking.explain import ExplanationRun, ExplanationSpec, feature_digest
from quantrank_ai.ranking.models import ModelInspection


def test_linear_attributions_match_analytical_values() -> None:
    pytest.importorskip("shap")
    at = datetime(2024, 1, 2, 22, tzinfo=UTC)
    decision = Decision(at, date(2024, 1, 2), ("A",))
    query = Query(decision, 1, None, None, (Candidate("A", 0, (3.0, 0.0), None),))
    names = ("first", "second")
    observer = ExplanationRun(ExplanationSpec("linear"), [query], names, 7)

    def predict(matrix):
        return 3 * matrix[:, 0] - 2 * matrix[:, 1] + 1

    observer.observe(
        at,
        [query],
        ModelInspection(
            "linear",
            predict,
            np.array([[0.0, 0.0], [2.0, 2.0]]),
            np.array([[3.0, 0.0]]),
            [1, 3],
            (2,),
            [10],
            "simple_return",
        ),
    )
    report = observer.report()
    row = report["rows"][0]
    assert row["base_value"] == pytest.approx(2)
    assert [item["contribution"] for item in row["features"]] == pytest.approx([6, 2])
    assert row["score"] == pytest.approx(10)
    assert row["feature_sha256"] == feature_digest(names, (3.0, 0.0), (3.0, 0.0))
    assert report["global_importance"][0]["feature"] == "first"
