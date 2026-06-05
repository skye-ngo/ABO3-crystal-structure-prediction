"""
Pytest verifier for ABO3 crystal-system classifier output.

This test is intentionally focused on the user's required pass criteria:

1. One of most important feature must be volume_A3.
2. In the tuned model result, precision, recall, and f1-score for each class
   must meet minimum baseline thresholds.

Expected tuned-model metrics:
- Cubic:     precision >= 0.94, recall >= 0.94, f1-score >= 0.94
- Distorted: precision >= 0.90, recall >= 0.94, f1-score >= 0.92
- Hexagonal: precision >= 0.80, recall >= 0.80, f1-score >= 0.80
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


# The solver may be run in different environments.
# This lets the test work both in the grading environment and locally.
BASE_DIR = Path.cwd()
OUTPUT_PATH = BASE_DIR / "environment" / "output" / "result.json"
POSSIBLE_OUTPUT_PATHS = [OUTPUT_PATH]

EXPECTED_TOP_FEATURE = "volume_A3"


EXPECTED_TUNED_CLASS_METRICS = {
    "Cubic": {
        "precision": 0.94,
        "recall": 0.94,
        "f1-score": 0.94,
    },
    "Distorted": {
        "precision": 0.90,
        "recall": 0.94,
        "f1-score": 0.92,
    },
    "Hexagonal": {
        "precision": 0.80,
        "recall": 0.80,
        "f1-score": 0.80,
    },
}

@pytest.fixture(scope="module")
def output() -> dict[str, Any]:
    """Load result.json produced by ABO3_solve.py."""
    return json.loads(OUTPUT_PATH.read_text())


def test_volume_A3_is_in_top_3_feature_importances(
    output: dict[str, Any],
) -> None:
    """Check that volume_A3 appears among the top three features."""
    assert "top_feature_importances" in output, "missing top_feature_importances"

    importances = output["top_feature_importances"]
    assert isinstance(importances, list), "top_feature_importances must be a list"
    assert len(importances) >= 3, "top_feature_importances must contain at least three entries"

    top_features = []
    for entry in importances[:3]:
        assert isinstance(entry, dict), "feature-importance entry must be a dict"
        assert "feature" in entry, "feature-importance entry missing 'feature'"
        top_features.append(entry["feature"])

    assert EXPECTED_TOP_FEATURE in top_features, (
        f"Expected {EXPECTED_TOP_FEATURE!r} to be among the top 3 features, "
        f"but top 3 were {top_features!r}"
    )


@pytest.mark.parametrize(
    "class_name, expected_metrics",
    EXPECTED_TUNED_CLASS_METRICS.items(),
)
def test_tuned_model_class_metrics_above_baseline(
    output: dict[str, Any],
    class_name: str,
    expected_metrics: dict[str, float],
) -> None:
    """
    Check tuned_model classification metrics for each class.

    This test checks:
    tuned_model["classification_report"][class_name]["precision"]
    tuned_model["classification_report"][class_name]["recall"]
    tuned_model["classification_report"][class_name]["f1-score"]

    Each value must meet the minimum baseline threshold.
    """
    assert "tuned_model" in output, "missing tuned_model"
    assert output["tuned_model"] is not None, "tuned_model must not be None"

    tuned_model = output["tuned_model"]
    assert isinstance(tuned_model, dict), "tuned_model must be a dict"
    assert "classification_report" in tuned_model, (
        "missing tuned_model.classification_report"
    )

    report = tuned_model["classification_report"]
    assert isinstance(report, dict), "tuned_model.classification_report must be a dict"

    assert class_name in report, f"missing class {class_name!r} in tuned model report"

    class_report = report[class_name]
    assert isinstance(class_report, dict), f"{class_name} report must be a dict"

    for metric_name, expected_value in expected_metrics.items():
        assert metric_name in class_report, (
            f"missing {metric_name!r} for class {class_name!r}"
        )

        actual_value = float(class_report[metric_name])

        assert 0.0 <= actual_value <= 1.0, (
            f"{class_name} {metric_name}={actual_value} is outside [0, 1]"
        )

        assert actual_value >= expected_value, (
            f"{class_name} {metric_name}={actual_value:.6f} is below the baseline "
            f"threshold of {expected_value:.6f}"
        )