"""Verifier for prediction.csv produced by the ABO3 classifier solution."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import precision_recall_fscore_support


OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/workspace/environment/output"))
TESTS_DIR = Path(os.environ.get("TESTS_DIR", Path(__file__).resolve().parent))
TASK_ROOT = Path(__file__).resolve().parents[1]


def resolve_output_artifact(filename: str) -> Path:
    artifact_path = OUTPUT_DIR / filename
    if artifact_path.exists():
        return artifact_path

    local_artifact_path = TASK_ROOT / "environment" / "output" / filename
    if local_artifact_path.exists():
        return local_artifact_path

    return artifact_path


PREDICTION_PATH = resolve_output_artifact("prediction.csv")
TARGET_PATH = TESTS_DIR / "hidden" / "target.csv"
MIN_SUPPORTED_TARGET_COVERAGE = 0.75

EXPECTED_CLASS_METRICS = {
    "Cubic": {
        "precision": 0.98,
        "recall": 0.96,
        "f1-score": 0.97,
    },
    "Distorted": {
        "precision": 0.92,
        "recall": 0.95,
        "f1-score": 0.94,
    },
    "Hexagonal": {
        "precision": 0.84,
        "recall": 0.78,
        "f1-score": 0.81,
    },
}

TARGET_CLASS_MAP = {
    "Cubic": "Cubic",
    "Hexagonal": "Hexagonal",
    "Tetragonal": "Distorted",
    "Orthorhombic": "Distorted",
    "Rhombohedral": "Distorted",
}

PREDICTED_CLASS_MAP = {
    "cubic": "Cubic",
    "distorted": "Distorted",
    "hexagonal": "Hexagonal",
}


def normalize_prediction(value: object) -> str | pd.NA:
    if pd.isna(value):
        return pd.NA

    value_str = str(value).strip()
    if not value_str:
        return pd.NA

    return PREDICTED_CLASS_MAP.get(value_str.lower(), value_str)


@pytest.fixture(scope="module")
def evaluation_report() -> dict[str, dict[str, float]]:
    assert PREDICTION_PATH.exists(), (
        f"missing expected prediction artifact: {PREDICTION_PATH}"
    )
    assert TARGET_PATH.exists(), f"missing expected target fixture: {TARGET_PATH}"

    prediction_df = pd.read_csv(PREDICTION_PATH)
    target_df = pd.read_csv(TARGET_PATH)

    prediction_required_columns = {"material_id", "predicted_class"}
    target_required_columns = {"material_id", "crystal_system"}
    missing_prediction_columns = prediction_required_columns - set(prediction_df.columns)
    missing_target_columns = target_required_columns - set(target_df.columns)
    assert not missing_prediction_columns, (
        "prediction.csv is missing columns: "
        f"{sorted(missing_prediction_columns)}"
    )
    assert not missing_target_columns, (
        f"target.csv is missing columns: {sorted(missing_target_columns)}"
    )

    prediction_df = prediction_df[["material_id", "predicted_class"]].copy()
    prediction_df["predicted_class"] = prediction_df["predicted_class"].apply(
        normalize_prediction
    )
    prediction_df = prediction_df.dropna(subset=["predicted_class"]).copy()
    assert not prediction_df.empty, (
        "prediction.csv has no non-empty predictions to evaluate"
    )

    duplicated_predictions = prediction_df["material_id"].duplicated()
    duplicated_targets = target_df["material_id"].duplicated()
    assert not duplicated_predictions.any(), (
        "prediction.csv contains duplicate material_id values after dropping "
        "rows with missing predictions: "
        f"{prediction_df.loc[duplicated_predictions, 'material_id'].tolist()[:5]}"
    )
    assert not duplicated_targets.any(), (
        "target.csv contains duplicate material_id values: "
        f"{target_df.loc[duplicated_targets, 'material_id'].tolist()[:5]}"
    )

    target_df = target_df[["material_id", "crystal_system"]].copy()
    target_df["target_class"] = target_df["crystal_system"].map(TARGET_CLASS_MAP)
    target_df = target_df.dropna(subset=["target_class"]).copy()
    assert not target_df.empty, "target.csv has no supported target classes to evaluate"

    evaluation_df = target_df.merge(
        prediction_df,
        on="material_id",
        how="left",
        validate="one_to_one",
    )
    predicted_supported_rows = int(evaluation_df["predicted_class"].notna().sum())
    supported_target_rows = int(len(evaluation_df))
    supported_target_coverage = predicted_supported_rows / supported_target_rows
    assert supported_target_coverage >= MIN_SUPPORTED_TARGET_COVERAGE, (
        "prediction.csv must include non-empty predictions for at least "
        f"{MIN_SUPPORTED_TARGET_COVERAGE:.0%} of supported target rows; "
        f"found {predicted_supported_rows}/{supported_target_rows} "
        f"({supported_target_coverage:.2%})"
    )

    evaluation_df = evaluation_df.dropna(subset=["predicted_class"]).copy()
    assert not evaluation_df.empty, (
        "prediction.csv has no non-empty predictions for supported target rows"
    )
    assert set(EXPECTED_CLASS_METRICS).issubset(set(evaluation_df["target_class"])), (
        "prediction.csv does not contain evaluable predictions for all required "
        f"target classes: {sorted(EXPECTED_CLASS_METRICS)}"
    )

    class_names = list(EXPECTED_CLASS_METRICS)
    precision, recall, f1, support = precision_recall_fscore_support(
        evaluation_df["target_class"],
        evaluation_df["predicted_class"],
        labels=class_names,
        zero_division=0,
    )

    return {
        class_name: {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1-score": float(f1[idx]),
            "support": int(support[idx]),
        }
        for idx, class_name in enumerate(class_names)
    }


@pytest.mark.parametrize(
    "class_name, expected_metrics",
    EXPECTED_CLASS_METRICS.items(),
)
def test_prediction_csv_metrics_against_target(
    evaluation_report: dict[str, dict[str, float]],
    class_name: str,
    expected_metrics: dict[str, float],
) -> None:
    class_report = evaluation_report[class_name]
    assert class_report["support"] > 0, f"{class_name} has no evaluated support"

    for metric_name, minimum_value in expected_metrics.items():
        actual_value = class_report[metric_name]
        assert actual_value > minimum_value, (
            f"{class_name} {metric_name}={actual_value:.6f} must be greater "
            f"than {minimum_value:.6f}"
        )
