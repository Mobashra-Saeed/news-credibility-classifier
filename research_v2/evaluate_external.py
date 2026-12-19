"""Frozen LinearSVC cross-dataset evaluation on the prepared FA-KES dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


SELECTED_EXPERIMENT_ID = "linear_svc_unigram"
MODEL_NAME = "LinearSVC"
EXPECTED_EXTERNAL_ROWS = 771


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_external_inputs(
    external_path: Path,
    external_audit_path: Path,
    grouped_isot_path: Path,
) -> dict[str, Any]:
    external_path = Path(external_path)
    audit = json.loads(Path(external_audit_path).read_text(encoding="utf-8"))
    grouped = pd.read_csv(grouped_isot_path)
    actual_hash = sha256_file(external_path)
    expected_hash = audit["output_datasets"]["prepared"]["sha256"]
    if actual_hash != expected_hash:
        raise ValueError("Prepared FA-KES hash does not match fa_kes_audit.json")
    if audit["output_datasets"]["prepared"]["rows"] != EXPECTED_EXTERNAL_ROWS:
        raise ValueError("FA-KES audit does not report 771 prepared rows")
    if audit["overlap_detection"]["isot_article_count"] != len(grouped):
        raise ValueError(
            "FA-KES overlap check does not cover all grouped ISOT articles"
        )
    if audit["overlap_detection"]["candidate_method"] != "exhaustive_prefix_filter":
        raise ValueError("FA-KES overlap method is not the documented prefix filter")
    if audit["overlap_detection"]["candidate_method_exhaustive"] is not True:
        raise ValueError("FA-KES overlap method is not documented exhaustive")
    return {
        "prepared_sha256": actual_hash,
        "prepared_rows": audit["output_datasets"]["prepared"]["rows"],
        "isot_eligible_article_count": len(grouped),
        "overlap_isot_article_count": (
            audit["overlap_detection"]["isot_article_count"]
        ),
        "overlap_threshold": audit["overlap_detection"]["threshold"],
        "candidate_method": audit["overlap_detection"]["candidate_method"],
        "candidate_method_exhaustive": (
            audit["overlap_detection"]["candidate_method_exhaustive"]
        ),
    }


def verify_artifact(
    artifact_path: Path,
    experiment_metadata_path: Path,
    validation_results_path: Path,
) -> dict[str, Any]:
    artifact_path = Path(artifact_path)
    metadata = json.loads(
        Path(experiment_metadata_path).read_text(encoding="utf-8")
    )
    validation = json.loads(
        Path(validation_results_path).read_text(encoding="utf-8")
    )
    if validation["selected_experiment_id"] != SELECTED_EXPERIMENT_ID:
        raise ValueError("Validation results do not select LinearSVC")
    if metadata["selected_experiment_id"] != SELECTED_EXPERIMENT_ID:
        raise ValueError("Experiment metadata does not select LinearSVC")
    actual_hash = sha256_file(artifact_path)
    expected_hash = metadata["artifact_hashes"][
        f"{SELECTED_EXPERIMENT_ID}.joblib"
    ]
    if actual_hash != expected_hash:
        raise ValueError("LinearSVC artifact hash does not match metadata")
    pipeline = joblib.load(artifact_path)
    if pipeline.named_steps["classifier"].__class__.__name__ != MODEL_NAME:
        raise ValueError("Loaded artifact is not a LinearSVC pipeline")
    return {
        "artifact_path": artifact_path.name,
        "artifact_sha256": actual_hash,
        "selected_experiment_id": SELECTED_EXPERIMENT_ID,
        "model_name": MODEL_NAME,
    }


def _metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
) -> dict[str, Any]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=[0, 1], average="macro")
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=[0, 1], average="weighted")
        ),
        "per_class": {
            "0": {
                "precision": float(precision[0]),
                "recall": float(recall[0]),
                "f1": float(f1[0]),
                "support": int(support[0]),
            },
            "1": {
                "precision": float(precision[1]),
                "recall": float(recall[1]),
                "f1": float(f1[1]),
                "support": int(support[1]),
            },
        },
        "confusion_matrix": {
            "labels": [0, 1],
            "matrix": matrix.tolist(),
        },
        "prediction_distribution": {
            str(label): int(count)
            for label, count in y_pred.value_counts().sort_index().items()
        },
        "correct_predictions": int((y_true == y_pred).sum()),
        "incorrect_predictions": int((y_true != y_pred).sum()),
    }


def evaluate_external(
    external: pd.DataFrame,
    pipeline: Any,
    *,
    expected_article_count: int | None = EXPECTED_EXTERNAL_ROWS,
) -> tuple[dict[str, Any], pd.DataFrame]:
    required = {"external_article_id", "normalized_text", "label"}
    missing = required - set(external.columns)
    if missing:
        raise ValueError(f"External dataset missing columns: {sorted(missing)}")
    if (
        expected_article_count is not None
        and len(external) != expected_article_count
    ):
        raise ValueError(
            f"Expected {expected_article_count} external articles, "
            f"found {len(external)}"
        )
    if not external["external_article_id"].is_unique:
        raise ValueError("external_article_id values must be unique")
    if set(external["label"]) != {0, 1}:
        raise ValueError("External dataset must contain both labels")

    start = time.perf_counter()
    predictions = pipeline.predict(external["normalized_text"]).astype(int)
    inference_seconds = time.perf_counter() - start
    y_true = external["label"].astype(int)
    y_pred = pd.Series(predictions, index=external.index, name="predicted_label")

    result = _metrics(y_true, y_pred)
    result["article_count"] = len(external)
    result["inference_seconds"] = inference_seconds
    predictions_frame = pd.DataFrame(
        {
            "external_article_id": external["external_article_id"].astype(str),
            "true_label": y_true,
            "predicted_label": y_pred,
            "correct": y_true == y_pred,
        }
    )
    return result, predictions_frame


def majority_baseline(
    train: pd.DataFrame,
    external: pd.DataFrame,
) -> dict[str, Any]:
    majority = int(train["label"].value_counts().idxmax())
    y_true = external["label"].astype(int)
    y_pred = pd.Series(
        majority,
        index=external.index,
        name="predicted_label",
    )
    result = _metrics(y_true, y_pred)
    result["majority_label"] = majority
    result["source"] = "ISOT training label distribution"
    return result


def verify_saved_outputs(
    result: dict[str, Any],
    predictions: pd.DataFrame,
) -> dict[str, Any]:
    matrix = result["confusion_matrix"]["matrix"]
    if sum(sum(row) for row in matrix) != len(predictions):
        raise AssertionError("Confusion matrix total does not match predictions")
    if result["correct_predictions"] != int(predictions["correct"].sum()):
        raise AssertionError("Correct count does not match predictions")
    if result["incorrect_predictions"] != int((~predictions["correct"]).sum()):
        raise AssertionError("Incorrect count does not match predictions")

    y_true = predictions["true_label"]
    y_pred = predictions["predicted_label"]
    recalculated = _metrics(y_true, y_pred)
    for key in (
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "confusion_matrix",
        "prediction_distribution",
        "correct_predictions",
        "incorrect_predictions",
    ):
        if result[key] != recalculated[key]:
            raise AssertionError(f"Reported {key} does not match predictions")
    for label in ("0", "1"):
        for metric in ("precision", "recall", "f1", "support"):
            if result["per_class"][label][metric] != (
                recalculated["per_class"][label][metric]
            ):
                raise AssertionError(
                    f"Reported {label} {metric} does not match predictions"
                )
    return {
        "status": "passed",
        "prediction_rows": len(predictions),
        "matrix_total": sum(sum(row) for row in matrix),
    }


def _write_outputs(
    output_dir: Path,
    external_path: Path,
    result: dict[str, Any],
    predictions: pd.DataFrame,
    baseline: dict[str, Any],
    isoti_test: dict[str, Any],
    input_verification: dict[str, Any],
    artifact_verification: dict[str, Any],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "external_predictions.csv"
    metrics_path = output_dir / "external_results.json"
    predictions.to_csv(predictions_path, index=False)

    payload = {
        "input_verification": input_verification,
        "artifact_verification": artifact_verification,
        "external_results": result,
        "isot_reserved_test_comparison": isoti_test,
        "fixed_majority_baseline": baseline,
        "prediction_verification": verify_saved_outputs(result, predictions),
    }
    metrics_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "external_predictions": predictions_path,
        "external_results": metrics_path,
    }


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Evaluate frozen LinearSVC pipeline on prepared FA-KES."
    )
    parser.add_argument(
        "--external-csv",
        type=Path,
        default=project_root / "external_data" / "fa_kes_prepared.csv",
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=project_root
        / "output"
        / "artifacts"
        / "linear_svc_unigram.joblib",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "external_data",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    project_root = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir)
    input_verification = verify_external_inputs(
        args.external_csv,
        project_root / "external_data" / "fa_kes_audit.json",
        project_root / "output" / "grouped_dataset.csv",
    )
    artifact_verification = verify_artifact(
        args.artifact,
        project_root / "output" / "experiment_metadata.json",
        project_root / "output" / "validation_results.json",
    )
    external = pd.read_csv(args.external_csv)
    pipeline = joblib.load(args.artifact)
    result, predictions = evaluate_external(external, pipeline)
    train = pd.read_csv(project_root / "output" / "train.csv")
    baseline = majority_baseline(train, external)
    isot_test = json.loads(
        (project_root / "output" / "test_results.json").read_text(
            encoding="utf-8"
        )
    )["test_results"]
    output_paths = _write_outputs(
        output_dir,
        args.external_csv,
        result,
        predictions,
        baseline,
        isot_test,
        input_verification,
        artifact_verification,
    )
    print(
        json.dumps(
            {
                "input_verification": input_verification,
                "artifact_verification": artifact_verification,
                "external_results": result,
                "fixed_majority_baseline": baseline,
                "isot_reserved_test_comparison": isot_test,
                "output_paths": {
                    key: str(value) for key, value in output_paths.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
