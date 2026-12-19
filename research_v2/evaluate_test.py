"""Evaluate the previously selected LinearSVM pipeline on the reserved test set."""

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
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


SELECTED_EXPERIMENT_ID = "linear_svc_unigram"
MODEL_NAME = "LinearSVC"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_selection(
    validation_results_path: Path,
    experiment_metadata_path: Path,
) -> dict[str, Any]:
    validation_results = json.loads(
        Path(validation_results_path).read_text(encoding="utf-8")
    )
    metadata = json.loads(
        Path(experiment_metadata_path).read_text(encoding="utf-8")
    )
    selected = validation_results["selected_experiment_id"]
    if selected != SELECTED_EXPERIMENT_ID:
        raise ValueError(
            f"validation_results.json selected {selected}, "
            f"expected {SELECTED_EXPERIMENT_ID}"
        )
    if metadata["selected_experiment_id"] != SELECTED_EXPERIMENT_ID:
        raise ValueError(
            "experiment_metadata.json selected model does not match"
        )
    experiment = next(
        (
            item
            for item in metadata["experiments"]
            if item["experiment_id"] == SELECTED_EXPERIMENT_ID
        ),
        None,
    )
    if experiment is None or experiment["model_name"] != MODEL_NAME:
        raise ValueError("Selected LinearSVC experiment metadata was not found")
    return {
        "selected_experiment_id": selected,
        "model_name": experiment["model_name"],
        "selection_rule": validation_results["selection_rule"],
    }


def verify_test_hash(test_path: Path, split_audit_path: Path) -> str:
    test_path = Path(test_path)
    audit = json.loads(Path(split_audit_path).read_text(encoding="utf-8"))
    expected = audit["output_datasets"]["test"]["sha256"]
    actual = sha256_file(test_path)
    if actual != expected:
        raise ValueError("test.csv hash does not match split_audit.json")
    if audit["output_datasets"]["test"]["rows"] != 5747:
        raise ValueError("split_audit.json does not report 5,747 test rows")
    return actual


def evaluate_test(
    test: pd.DataFrame,
    pipeline: Any,
    *,
    expected_article_count: int | None = 5747,
) -> tuple[dict[str, Any], pd.DataFrame]:
    required = {"article_id", "normalized_text", "label"}
    missing = required - set(test.columns)
    if missing:
        raise ValueError(f"Test dataset is missing columns: {sorted(missing)}")
    if expected_article_count is not None and len(test) != expected_article_count:
        raise ValueError(
            f"Expected {expected_article_count} test articles, found {len(test)}"
        )
    if not test["article_id"].is_unique:
        raise ValueError("Test article IDs must be unique")
    if set(test["label"]) != {0, 1}:
        raise ValueError("Test dataset must contain both classes")

    start = time.perf_counter()
    predictions = pipeline.predict(test["normalized_text"])
    inference_seconds = time.perf_counter() - start

    y_true = test["label"].astype(int)
    y_pred = predictions.astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    correct = int((y_true == y_pred).sum())
    incorrect = int((y_true != y_pred).sum())

    result = {
        "experiment_id": SELECTED_EXPERIMENT_ID,
        "model_name": MODEL_NAME,
        "test_article_count": len(test),
        "accuracy": float(accuracy_score(y_true, y_pred)),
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
        "inference_seconds": inference_seconds,
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
    }
    predictions_frame = pd.DataFrame(
        {
            "article_id": test["article_id"].astype(str),
            "true_label": y_true,
            "predicted_label": y_pred,
            "correct": y_true == y_pred,
        }
    )
    return result, predictions_frame


def verify_saved_outputs(
    result: dict[str, Any],
    predictions: pd.DataFrame,
) -> dict[str, Any]:
    """Independently reconcile metrics with the confusion matrix and predictions."""
    matrix = result["confusion_matrix"]["matrix"]
    matrix_total = sum(sum(row) for row in matrix)
    if matrix_total != len(predictions):
        raise AssertionError("Confusion matrix total does not match predictions")
    if result["correct_predictions"] != int(predictions["correct"].sum()):
        raise AssertionError("Correct prediction count does not match predictions")
    if result["incorrect_predictions"] != int(
        (~predictions["correct"]).sum()
    ):
        raise AssertionError("Incorrect prediction count does not match predictions")

    actual_accuracy = (
        matrix[0][0] + matrix[1][1]
    ) / matrix_total
    if abs(actual_accuracy - result["accuracy"]) > 1e-12:
        raise AssertionError("Reported accuracy does not match confusion matrix")

    predicted_true = predictions["true_label"].tolist()
    predicted_labels = predictions["predicted_label"].tolist()
    precision, recall, f1, support = precision_recall_fscore_support(
        predicted_true,
        predicted_labels,
        labels=[0, 1],
        zero_division=0,
    )
    for index, label in enumerate(("0", "1")):
        if abs(precision[index] - result["per_class"][label]["precision"]) > 1e-12:
            raise AssertionError("Reported precision does not match predictions")
        if abs(recall[index] - result["per_class"][label]["recall"]) > 1e-12:
            raise AssertionError("Reported recall does not match predictions")
        if abs(f1[index] - result["per_class"][label]["f1"]) > 1e-12:
            raise AssertionError("Reported F1 does not match predictions")
        if support[index] != result["per_class"][label]["support"]:
            raise AssertionError("Reported support does not match predictions")

    return {
        "status": "passed",
        "matrix_total": matrix_total,
        "prediction_rows": len(predictions),
        "correct_predictions": result["correct_predictions"],
        "incorrect_predictions": result["incorrect_predictions"],
    }


def _write_outputs(
    output_dir: Path,
    test_path: Path,
    result: dict[str, Any],
    predictions: pd.DataFrame,
    selection: dict[str, Any],
    test_hash: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "test_results.json"
    predictions_path = output_dir / "test_predictions.csv"
    predictions.to_csv(predictions_path, index=False)

    payload = {
        "selection": selection,
        "input": {
            "test_dataset": test_path.name,
            "test_dataset_sha256": test_hash,
            "test_article_count": len(predictions),
        },
        "test_results": result,
        "verification": verify_saved_outputs(result, predictions),
    }
    results_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "test_results": results_path,
        "test_predictions": predictions_path,
    }


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Evaluate the selected LinearSVC pipeline on test.csv."
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=project_root / "output" / "test.csv",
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
        default=project_root / "output",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    project_root = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir)
    selection = verify_selection(
        project_root / "output" / "validation_results.json",
        project_root / "output" / "experiment_metadata.json",
    )
    test_hash = verify_test_hash(
        args.test_csv,
        project_root / "output" / "split_audit.json",
    )
    test = pd.read_csv(args.test_csv)
    pipeline = joblib.load(args.artifact)
    if pipeline.named_steps["classifier"].__class__.__name__ != MODEL_NAME:
        raise ValueError("Loaded artifact is not the selected LinearSVC pipeline")
    result, predictions = evaluate_test(test, pipeline)
    output_paths = _write_outputs(
        output_dir,
        Path(args.test_csv),
        result,
        predictions,
        selection,
        test_hash,
    )
    print(
        json.dumps(
            {
                "selection": selection,
                "test_hash": test_hash,
                "test_results": result,
                "verification": verify_saved_outputs(result, predictions),
                "output_paths": {
                    key: str(value) for key, value in output_paths.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
