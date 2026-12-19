"""Train and validate research_v2 models without using the test partition."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import LinearSVC


RANDOM_SEED = 42
FEATURE_COLUMN = "normalized_text"
TARGET_COLUMN = "label"
SELECTION_RULE = "highest validation macro_f1; ties by higher weighted_f1, then lower training duration, then experiment_id"
EXPERIMENTS = [
    {
        "experiment_id": "dummy_majority",
        "model_name": "DummyClassifier",
        "model": DummyClassifier(strategy="most_frequent", random_state=RANDOM_SEED),
        "vectorizer": None,
    },
    {
        "experiment_id": "lr_unigram",
        "model_name": "LogisticRegression",
        "model": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_SEED,
        ),
        "vectorizer": TfidfVectorizer(),
    },
    {
        "experiment_id": "gbc_unigram",
        "model_name": "GradientBoostingClassifier",
        "model": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=4,
            subsample=0.8,
            random_state=RANDOM_SEED,
        ),
        "vectorizer": TfidfVectorizer(),
    },
    {
        "experiment_id": "linear_svc_unigram",
        "model_name": "LinearSVC",
        "model": LinearSVC(
            C=1.0,
            loss="squared_hinge",
            dual="auto",
            random_state=RANDOM_SEED,
        ),
        "vectorizer": TfidfVectorizer(),
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_inputs(train: pd.DataFrame, validation: pd.DataFrame) -> None:
    required = {FEATURE_COLUMN, TARGET_COLUMN, "article_id", "duplicate_group_id"}
    missing_train = required - set(train.columns)
    missing_validation = required - set(validation.columns)
    if missing_train or missing_validation:
        raise ValueError(
            f"Missing required columns: train={missing_train}, "
            f"validation={missing_validation}"
        )
    if not train["article_id"].is_unique or not validation["article_id"].is_unique:
        raise ValueError("Article IDs must be unique within each partition")
    if set(train["article_id"]) & set(validation["article_id"]):
        raise ValueError("Article ID overlap between train and validation")
    if set(train["duplicate_group_id"]) & set(validation["duplicate_group_id"]):
        raise ValueError("Duplicate group overlap between train and validation")
    if set(train["normalized_text"]) & set(validation["normalized_text"]):
        raise ValueError("Exact normalized text overlap between train and validation")
    if set(train[TARGET_COLUMN]) != {0, 1} or set(validation[TARGET_COLUMN]) != {0, 1}:
        raise ValueError("Train and validation must contain both classes")


def verify_preflight(
    train_path: Path,
    validation_path: Path,
    test_path: Path,
    manifest_path: Path,
    pairs_path: Path,
    split_audit_path: Path,
) -> dict[str, Any]:
    """Verify hashes and independently recompute primary isolation checks."""
    train_path = Path(train_path)
    validation_path = Path(validation_path)
    test_path = Path(test_path)
    manifest_path = Path(manifest_path)
    pairs_path = Path(pairs_path)
    audit = json.loads(Path(split_audit_path).read_text(encoding="utf-8"))

    actual_hashes = {
        "train": sha256_file(train_path),
        "validation": sha256_file(validation_path),
        "test": sha256_file(test_path),
    }
    reported_hashes = {
        "train": audit["output_datasets"]["train"]["sha256"],
        "validation": audit["output_datasets"]["validation"]["sha256"],
        "test": audit["output_datasets"]["test"]["sha256"],
    }
    if actual_hashes != reported_hashes:
        raise ValueError(
            "Training or validation dataset hash does not match split_audit.json"
        )

    train = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)
    test = pd.read_csv(test_path)
    manifest = pd.read_csv(manifest_path)
    pairs = pd.read_csv(pairs_path)
    assignment = dict(
        zip(manifest["article_id"], manifest["partition"], strict=True)
    )

    pair_crossings = []
    for _, pair in pairs.iterrows():
        left_id = pair["article_id_a"]
        right_id = pair["article_id_b"]
        left_partition = assignment.get(left_id)
        right_partition = assignment.get(right_id)
        if (
            left_partition in {"train", "validation", "test"}
            and right_partition in {"train", "validation", "test"}
            and left_partition != right_partition
        ):
            pair_crossings.append(
                {
                    "article_id_a": left_id,
                    "article_id_b": right_id,
                    "partition_a": left_partition,
                    "partition_b": right_partition,
                    "jaccard_similarity": float(
                        pair["jaccard_similarity"]
                    ),
                }
            )

    partitions = {
        "train": train,
        "validation": validation,
        "test": test,
    }
    overlap = {
        "article_overlap": {},
        "duplicate_group_overlap": {},
        "exact_normalized_text_overlap": {},
    }
    for left_index, left in enumerate(("train", "validation", "test")):
        for right in ("train", "validation", "test")[left_index + 1 :]:
            overlap["article_overlap"][f"{left}-{right}"] = len(
                set(partitions[left]["article_id"])
                & set(partitions[right]["article_id"])
            )
            overlap["duplicate_group_overlap"][f"{left}-{right}"] = len(
                set(partitions[left]["duplicate_group_id"])
                & set(partitions[right]["duplicate_group_id"])
            )
            overlap["exact_normalized_text_overlap"][f"{left}-{right}"] = len(
                set(partitions[left]["normalized_text"])
                & set(partitions[right]["normalized_text"])
            )

    isolation = {
        **overlap,
        "verified_pair_crossings": pair_crossings,
    }
    failures = [
        name
        for name, value in isolation.items()
        if (
            any(value.values())
            if isinstance(value, dict) and name != "verified_pair_crossings"
            else len(value)
        )
        != 0
    ]
    if failures:
        raise AssertionError(
            f"Primary partition isolation failed: {failures}"
        )
    return {
        "dataset_hashes": actual_hashes,
        "isolation": isolation,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
    }


def _build_pipeline(experiment: dict[str, Any]) -> Pipeline:
    vectorizer = experiment["vectorizer"]
    if vectorizer is None:
        return Pipeline([("classifier", experiment["model"])])
    return Pipeline(
        [
            ("tfidf", vectorizer),
            ("classifier", experiment["model"]),
        ]
    )


def _metric_record(
    y_true: pd.Series,
    y_pred: np.ndarray,
    *,
    training_seconds: float,
    inference_seconds: float,
    vocabulary_size: int,
    pipeline: Pipeline,
    experiment_id: str,
    model_name: str,
) -> dict[str, Any]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {
        "experiment_id": experiment_id,
        "model_name": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": {
            "0": float(precision[0]),
            "1": float(precision[1]),
        },
        "recall": {
            "0": float(recall[0]),
            "1": float(recall[1]),
        },
        "f1": {
            "0": float(f1[0]),
            "1": float(f1[1]),
        },
        "support": {
            "0": int(support[0]),
            "1": int(support[1]),
        },
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=[0, 1], average="macro")
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=[0, 1], average="weighted")
        ),
        "confusion_matrix": {
            "labels": [0, 1],
            "matrix": matrix,
        },
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "vocabulary_size": vocabulary_size,
        "model_parameters": pipeline.named_steps["classifier"].get_params(),
        "tfidf_parameters": (
            pipeline.named_steps["tfidf"].get_params()
            if "tfidf" in pipeline.named_steps
            else None
        ),
    }


def run_experiments(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Pipeline]]:
    _validate_inputs(train, validation)
    x_train = train[FEATURE_COLUMN]
    y_train = train[TARGET_COLUMN]
    x_validation = validation[FEATURE_COLUMN]
    y_validation = validation[TARGET_COLUMN]

    results = []
    fitted = {}
    for experiment in EXPERIMENTS:
        pipeline = _build_pipeline(experiment)
        start = time.perf_counter()
        pipeline.fit(x_train, y_train)
        training_seconds = time.perf_counter() - start

        start = time.perf_counter()
        predictions = pipeline.predict(x_validation)
        inference_seconds = time.perf_counter() - start

        vocabulary_size = (
            len(pipeline.named_steps["tfidf"].vocabulary_)
            if "tfidf" in pipeline.named_steps
            else 0
        )
        record = _metric_record(
            y_validation,
            predictions,
            training_seconds=training_seconds,
            inference_seconds=inference_seconds,
            vocabulary_size=vocabulary_size,
            pipeline=pipeline,
            experiment_id=experiment["experiment_id"],
            model_name=experiment["model_name"],
        )
        results.append(record)
        fitted[experiment["experiment_id"]] = pipeline
    return results, fitted


def select_best_model(results: list[dict[str, Any]]) -> str:
    """Apply the documented validation macro-F1 selection rule."""
    ordered = sorted(
        results,
        key=lambda row: (
            -row["macro_f1"],
            -row["weighted_f1"],
            row["training_seconds"],
            row["experiment_id"],
        ),
    )
    return ordered[0]["experiment_id"]


def _environment_metadata() -> dict[str, Any]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def _write_outputs(
    output_dir: Path,
    train_path: Path,
    validation_path: Path,
    results: list[dict[str, Any]],
    fitted: dict[str, Pipeline],
    selected_id: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = output_dir / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    for experiment_id, pipeline in fitted.items():
        joblib.dump(
            pipeline,
            artifact_dir / f"{experiment_id}.joblib",
        )

    results_payload = {
        "selection_rule": SELECTION_RULE,
        "selected_experiment_id": selected_id,
        "results": results,
    }
    validation_path_output = output_dir / "validation_results.json"
    validation_path_output.write_text(
        json.dumps(
            results_payload,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    comparison = pd.DataFrame(
        [
            {
                "experiment_id": row["experiment_id"],
                "model_name": row["model_name"],
                "accuracy": row["accuracy"],
                "macro_f1": row["macro_f1"],
                "weighted_f1": row["weighted_f1"],
                "precision_0": row["precision"]["0"],
                "recall_0": row["recall"]["0"],
                "f1_0": row["f1"]["0"],
                "precision_1": row["precision"]["1"],
                "recall_1": row["recall"]["1"],
                "f1_1": row["f1"]["1"],
                "training_seconds": row["training_seconds"],
                "inference_seconds": row["inference_seconds"],
                "vocabulary_size": row["vocabulary_size"],
            }
            for row in results
        ]
    )
    comparison_path = output_dir / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    metadata = {
        "random_seed": RANDOM_SEED,
        "selection_rule": SELECTION_RULE,
        "selected_experiment_id": selected_id,
        "test_partition_used": False,
        "dataset_hashes": {
            "train": sha256_file(train_path),
            "validation": sha256_file(validation_path),
        },
        "environment": _environment_metadata(),
        "experiments": [
            {
                "experiment_id": row["experiment_id"],
                "model_name": row["model_name"],
                "model_parameters": row["model_parameters"],
                "tfidf_parameters": row["tfidf_parameters"],
            }
            for row in results
        ],
        "feature_policy": {
            "predictive_feature_column": FEATURE_COLUMN,
            "target_column": TARGET_COLUMN,
            "excluded_columns": [
                "article_id",
                "source_dataset",
                "source_row",
                "title",
                "original_text",
                "subject",
                "date",
                "duplicate_group_id",
                "duplicate_group_size",
                "is_mixed_label_group",
            ],
        },
    }
    metadata_path = output_dir / "experiment_metadata.json"
    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    artifact_hashes = {
        path.name: sha256_file(path)
        for path in sorted(artifact_dir.glob("*.joblib"))
    }
    metadata["artifact_hashes"] = artifact_hashes
    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "validation_results": validation_path_output,
        "model_comparison": comparison_path,
        "experiment_metadata": metadata_path,
        "artifact_dir": artifact_dir,
        "artifact_hashes": artifact_hashes,
    }


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train research_v2 models using train and validation only."
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=project_root / "output" / "train.csv",
    )
    parser.add_argument(
        "--validation-csv",
        type=Path,
        default=project_root / "output" / "validation.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "output",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    train_path = Path(args.train_csv)
    validation_path = Path(args.validation_csv)
    project_root = Path(__file__).resolve().parent
    preflight = verify_preflight(
        train_path,
        validation_path,
        project_root / "output" / "test.csv",
        project_root / "output" / "split_manifest.csv",
        project_root / "output" / "near_duplicate_pairs.csv",
        project_root / "output" / "split_audit.json",
    )
    train = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)
    results, fitted = run_experiments(train, validation)
    selected_id = select_best_model(results)
    output_paths = _write_outputs(
        Path(args.output_dir),
        train_path,
        validation_path,
        results,
        fitted,
        selected_id,
    )
    print(
        json.dumps(
            {
                "selected_experiment_id": selected_id,
                "preflight": preflight,
                "results": results,
                "output_paths": {
                    key: str(value)
                    for key, value in output_paths.items()
                    if key != "artifact_hashes"
                },
                "artifact_hashes": output_paths["artifact_hashes"],
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
