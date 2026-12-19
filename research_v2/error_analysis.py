"""Lightweight error analysis for the frozen LinearSVC pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


TOP_FEATURE_COUNT = 20
SAMPLE_PER_CATEGORY = 3


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_feature_weights(
    pipeline: Any,
    top_count: int = TOP_FEATURE_COUNT,
) -> pd.DataFrame:
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    features = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_.ravel()
    if classifier.classes_.tolist() != [0, 1]:
        raise ValueError("Expected LinearSVC classes [0, 1]")

    rows = []
    for feature, weight in zip(features, coefficients, strict=True):
        rows.append(
            {
                "feature": feature,
                "weight": float(weight),
                "class_direction": "1" if weight > 0 else "0",
                "absolute_weight": abs(float(weight)),
            }
        )
    frame = pd.DataFrame(rows)
    positive = frame.sort_values(
        ["weight", "feature"], ascending=[False, True], kind="stable"
    ).head(top_count)
    negative = frame.sort_values(
        ["weight", "feature"], ascending=[True, True], kind="stable"
    ).head(top_count)
    positive["rank_type"] = "strongest_positive"
    negative["rank_type"] = "strongest_negative"
    positive["rank"] = range(1, len(positive) + 1)
    negative["rank"] = range(1, len(negative) + 1)
    return pd.concat([positive, negative], ignore_index=True)


def _token_to_feature_ids(
    vectorizer: Any,
    text: str,
) -> tuple[list[str], list[int]]:
    analyzer = vectorizer.build_analyzer()
    tokens = analyzer(text)
    vocabulary = vectorizer.vocabulary_
    feature_ids = [vocabulary[token] for token in tokens if token in vocabulary]
    features = [token for token in tokens if token in vocabulary]
    return features, feature_ids


def vocabulary_coverage(
    vectorizer: Any,
    texts: pd.Series,
) -> dict[str, Any]:
    total_tokens = 0
    known_tokens = 0
    empty_analyzer_articles = 0
    article_results = []
    vocabulary = vectorizer.vocabulary_
    analyzer = vectorizer.build_analyzer()

    for text in texts.astype(str):
        tokens = analyzer(text)
        known = [token for token in tokens if token in vocabulary]
        total_tokens += len(tokens)
        known_tokens += len(known)
        if not tokens:
            empty_analyzer_articles += 1
        article_results.append(
            {
                "token_count": len(tokens),
                "known_token_count": len(known),
                "oov_token_count": len(tokens) - len(known),
                "oov_rate": (
                    (len(tokens) - len(known)) / len(tokens)
                    if tokens
                    else 1.0
                ),
            }
        )
    return {
        "article_count": len(texts),
        "total_analyzer_tokens": total_tokens,
        "known_analyzer_tokens": known_tokens,
        "oov_analyzer_tokens": total_tokens - known_tokens,
        "oov_rate": (
            (total_tokens - known_tokens) / total_tokens
            if total_tokens
            else 1.0
        ),
        "known_token_rate": (
            known_tokens / total_tokens if total_tokens else 0.0
        ),
        "empty_analyzer_article_count": empty_analyzer_articles,
        "article_results": article_results,
    }


def _top_influential_features(
    vectorizer: Any,
    classifier: Any,
    text: str,
    top_count: int = 10,
) -> list[dict[str, Any]]:
    feature_names = vectorizer.get_feature_names_out()
    features, feature_ids = _token_to_feature_ids(vectorizer, text)
    if not feature_ids:
        return []
    matrix = vectorizer.transform([text])
    row = matrix.tocsr()[0]
    coefficient = classifier.coef_.ravel()
    contributions = []
    for feature_id in set(feature_ids):
        tfidf_value = float(row[0, feature_id])
        weight = float(coefficient[feature_id])
        contributions.append(
            {
                "feature": str(feature_names[feature_id]),
                "tfidf_value": tfidf_value,
                "coefficient": weight,
                "contribution": tfidf_value * weight,
            }
        )
    contributions.sort(
        key=lambda item: (
            -abs(item["contribution"]),
            item["feature"],
        )
    )
    return contributions[:top_count]


def deterministic_error_samples(
    external: pd.DataFrame,
    predictions: pd.DataFrame,
    pipeline: Any,
    sample_per_category: int = SAMPLE_PER_CATEGORY,
) -> pd.DataFrame:
    merged = predictions.merge(
        external[
            [
                "external_article_id",
                "article_title",
                "source",
                "date",
                "location",
                "normalized_text",
            ]
        ],
        on="external_article_id",
        how="left",
        validate="one_to_one",
    )
    merged["category"] = (
        merged["true_label"].astype(str)
        + "->"
        + merged["predicted_label"].astype(str)
    )
    rows = []
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    for category in ("0->0", "0->1", "1->0", "1->1"):
        category_rows = merged[merged["category"] == category].sort_values(
            ["external_article_id"], kind="stable"
        )
        for _, row in category_rows.head(sample_per_category).iterrows():
            rows.append(
                {
                    "category": category,
                    "external_article_id": row["external_article_id"],
                    "true_label": int(row["true_label"]),
                    "predicted_label": int(row["predicted_label"]),
                    "article_title": row["article_title"],
                    "source": row["source"],
                    "date": row["date"],
                    "location": row["location"],
                    "text_preview": str(row["normalized_text"])[:400],
                    "top_features": _top_influential_features(
                        vectorizer,
                        classifier,
                        str(row["normalized_text"]),
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_error_report(
    pipeline: Any,
    isot_test: pd.DataFrame,
    external: pd.DataFrame,
    external_predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    feature_weights = extract_feature_weights(pipeline)
    isot_coverage = vocabulary_coverage(
        pipeline.named_steps["tfidf"],
        isot_test["normalized_text"],
    )
    external_coverage = vocabulary_coverage(
        pipeline.named_steps["tfidf"],
        external["normalized_text"],
    )
    samples = deterministic_error_samples(
        external,
        external_predictions,
        pipeline,
    )
    source_categories = external_predictions.merge(
        external[["external_article_id", "source", "location"]],
        on="external_article_id",
        how="left",
        validate="one_to_one",
    )
    source_categories["category"] = (
        source_categories["true_label"].astype(str)
        + "->"
        + source_categories["predicted_label"].astype(str)
    )
    source_category_counts = {
        str(source): {
            str(category): int(count)
            for category, count in source_frame["category"]
            .value_counts()
            .sort_index()
            .items()
        }
        for source, source_frame in source_categories.groupby(
            "source", sort=True
        )
    }

    report = {
        "model": {
            "artifact": "linear_svc_unigram.joblib",
            "class_direction": (
                "LinearSVC coefficient > 0 predicts class 1; "
                "coefficient < 0 predicts class 0."
            ),
            "intercept": float(
                pipeline.named_steps["classifier"].intercept_[0]
            ),
            "vocabulary_size": len(
                pipeline.named_steps["tfidf"].vocabulary_
            ),
        },
        "feature_weights": {
            "strongest_positive_count": TOP_FEATURE_COUNT,
            "strongest_negative_count": TOP_FEATURE_COUNT,
            "interpretation": (
                "A positive coefficient contributes toward class 1; "
                "a negative coefficient contributes toward class 0. "
                "The contribution for an article is TF-IDF value times "
                "coefficient. These are model weights, not calibrated probabilities."
            ),
        },
        "vocabulary_coverage": {
            "isot_test": {
                key: value
                for key, value in isot_coverage.items()
                if key != "article_results"
            },
            "fa_kes": {
                key: value
                for key, value in external_coverage.items()
                if key != "article_results"
            },
        },
        "confusion_category_counts": {
            str(category): int(count)
            for category, count in (
                external_predictions.assign(
                    category=(
                        external_predictions["true_label"].astype(str)
                        + "->"
                        + external_predictions["predicted_label"].astype(str)
                    )
                )
                .category.value_counts()
                .sort_index()
                .items()
            )
        },
        "source_category_counts": source_category_counts,
        "deterministic_error_samples": samples.to_dict("records"),
        "observed_evidence": [
            "ISOT reserved test accuracy was 98.63%, but FA-KES accuracy was 52.53%.",
            "FA-KES fake-class recall was 8.01%, with 333 fake articles predicted as credible.",
            "FA-KES prediction distribution was 62 fake and 709 credible.",
            "The fixed majority baseline was 53.05% accuracy.",
            "The external dataset is Syrian War focused, while ISOT is a different corpus.",
            "FA-KES labels are 0=fake and 1=credible, while ISOT labels derive from source partitions.",
            (
                "FA-KES source values are concentrated across publishers; "
                "source-category counts are included for inspection."
            ),
        ],
        "hypotheses": [
            "Publisher/source style may be encoded in wording and article templates.",
            "Political and Syrian War topics may differ from ISOT topic and source patterns.",
            "Reuters-style dateline removal and domain-specific boilerplate may shift vocabulary.",
            "FA-KES credibility labeling may differ from ISOT source-derived labeling.",
            "The 0.80 near-duplicate threshold may leave some residual near-duplicates.",
        ],
        "beginner_explanation": (
            "The model does not read facts. It learns which words are more "
            "common in the training class. A positive coefficient pushes a "
            "prediction toward class 1; a negative coefficient pushes toward "
            "class 0. The fitted vectorizer converts text to TF-IDF numbers. "
            "A feature contribution is TF-IDF value times coefficient. "
            "This is an explanation of the model's text pattern, not proof "
            "that an article is true or false."
        ),
        "limitations": [
            "Feature weights show association, not causation.",
            "LinearSVC scores are not calibrated probabilities.",
            "The 0.80 near-duplicate threshold is an approximate overlap control.",
            "The analysis does not establish a single cause of generalization failure.",
        ],
    }
    return feature_weights, samples, report


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Analyze frozen LinearSVC errors and feature weights."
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
    pipeline = joblib.load(args.artifact)
    isot_test = pd.read_csv(project_root / "output" / "test.csv")
    external = pd.read_csv(
        project_root / "external_data" / "fa_kes_prepared.csv"
    )
    external_predictions = pd.read_csv(
        project_root / "external_data" / "external_predictions.csv"
    )
    feature_weights, samples, report = build_error_report(
        pipeline,
        isot_test,
        external,
        external_predictions,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_path = output_dir / "feature_weights.csv"
    report_path = output_dir / "error_analysis_report.json"
    feature_weights.to_csv(feature_path, index=False)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "feature_weight_rows": len(feature_weights),
                "vocabulary_coverage": report["vocabulary_coverage"],
                "confusion_category_counts": (
                    report["confusion_category_counts"]
                ),
                "sample_rows": len(samples),
                "feature_weights_path": str(feature_path),
                "report_path": str(report_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
