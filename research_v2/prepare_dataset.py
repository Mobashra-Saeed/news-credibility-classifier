"""Prepare the original ISOT CSVs for a research-grade experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import string
from pathlib import Path
from typing import Any

import pandas as pd


REQUIRED_COLUMNS = ["title", "text", "subject", "date"]
SOURCE_CONFIG = {
    "Fake.csv": {"label": 0, "source_key": "fake"},
    "True.csv": {"label": 1, "source_key": "true"},
}

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
HTML_PATTERN = re.compile(r"<[^>]*>")
BRACKET_PATTERN = re.compile(r"\[.*?\]")
REUTERS_DATELINE_PATTERN = re.compile(
    r"^\s*.{0,60}?\(reuters\)\s*(?:-|–|—|�)\s*", flags=re.IGNORECASE
)
REUTERS_IDENTIFIER_PATTERN = re.compile(
    r"\(reuters\)|\breuters\b", flags=re.IGNORECASE
)
WHITESPACE_PATTERN = re.compile(r"\s+")
NON_WORD_PATTERN = re.compile(r"\W")
PUNCTUATION_PATTERN = re.compile(r"[%s]" % re.escape(string.punctuation))
DIGIT_TOKEN_PATTERN = re.compile(r"\w*\d\w*")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remove_urls_and_html(text: str) -> str:
    text = URL_PATTERN.sub(" ", text)
    return HTML_PATTERN.sub(" ", text)


def remove_reuters_dateline(text: str) -> str:
    return REUTERS_DATELINE_PATTERN.sub("", text, count=1)


def remove_reuters_identifiers(text: str) -> str:
    return REUTERS_IDENTIFIER_PATTERN.sub(" ", text)


def final_text_normalization(text: str) -> str:
    text = text.lower()
    text = BRACKET_PATTERN.sub(" ", text)
    text = NON_WORD_PATTERN.sub(" ", text)
    text = PUNCTUATION_PATTERN.sub("", text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = DIGIT_TOKEN_PATTERN.sub("", text)
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def normalize_text(text: str) -> str:
    text = remove_urls_and_html(text)
    text = remove_reuters_dateline(text)
    text = remove_reuters_identifiers(text)
    return final_text_normalization(text)


def _operation(
    name: str,
    before: int,
    after: int,
    *,
    removed: int | None = None,
    changed: int | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "name": name,
        "before": before,
        "after": after,
        "removed": before - after if removed is None else removed,
    }
    if changed is not None:
        result["changed"] = changed
    if details:
        result["details"] = details
    return result


def _load_source(path: Path, label: int, source_key: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=True)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")

    frame = frame[REQUIRED_COLUMNS].copy()
    frame["article_id"] = [
        f"{source_key}_{source_row:06d}"
        for source_row in range(1, len(frame) + 1)
    ]
    frame["source_dataset"] = path.name
    frame["source_row"] = range(1, len(frame) + 1)
    frame["source_order"] = 0 if source_key == "fake" else 1
    frame["label"] = label
    frame["original_text"] = frame["text"]
    return frame


def prepare_dataset(
    fake_csv: Path, true_csv: Path, output_dir: Path
) -> tuple[pd.DataFrame, dict[str, Any]]:
    fake_csv = Path(fake_csv)
    true_csv = Path(true_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_paths = {"Fake.csv": fake_csv, "True.csv": true_csv}
    source_hashes = {
        filename: sha256_file(path) for filename, path in source_paths.items()
    }

    fake = _load_source(fake_csv, label=0, source_key="fake")
    true = _load_source(true_csv, label=1, source_key="true")
    combined = pd.concat([fake, true], ignore_index=True)

    operations: list[dict[str, Any]] = []
    raw_count = len(combined)
    operations.append(
        _operation(
            "load_original_datasets",
            raw_count,
            raw_count,
            removed=0,
            details={
                "Fake.csv": len(fake),
                "True.csv": len(true),
            },
        )
    )

    null_text_count = combined["text"].isna().sum()
    combined = combined.dropna(subset=["text"]).copy()
    operations.append(
        _operation(
            "remove_null_text",
            raw_count,
            len(combined),
            removed=int(null_text_count),
        )
    )

    before_blank = len(combined)
    blank_text_count = combined["text"].astype(str).str.strip().eq("").sum()
    combined = combined[
        combined["text"].astype(str).str.strip().ne("")
    ].copy()
    operations.append(
        _operation(
            "remove_blank_text",
            before_blank,
            len(combined),
            removed=int(blank_text_count),
        )
    )

    before_urls_html = len(combined)
    cleaned_urls_html = combined["text"].map(remove_urls_and_html)
    url_html_changed = int(cleaned_urls_html.ne(combined["text"]).sum())
    combined["text"] = cleaned_urls_html
    operations.append(
        _operation(
            "remove_urls_and_html_before_punctuation",
            before_urls_html,
            len(combined),
            removed=0,
            changed=url_html_changed,
        )
    )

    before_dateline = len(combined)
    cleaned_dateline = combined["text"].map(remove_reuters_dateline)
    dateline_changed = int(cleaned_dateline.ne(combined["text"]).sum())
    combined["text"] = cleaned_dateline
    operations.append(
        _operation(
            "remove_reuters_datelines",
            before_dateline,
            len(combined),
            removed=0,
            changed=dateline_changed,
        )
    )

    before_identifier = len(combined)
    cleaned_identifier = combined["text"].map(remove_reuters_identifiers)
    identifier_changed = int(cleaned_identifier.ne(combined["text"]).sum())
    combined["text"] = cleaned_identifier
    operations.append(
        _operation(
            "remove_explicit_reuters_identifiers",
            before_identifier,
            len(combined),
            removed=0,
            changed=identifier_changed,
        )
    )

    before_final = len(combined)
    final_normalized = combined["text"].map(final_text_normalization)
    final_changed = int(final_normalized.ne(combined["text"]).sum())
    combined["normalized_text"] = final_normalized
    operations.append(
        _operation(
            "final_text_normalization",
            before_final,
            len(combined),
            removed=0,
            changed=final_changed,
        )
    )

    before_empty = len(combined)
    empty_after_preprocessing = combined["normalized_text"].str.strip().eq("").sum()
    combined = combined[
        combined["normalized_text"].str.strip().ne("")
    ].copy()
    operations.append(
        _operation(
            "remove_empty_after_preprocessing",
            before_empty,
            len(combined),
            removed=int(empty_after_preprocessing),
        )
    )

    duplicate_groups = combined.groupby("normalized_text", sort=False)
    duplicate_group_count = 0
    same_label_duplicate_groups = 0
    same_label_duplicate_rows_removed = 0
    conflicting_label_groups = 0
    conflicting_label_rows_removed = 0
    conflicting_details: list[dict[str, Any]] = []
    keep_ids: set[str] = set()

    for normalized_text, group in duplicate_groups:
        if len(group) < 2:
            keep_ids.add(group.iloc[0]["article_id"])
            continue

        duplicate_group_count += 1
        labels = sorted(int(value) for value in group["label"].unique())
        if len(labels) > 1:
            conflicting_label_groups += 1
            conflicting_label_rows_removed += len(group)
            conflicting_details.append(
                {
                    "normalized_text_sha256": hashlib.sha256(
                        normalized_text.encode("utf-8")
                    ).hexdigest(),
                    "article_ids": group["article_id"].tolist(),
                    "labels": labels,
                    "source_datasets": sorted(
                        group["source_dataset"].unique().tolist()
                    ),
                    "source_rows": group["source_row"].astype(int).tolist(),
                    "row_count": len(group),
                }
            )
            continue

        same_label_duplicate_groups += 1
        ordered = group.sort_values(
            ["source_order", "source_row"], kind="stable"
        )
        keep_ids.add(ordered.iloc[0]["article_id"])
        same_label_duplicate_rows_removed += len(ordered) - 1

    before_duplicates = len(combined)
    combined = combined[combined["article_id"].isin(keep_ids)].copy()
    operations.append(
        _operation(
            "detect_exact_normalized_duplicates",
            before_duplicates,
            len(combined),
            removed=(
                same_label_duplicate_rows_removed
                + conflicting_label_rows_removed
            ),
            details={
                "duplicate_group_count": duplicate_group_count,
                "same_label_duplicate_groups": same_label_duplicate_groups,
                "same_label_duplicate_rows_removed": (
                    same_label_duplicate_rows_removed
                ),
                "conflicting_label_groups": conflicting_label_groups,
                "conflicting_label_rows_removed": (
                    conflicting_label_rows_removed
                ),
            },
        )
    )

    combined = combined.sort_values(
        ["source_order", "source_row"], kind="stable"
    ).reset_index(drop=True)
    output_columns = [
        "article_id",
        "source_dataset",
        "source_row",
        "title",
        "original_text",
        "subject",
        "date",
        "label",
        "normalized_text",
    ]
    cleaned = combined[output_columns].copy()

    cleaned_path = output_dir / "cleaned_dataset.csv"
    audit_path = output_dir / "dataset_audit.json"
    cleaned.to_csv(cleaned_path, index=False, encoding="utf-8")
    cleaned_sha256 = sha256_file(cleaned_path)

    class_distribution = {
        str(label): int(count)
        for label, count in cleaned["label"].value_counts().sort_index().items()
    }

    audit: dict[str, Any] = {
        "schema_version": 1,
        "source_datasets": {
            "Fake.csv": {
                "sha256": source_hashes["Fake.csv"],
                "raw_rows": len(fake),
                "label": 0,
            },
            "True.csv": {
                "sha256": source_hashes["True.csv"],
                "raw_rows": len(true),
                "label": 1,
            },
        },
        "output_dataset": {
            "path": cleaned_path.name,
            "sha256": cleaned_sha256,
            "rows": len(cleaned),
        },
        "feature_schema": {
            "predictive_feature_columns": ["normalized_text"],
            "excluded_predictive_columns": [
                "article_id",
                "source_dataset",
                "source_row",
                "title",
                "original_text",
                "subject",
                "date",
                "label",
            ],
            "audit_metadata_columns": [
                "article_id",
                "source_dataset",
                "source_row",
                "title",
                "original_text",
                "subject",
                "date",
                "label",
            ],
        },
        "operations": operations,
        "duplicate_detection": {
            "exact_normalized_duplicate_groups": duplicate_group_count,
            "same_label_duplicate_groups": same_label_duplicate_groups,
            "same_label_duplicate_rows_removed": (
                same_label_duplicate_rows_removed
            ),
            "conflicting_label_groups": conflicting_label_groups,
            "conflicting_label_rows_removed": (
                conflicting_label_rows_removed
            ),
            "conflicting_label_group_details": conflicting_details,
        },
        "class_distribution": class_distribution,
        "remaining_article_count": len(cleaned),
        "article_id": {
            "scheme": "fake_NNNNNN / true_NNNNNN",
            "unique": bool(cleaned["article_id"].is_unique),
            "count": len(cleaned["article_id"]),
        },
    }

    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return cleaned, audit


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Prepare original ISOT CSVs for research_v2."
    )
    parser.add_argument(
        "--fake-csv",
        type=Path,
        default=project_root / "Fake.csv",
    )
    parser.add_argument(
        "--true-csv",
        type=Path,
        default=project_root / "True.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cleaned, audit = prepare_dataset(
        args.fake_csv, args.true_csv, args.output_dir
    )
    print(
        json.dumps(
            {
                "output_dataset": audit["output_dataset"],
                "class_distribution": audit["class_distribution"],
                "duplicate_detection": audit["duplicate_detection"],
                "remaining_article_count": audit["remaining_article_count"],
                "article_id_unique": audit["article_id"]["unique"],
                "cleaned_rows": len(cleaned),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
