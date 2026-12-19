"""Prepare the official FA-KES CSV for external dataset evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from research_v2.near_duplicate_detection import (
        find_candidate_pairs,
        jaccard_similarity,
        make_five_word_shingles,
    )
    from research_v2.prepare_dataset import normalize_text, sha256_file
except ModuleNotFoundError:
    from near_duplicate_detection import (
        find_candidate_pairs,
        jaccard_similarity,
        make_five_word_shingles,
    )
    from prepare_dataset import normalize_text, sha256_file


OFFICIAL_URL = "https://zenodo.org/records/2607278"
DOWNLOAD_URL = (
    "https://zenodo.org/records/2607278/files/"
    "FA-KES-Dataset.csv?download=1"
)
OFFICIAL_MD5 = "55d0ec452440a4ed46aac1e330b40e83"
EXPECTED_COLUMNS = [
    "unit_id",
    "article_title",
    "article_content",
    "source",
    "date",
    "location",
    "labels",
]
LABEL_MAPPING = {
    0: "fake",
    1: "credible",
}
DEFAULT_THRESHOLD = 0.80


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _class_distribution(frame: pd.DataFrame) -> dict[str, int]:
    return {
        str(label): int(count)
        for label, count in frame["label"].value_counts().sort_index().items()
    }


def _load_external(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="latin1")
    missing = [column for column in EXPECTED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"FA-KES CSV is missing columns: {missing}")
    frame = frame[EXPECTED_COLUMNS].copy()
    label_values = set(frame["labels"].dropna().unique())
    if not label_values or not label_values <= {0, 1}:
        raise ValueError(
            "FA-KES labels do not match official 0=fake / 1=credible mapping"
        )
    frame["external_article_id"] = [
        f"fa_kes_{source_row:06d}"
        for source_row in range(1, len(frame) + 1)
    ]
    frame["source_row"] = range(1, len(frame) + 1)
    frame["label"] = frame["labels"].astype(int)
    frame["original_article_content"] = frame["article_content"]
    frame["normalized_text"] = frame["article_content"].map(normalize_text)
    return frame


def _resolve_internal_duplicates(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    keep_ids: set[str] = set()
    conflicting_details: list[dict[str, Any]] = []
    same_label_groups = 0
    same_label_removed = 0
    conflicting_groups = 0
    conflicting_removed = 0

    for normalized_text, group in frame.groupby(
        "normalized_text", sort=False
    ):
        if len(group) == 1:
            keep_ids.add(group.iloc[0]["external_article_id"])
            continue
        labels = sorted(int(value) for value in group["label"].unique())
        if len(labels) > 1:
            conflicting_groups += 1
            conflicting_removed += len(group)
            conflicting_details.append(
                {
                    "normalized_text_sha256": hashlib.sha256(
                        normalized_text.encode("utf-8")
                    ).hexdigest(),
                    "external_article_ids": group[
                        "external_article_id"
                    ].tolist(),
                    "labels": labels,
                    "source_rows": group["source_row"].astype(int).tolist(),
                }
            )
            continue
        same_label_groups += 1
        ordered = group.sort_values("source_row", kind="stable")
        keep_ids.add(ordered.iloc[0]["external_article_id"])
        same_label_removed += len(ordered) - 1

    cleaned = frame[
        frame["external_article_id"].isin(keep_ids)
    ].copy()
    audit = {
        "exact_normalized_duplicate_groups": (
            same_label_groups + conflicting_groups
        ),
        "same_label_duplicate_groups": same_label_groups,
        "same_label_duplicate_rows_removed": same_label_removed,
        "conflicting_label_groups": conflicting_groups,
        "conflicting_label_rows_removed": conflicting_removed,
        "conflicting_label_group_details": conflicting_details,
    }
    return cleaned, audit


def _exact_overlap(
    external: pd.DataFrame,
    isot: pd.DataFrame,
) -> tuple[set[str], list[dict[str, Any]]]:
    isot_by_text: dict[str, list[str]] = {}
    for text, article_id in zip(
        isot["normalized_text"].astype(str),
        isot["article_id"].astype(str),
        strict=True,
    ):
        isot_by_text.setdefault(text, []).append(article_id)

    overlapping_ids: set[str] = set()
    pairs: list[dict[str, Any]] = []
    for _, row in external.iterrows():
        matches = isot_by_text.get(row["normalized_text"], [])
        if not matches:
            continue
        overlapping_ids.add(row["external_article_id"])
        for isot_id in matches:
            pairs.append(
                {
                    "external_article_id": row["external_article_id"],
                    "isot_article_id": isot_id,
                    "external_label": int(row["label"]),
                    "isot_label": int(
                        isot.loc[
                            isot["article_id"] == isot_id, "label"
                        ].iloc[0]
                    ),
                    "overlap_type": "exact_normalized_text",
                    "jaccard_similarity": 1.0,
                }
            )
    return overlapping_ids, pairs


def _near_overlap(
    external: pd.DataFrame,
    isot: pd.DataFrame,
    threshold: float,
) -> tuple[set[str], list[dict[str, Any]], int]:
    external_ids = external["external_article_id"].astype(str).tolist()
    isot_ids = isot["article_id"].astype(str).tolist()
    combined_shingles: dict[str, set[tuple[str, ...]]] = {}
    external_text = dict(
        zip(
            external_ids,
            external["normalized_text"].astype(str),
            strict=True,
        )
    )
    isot_text = dict(
        zip(
            isot_ids,
            isot["normalized_text"].astype(str),
            strict=True,
        )
    )
    for article_id, text in external_text.items():
        combined_shingles[article_id] = make_five_word_shingles(text)
    for article_id, text in isot_text.items():
        combined_shingles[article_id] = make_five_word_shingles(text)

    candidate_pairs = find_candidate_pairs(
        combined_shingles, threshold=threshold
    )
    external_id_set = set(external_ids)
    isot_id_set = set(isot_ids)
    cross_candidates = {
        pair
        for pair in candidate_pairs
        if (
            pair[0] in external_id_set and pair[1] in isot_id_set
        )
        or (
            pair[1] in external_id_set and pair[0] in isot_id_set
        )
    }

    verified: list[dict[str, Any]] = []
    affected: set[str] = set()
    for left_id, right_id in sorted(cross_candidates):
        if left_id in external_id_set:
            external_id = left_id
            isot_id = right_id
        else:
            external_id = right_id
            isot_id = left_id
        external_text_value = external_text[external_id]
        isot_text_value = isot_text[isot_id]
        if external_text_value == isot_text_value:
            continue
        similarity = jaccard_similarity(
            combined_shingles[external_id],
            combined_shingles[isot_id],
        )
        if similarity < threshold:
            continue
        affected.add(external_id)
        external_row = external.loc[
            external["external_article_id"] == external_id
        ].iloc[0]
        isot_row = isot.loc[isot["article_id"] == isot_id].iloc[0]
        verified.append(
            {
                "external_article_id": external_id,
                "isot_article_id": isot_id,
                "external_label": int(external_row["label"]),
                "isot_label": int(isot_row["label"]),
                "overlap_type": "near_duplicate",
                "jaccard_similarity": float(similarity),
            }
        )
    return affected, verified, len(cross_candidates)


def prepare_external_dataset(
    external_csv: Path,
    isot_csv: Path,
    output_dir: Path,
    threshold: float = DEFAULT_THRESHOLD,
    verify_checksum: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    start = time.perf_counter()
    external_csv = Path(external_csv)
    isot_csv = Path(isot_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_md5 = md5_file(external_csv)
    source_sha256 = sha256_file(external_csv)
    if verify_checksum and source_md5 != OFFICIAL_MD5:
        raise ValueError(
            f"FA-KES MD5 mismatch: expected {OFFICIAL_MD5}, got {source_md5}"
        )

    external = _load_external(external_csv)
    isot = pd.read_csv(isot_csv)
    required_isot = {"article_id", "label", "normalized_text"}
    missing_isot = required_isot - set(isot.columns)
    if missing_isot:
        raise ValueError(
            f"ISOT grouped dataset is missing columns: {sorted(missing_isot)}"
        )

    original_count = len(external)
    original_distribution = _class_distribution(external)
    original_body_count = int(
        external["article_content"].fillna("").astype(str).str.strip().ne("").sum()
    )
    body_word_counts = external["article_content"].fillna("").astype(str).str.split().map(len)

    internal, internal_audit = _resolve_internal_duplicates(external)
    exact_ids, exact_pairs = _exact_overlap(internal, isot)
    remaining = internal[
        ~internal["external_article_id"].isin(exact_ids)
    ].copy()
    near_ids, near_pairs, cross_candidate_count = _near_overlap(
        remaining, isot, threshold=threshold
    )
    prepared = remaining[
        ~remaining["external_article_id"].isin(near_ids)
    ].copy()

    prepared = prepared.sort_values(
        ["source_row"], kind="stable"
    ).reset_index(drop=True)
    output_columns = [
        "external_article_id",
        "source_row",
        "unit_id",
        "article_title",
        "article_content",
        "source",
        "date",
        "location",
        "label",
        "normalized_text",
    ]
    prepared = prepared[output_columns].copy()

    prepared_path = output_dir / "fa_kes_prepared.csv"
    overlap_path = output_dir / "fa_kes_overlap_pairs.csv"
    audit_path = output_dir / "fa_kes_audit.json"
    prepared.to_csv(prepared_path, index=False, encoding="utf-8")
    overlap_pairs = pd.DataFrame(exact_pairs + near_pairs)
    overlap_pairs.to_csv(overlap_path, index=False, encoding="utf-8")

    exact_external_ids = exact_ids
    near_external_ids = near_ids
    overlap_pair_count = len(exact_pairs) + len(near_pairs)
    audit = {
        "schema_version": 1,
        "source": {
            "official_record_url": OFFICIAL_URL,
            "official_download_url": DOWNLOAD_URL,
            "file_name": external_csv.name,
            "file_size_bytes": external_csv.stat().st_size,
            "official_md5": OFFICIAL_MD5,
            "actual_md5": source_md5,
            "checksum_verified": verify_checksum,
            "sha256": source_sha256,
            "provenance": (
                "Official Zenodo record 2607278 for FA-KES: "
                "A Fake News Dataset around the Syrian War."
            ),
            "label_mapping": {
                "0": "fake",
                "1": "credible",
                "documentation": (
                    "Official Zenodo record description states labels are "
                    "0 (fake) or 1 (credible)."
                ),
            },
        },
        "input": {
            "article_count": original_count,
            "class_distribution": original_distribution,
            "article_body_available_count": original_body_count,
            "article_body_missing_count": original_count - original_body_count,
            "article_body_word_count": {
                "minimum": int(body_word_counts.min()),
                "median": float(body_word_counts.median()),
                "maximum": int(body_word_counts.max()),
            },
            "columns": list(external.columns),
        },
        "normalization": {
            "function": "research_v2.prepare_dataset.normalize_text",
            "exact_same_function_used": True,
            "url_and_html_removed_before_punctuation": True,
            "reuters_datelines_removed": True,
            "reuters_identifiers_removed": True,
            "final_normalization_before_duplicate_detection": True,
        },
        "internal_duplicate_detection": internal_audit,
        "overlap_detection": {
            "isot_dataset": "research_v2/output/grouped_dataset.csv",
            "isot_article_count": len(isot),
            "threshold": threshold,
            "candidate_method": "exhaustive_prefix_filter",
            "candidate_method_exhaustive": True,
            "cross_dataset_candidate_pair_count": cross_candidate_count,
            "exact_normalized_overlap_pair_count": len(exact_pairs),
            "exact_normalized_overlap_article_count": len(exact_ids),
            "near_duplicate_overlap_pair_count": len(near_pairs),
            "near_duplicate_overlap_article_count": len(near_ids),
            "overlap_pair_count": overlap_pair_count,
            "overlap_article_count": len(exact_ids | near_ids),
            "exact_normalized_overlap_pairs": exact_pairs,
            "near_duplicate_overlap_pairs": near_pairs,
            "near_duplicate_pair_sample": near_pairs[:10],
        },
        "final": {
            "article_count": len(prepared),
            "class_distribution": _class_distribution(prepared),
            "external_article_id_unique": bool(
                prepared["external_article_id"].is_unique
            ),
            "normalized_text_empty_count": int(
                prepared["normalized_text"].str.strip().eq("").sum()
            ),
        },
        "execution_seconds": time.perf_counter() - start,
        "output_datasets": {
            "prepared": {
                "path": prepared_path.name,
                "sha256": sha256_file(prepared_path),
                "rows": len(prepared),
            },
            "overlap_pairs": {
                "path": overlap_path.name,
                "sha256": sha256_file(overlap_path),
                "rows": len(overlap_pairs),
            },
        },
    }
    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return prepared, audit


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Prepare official FA-KES CSV for external evaluation."
    )
    parser.add_argument(
        "--external-csv",
        type=Path,
        default=project_root / "external_data" / "FA-KES-Dataset.csv",
    )
    parser.add_argument(
        "--isot-csv",
        type=Path,
        default=project_root / "output" / "grouped_dataset.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "external_data",
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    prepared, audit = prepare_external_dataset(
        args.external_csv,
        args.isot_csv,
        args.output_dir,
        threshold=args.threshold,
    )
    print(
        json.dumps(
            {
                "input": audit["input"],
                "internal_duplicate_detection": (
                    audit["internal_duplicate_detection"]
                ),
                "overlap_detection": audit["overlap_detection"],
                "final": audit["final"],
                "execution_seconds": audit["execution_seconds"],
                "output_datasets": audit["output_datasets"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
