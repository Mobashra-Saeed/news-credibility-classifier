"""Deterministic near-duplicate detection for the Phase 2.1 dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


REQUIRED_COLUMNS = {
    "article_id",
    "label",
    "normalized_text",
}
DEFAULT_THRESHOLD = 0.80
DEFAULT_SHINGLE_SIZE = 5
PAIR_SAMPLE_SIZE = 10
PAIR_COLUMNS = [
    "article_id_a",
    "article_id_b",
    "label_a",
    "label_b",
    "source_dataset_a",
    "source_dataset_b",
    "source_row_a",
    "source_row_b",
    "jaccard_similarity",
    "same_label",
    "normalized_text_a",
    "normalized_text_b",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_five_word_shingles(
    normalized_text: str, shingle_size: int = DEFAULT_SHINGLE_SIZE
) -> set[tuple[str, ...]]:
    """Create overlapping word shingles; texts shorter than the size are empty."""
    if shingle_size < 1:
        raise ValueError("shingle_size must be at least 1")
    tokens = normalized_text.split()
    if len(tokens) < shingle_size:
        return set()
    return {
        tuple(tokens[index : index + shingle_size])
        for index in range(len(tokens) - shingle_size + 1)
    }


def jaccard_similarity(
    left: set[tuple[str, ...]], right: set[tuple[str, ...]]
) -> float:
    """Calculate exact Jaccard similarity."""
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _validate_frame(frame: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Input dataset is missing columns: {sorted(missing)}")
    if not frame["article_id"].is_unique:
        raise ValueError("article_id values must be unique")
    if frame["article_id"].isna().any():
        raise ValueError("article_id values cannot be null")
    if frame["normalized_text"].isna().any():
        raise ValueError("normalized_text values cannot be null")


def _prefix_length(shingle_count: int, threshold: float) -> int:
    """Return the exact prefix length used for Jaccard prefix filtering."""
    return shingle_count - math.ceil(threshold * shingle_count) + 1


def find_candidate_pairs(
    article_shingles: dict[str, set[tuple[str, ...]]],
    threshold: float = DEFAULT_THRESHOLD,
) -> set[tuple[str, str]]:
    """Generate exhaustive prefix-filtered candidates without all-pairs scanning.

    The global lexical shingle order and prefix length are deterministic.
    For Jaccard threshold t, a pair with similarity >= t has intersecting
    prefixes, so this method does not miss qualifying pairs.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be greater than 0 and at most 1")

    shingle_counts = {
        article_id: len(shingles)
        for article_id, shingles in article_shingles.items()
    }
    inverted_prefixes: dict[tuple[str, ...], list[str]] = defaultdict(list)

    for article_id in sorted(article_shingles):
        shingles = article_shingles[article_id]
        if not shingles:
            continue
        ordered = sorted(shingles)
        prefix_length = _prefix_length(len(ordered), threshold)
        for shingle in ordered[:prefix_length]:
            inverted_prefixes[shingle].append(article_id)

    candidates: set[tuple[str, str]] = set()
    for article_ids in inverted_prefixes.values():
        if len(article_ids) < 2:
            continue
        article_ids.sort()
        for left_index, left_id in enumerate(article_ids):
            left_count = shingle_counts[left_id]
            for right_id in article_ids[left_index + 1 :]:
                right_count = shingle_counts[right_id]
                if (
                    min(left_count, right_count)
                    / max(left_count, right_count)
                    < threshold
                ):
                    continue
                candidates.add((left_id, right_id))
    return candidates


def verify_candidate_pairs(
    article_shingles: dict[str, set[tuple[str, ...]]],
    candidates: Iterable[tuple[str, str]],
    threshold: float = DEFAULT_THRESHOLD,
) -> list[tuple[str, str, float]]:
    """Calculate exact Jaccard similarity for candidate pairs."""
    verified: list[tuple[str, str, float]] = []
    for left_id, right_id in sorted(candidates):
        similarity = jaccard_similarity(
            article_shingles[left_id], article_shingles[right_id]
        )
        if similarity >= threshold:
            verified.append((left_id, right_id, similarity))
    return verified


class _UnionFind:
    def __init__(self, article_ids: Iterable[str]) -> None:
        self.parent = {article_id: article_id for article_id in article_ids}

    def find(self, article_id: str) -> str:
        parent = self.parent[article_id]
        if parent != article_id:
            self.parent[article_id] = self.find(parent)
        return self.parent[article_id]

    def union(self, left_id: str, right_id: str) -> None:
        left_root = self.find(left_id)
        right_root = self.find(right_id)
        if left_root == right_root:
            return
        if left_root < right_root:
            self.parent[right_root] = left_root
        else:
            self.parent[left_root] = right_root


def _components(
    article_ids: list[str], verified_pairs: list[tuple[str, str, float]]
) -> list[list[str]]:
    union_find = _UnionFind(article_ids)
    for left_id, right_id, _ in verified_pairs:
        union_find.union(left_id, right_id)

    grouped: dict[str, list[str]] = defaultdict(list)
    for article_id in sorted(article_ids):
        grouped[union_find.find(article_id)].append(article_id)
    return sorted((sorted(members) for members in grouped.values()))


def detect_near_duplicates(
    frame: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
    shingle_size: int = DEFAULT_SHINGLE_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Detect, verify and group near-duplicates while preserving every article."""
    _validate_frame(frame)
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be greater than 0 and at most 1")
    if shingle_size < 1:
        raise ValueError("shingle_size must be at least 1")

    article_ids = frame["article_id"].astype(str).tolist()
    article_shingles = {
        article_id: make_five_word_shingles(
            normalized_text, shingle_size=shingle_size
        )
        for article_id, normalized_text in zip(
            article_ids, frame["normalized_text"].astype(str), strict=True
        )
    }
    empty_shingle_ids = {
        article_id
        for article_id, shingles in article_shingles.items()
        if not shingles
    }

    candidates = find_candidate_pairs(article_shingles, threshold=threshold)
    verified = verify_candidate_pairs(
        article_shingles, candidates, threshold=threshold
    )
    components = _components(article_ids, verified)

    group_mapping: dict[str, str] = {}
    group_size_mapping: dict[str, int] = {}
    mixed_group_mapping: dict[str, bool] = {}
    component_info: list[dict[str, Any]] = []
    labels_by_id = dict(
        zip(
            article_ids,
            frame["label"].astype(int).tolist(),
            strict=True,
        )
    )

    for group_number, members in enumerate(components, start=1):
        group_id = f"dup_group_{group_number:06d}"
        labels = sorted({labels_by_id[member] for member in members})
        is_mixed = len(labels) > 1
        for member in members:
            group_mapping[member] = group_id
            group_size_mapping[member] = len(members)
            mixed_group_mapping[member] = is_mixed
        component_info.append(
            {
                "duplicate_group_id": group_id,
                "article_ids": members,
                "group_size": len(members),
                "labels": labels,
                "is_mixed_label": is_mixed,
            }
        )

    grouped = frame.copy()
    grouped["duplicate_group_id"] = grouped["article_id"].map(group_mapping)
    grouped["duplicate_group_size"] = grouped["article_id"].map(
        group_size_mapping
    )
    grouped["is_mixed_label_group"] = grouped["article_id"].map(
        mixed_group_mapping
    )

    metadata_by_id = frame.set_index("article_id", drop=False)
    pair_rows: list[dict[str, Any]] = []
    for left_id, right_id, similarity in verified:
        left = metadata_by_id.loc[left_id]
        right = metadata_by_id.loc[right_id]
        pair_rows.append(
            {
                "article_id_a": left_id,
                "article_id_b": right_id,
                "label_a": int(left["label"]),
                "label_b": int(right["label"]),
                "source_dataset_a": left["source_dataset"],
                "source_dataset_b": right["source_dataset"],
                "source_row_a": int(left["source_row"]),
                "source_row_b": int(right["source_row"]),
                "jaccard_similarity": similarity,
                "same_label": int(left["label"]) == int(right["label"]),
                "normalized_text_a": left["normalized_text"],
                "normalized_text_b": right["normalized_text"],
            }
        )
    pair_frame = pd.DataFrame(pair_rows, columns=PAIR_COLUMNS)

    affected_ids = {
        article_id
        for left_id, right_id, _ in verified
        for article_id in (left_id, right_id)
    }
    duplicate_components = [
        component for component in component_info if component["group_size"] > 1
    ]
    mixed_components = [
        component
        for component in duplicate_components
        if component["is_mixed_label"]
    ]
    audit = {
        "input_article_count": len(frame),
        "output_article_count": len(grouped),
        "candidate_pair_count": len(candidates),
        "verified_near_duplicate_pair_count": len(verified),
        "affected_article_count": len(affected_ids),
        "duplicate_group_count": len(duplicate_components),
        "singleton_group_count": len(frame) - len(affected_ids),
        "mixed_label_group_count": len(mixed_components),
        "largest_group_size": max(
            (component["group_size"] for component in component_info),
            default=0,
        ),
        "empty_shingle_article_count": len(empty_shingle_ids),
        "short_article_count": len(empty_shingle_ids),
        "configuration": {
            "threshold": threshold,
            "shingle_size": shingle_size,
            "candidate_method": "exhaustive_prefix_filter",
            "candidate_method_exhaustive": True,
            "jaccard_verification": "exact",
        },
        "candidate_method_limitations": (
            "Prefix filtering is exhaustive for qualifying Jaccard pairs "
            "under the configured threshold, but common shingles can create "
            "many candidate pairs. Empty shingle sets are excluded from "
            "candidate generation and receive singleton groups."
        ),
        "duplicate_groups": duplicate_components,
        "mixed_label_group_ids": [
            component["duplicate_group_id"] for component in mixed_components
        ],
        "verified_pair_sample": [
            {
                "article_id_a": left_id,
                "article_id_b": right_id,
                "label_a": int(labels_by_id[left_id]),
                "label_b": int(labels_by_id[right_id]),
                "jaccard_similarity": similarity,
                "text_preview_a": metadata_by_id.loc[left_id]["normalized_text"][
                    :240
                ],
                "text_preview_b": metadata_by_id.loc[right_id]["normalized_text"][
                    :240
                ],
            }
            for left_id, right_id, similarity in sorted(
                verified, key=lambda item: (-item[2], item[0], item[1])
            )[:PAIR_SAMPLE_SIZE]
        ],
    }
    return grouped, pair_frame, audit


def _write_outputs(
    grouped: pd.DataFrame,
    pairs: pd.DataFrame,
    audit: dict[str, Any],
    input_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped_path = output_dir / "grouped_dataset.csv"
    pairs_path = output_dir / "near_duplicate_pairs.csv"
    audit_path = output_dir / "near_duplicate_audit.json"

    grouped.to_csv(grouped_path, index=False, encoding="utf-8")
    pairs.to_csv(pairs_path, index=False, encoding="utf-8")

    audit["input_dataset"] = {
        "path": input_path.name,
        "sha256": sha256_file(input_path),
        "rows": int(audit["input_article_count"]),
    }
    audit["output_datasets"] = {
        "grouped_dataset": {
            "path": grouped_path.name,
            "sha256": sha256_file(grouped_path),
            "rows": len(grouped),
        },
        "verified_pairs": {
            "path": pairs_path.name,
            "sha256": sha256_file(pairs_path),
            "rows": len(pairs),
        },
    }
    audit["class_distribution"] = {
        str(label): int(count)
        for label, count in grouped["label"].value_counts().sort_index().items()
    }
    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return audit


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Detect and group near-duplicates in research_v2 output."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=project_root / "output" / "cleaned_dataset.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "output",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
    )
    parser.add_argument(
        "--shingle-size",
        type=int,
        default=DEFAULT_SHINGLE_SIZE,
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    start = time.perf_counter()
    frame = pd.read_csv(args.input_csv)
    grouped, pairs, audit = detect_near_duplicates(
        frame,
        threshold=args.threshold,
        shingle_size=args.shingle_size,
    )
    audit["runtime_seconds"] = time.perf_counter() - start
    audit = _write_outputs(
        grouped,
        pairs,
        audit,
        args.input_csv,
        args.output_dir,
    )
    print(
        json.dumps(
            {
                "input_article_count": audit["input_article_count"],
                "output_article_count": audit["output_article_count"],
                "candidate_pair_count": audit["candidate_pair_count"],
                "verified_near_duplicate_pair_count": (
                    audit["verified_near_duplicate_pair_count"]
                ),
                "affected_article_count": audit["affected_article_count"],
                "duplicate_group_count": audit["duplicate_group_count"],
                "mixed_label_group_count": audit["mixed_label_group_count"],
                "largest_group_size": audit["largest_group_size"],
                "runtime_seconds": audit["runtime_seconds"],
                "output_datasets": audit["output_datasets"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
