"""Create a deterministic, group-aware split for the research_v2 dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from research_v2.near_duplicate_detection import (
        find_candidate_pairs,
        jaccard_similarity,
        make_five_word_shingles,
    )
except ModuleNotFoundError:
    from near_duplicate_detection import (
        find_candidate_pairs,
        jaccard_similarity,
        make_five_word_shingles,
    )


RANDOM_SEED = 42
TARGET_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
REQUIRED_GROUPED_COLUMNS = {
    "article_id",
    "label",
    "normalized_text",
    "duplicate_group_id",
}
REQUIRED_PAIR_COLUMNS = {
    "article_id_a",
    "article_id_b",
    "jaccard_similarity",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _class_distribution(frame: pd.DataFrame) -> dict[str, int]:
    return {
        str(label): int(count)
        for label, count in frame["label"].value_counts().sort_index().items()
    }


def _validate_grouped_frame(frame: pd.DataFrame) -> None:
    missing = REQUIRED_GROUPED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(
            f"Grouped dataset is missing columns: {sorted(missing)}"
        )
    if not frame["article_id"].is_unique:
        raise ValueError("Grouped dataset article_id values must be unique")
    if frame["article_id"].isna().any():
        raise ValueError("Grouped dataset article_id values cannot be null")
    if frame["duplicate_group_id"].isna().any():
        raise ValueError("Every article must have a duplicate_group_id")
    if frame["normalized_text"].isna().any():
        raise ValueError("normalized_text values cannot be null")


def _validate_pair_frame(frame: pd.DataFrame) -> None:
    missing = REQUIRED_PAIR_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(
            f"Verified-pair dataset is missing columns: {sorted(missing)}"
        )


def verify_reported_hashes(
    grouped_path: Path,
    pairs_path: Path,
    cleaned_path: Path,
    dataset_audit_path: Path,
    near_duplicate_audit_path: Path,
) -> dict[str, Any]:
    """Verify Phase 2.1 and Phase 2.2 reported hashes."""
    grouped_path = Path(grouped_path)
    pairs_path = Path(pairs_path)
    cleaned_path = Path(cleaned_path)
    dataset_audit = json.loads(Path(dataset_audit_path).read_text("utf-8"))
    near_audit = json.loads(
        Path(near_duplicate_audit_path).read_text("utf-8")
    )

    expected_cleaned = dataset_audit["output_dataset"]["sha256"]
    expected_grouped = near_audit["output_datasets"]["grouped_dataset"]["sha256"]
    expected_pairs = near_audit["output_datasets"]["verified_pairs"]["sha256"]
    expected_near_input = near_audit["input_dataset"]["sha256"]

    actual = {
        "cleaned_dataset": sha256_file(cleaned_path),
        "grouped_dataset": sha256_file(grouped_path),
        "near_duplicate_pairs": sha256_file(pairs_path),
    }
    if actual["cleaned_dataset"] != expected_cleaned:
        raise ValueError("cleaned_dataset.csv hash does not match Phase 2.1 audit")
    if actual["cleaned_dataset"] != expected_near_input:
        raise ValueError(
            "cleaned_dataset.csv hash does not match Phase 2.2 input audit"
        )
    if actual["grouped_dataset"] != expected_grouped:
        raise ValueError(
            "grouped_dataset.csv hash does not match Phase 2.2 audit"
        )
    if actual["near_duplicate_pairs"] != expected_pairs:
        raise ValueError(
            "near_duplicate_pairs.csv hash does not match Phase 2.2 audit"
        )
    return {
        "cleaned_dataset": actual["cleaned_dataset"],
        "grouped_dataset": actual["grouped_dataset"],
        "near_duplicate_pairs": actual["near_duplicate_pairs"],
    }


def validate_prefix_candidates(
    threshold: float = 0.80,
) -> dict[str, Any]:
    """Compare prefix candidates to exhaustive Jaccard comparisons."""
    controlled = {
        "a": make_five_word_shingles("one two three four five six"),
        "b": make_five_word_shingles("one two three four five six"),
        "c": make_five_word_shingles("one two three four five seven"),
        "d": make_five_word_shingles("alpha beta gamma delta epsilon"),
        "e": make_five_word_shingles("one two three four five"),
        "f": make_five_word_shingles("one two three four"),
    }
    candidate_pairs = find_candidate_pairs(controlled, threshold=threshold)
    exhaustive_qualifying: set[tuple[str, str]] = set()
    ids = sorted(controlled)
    for left_index, left_id in enumerate(ids):
        for right_id in ids[left_index + 1 :]:
            if (
                jaccard_similarity(
                    controlled[left_id], controlled[right_id]
                )
                >= threshold
            ):
                exhaustive_qualifying.add((left_id, right_id))

    missing = exhaustive_qualifying - candidate_pairs
    extra = candidate_pairs - exhaustive_qualifying
    if missing:
        raise AssertionError(
            f"Prefix filtering missed qualifying pairs: {sorted(missing)}"
        )
    return {
        "status": "passed",
        "threshold": threshold,
        "article_count": len(controlled),
        "candidate_pair_count": len(candidate_pairs),
        "exhaustive_qualifying_pair_count": len(exhaustive_qualifying),
        "missing_qualifying_pairs": sorted(missing),
        "extra_candidates": sorted(extra),
        "candidate_pairs": sorted(candidate_pairs),
    }


def _mixed_group_details(
    frame: pd.DataFrame,
    pairs: pd.DataFrame,
    group_id: str,
) -> dict[str, Any]:
    members = frame[frame["duplicate_group_id"] == group_id].copy()
    member_ids = set(members["article_id"].tolist())
    pair = pairs[
        (
            pairs["article_id_a"].isin(member_ids)
            & pairs["article_id_b"].isin(member_ids)
        )
    ].copy()
    pair_row = pair.iloc[0] if len(pair) else None

    articles = []
    for _, row in members.sort_values("article_id").iterrows():
        articles.append(
            {
                "article_id": row["article_id"],
                "label": int(row["label"]),
                "source_dataset": row["source_dataset"],
                "source_row": int(row["source_row"]),
                "title": row["title"],
                "text_excerpt": str(row["normalized_text"])[:400],
            }
        )
    return {
        "duplicate_group_id": group_id,
        "article_count": len(members),
        "labels": sorted(int(value) for value in members["label"].unique()),
        "articles": articles,
        "verified_pair": (
            {
                "article_id_a": pair_row["article_id_a"],
                "article_id_b": pair_row["article_id_b"],
                "label_a": int(pair_row["label_a"]),
                "label_b": int(pair_row["label_b"]),
                "jaccard_similarity": float(
                    pair_row["jaccard_similarity"]
                ),
            }
            if pair_row is not None
            else None
        ),
    }


def _group_stats(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for group_id, group in frame.groupby("duplicate_group_id", sort=True):
        result[str(group_id)] = {
            str(label): int(count)
            for label, count in group["label"].value_counts().sort_index().items()
        }
    return result


def _split_objective(
    partition_counts: dict[str, int],
    partition_labels: dict[str, dict[int, int]],
    target_counts: dict[str, int],
    target_labels: dict[str, dict[int, int]],
) -> float:
    objective = 0.0
    for partition in TARGET_RATIOS:
        objective += (
            (partition_counts[partition] - target_counts[partition]) ** 2
            / max(target_counts[partition], 1)
        )
        for label in (0, 1):
            objective += (
                (
                    partition_labels[partition].get(label, 0)
                    - target_labels[partition].get(label, 0)
                )
                ** 2
                / max(target_labels[partition].get(label, 1), 1)
            )
    return objective


def _assign_groups(
    frame: pd.DataFrame,
    seed: int,
) -> dict[str, str]:
    """Deterministically assign complete groups using greedy stratification."""
    group_stats = _group_stats(frame)
    total_rows = len(frame)
    total_labels = _class_distribution(frame)

    target_counts = {
        partition: int(round(total_rows * ratio))
        for partition, ratio in TARGET_RATIOS.items()
    }
    target_counts["test"] = total_rows - (
        target_counts["train"] + target_counts["validation"]
    )
    target_labels = {
        partition: {
            label: int(round(total_labels.get(str(label), 0) * ratio))
            for label in (0, 1)
        }
        for partition, ratio in TARGET_RATIOS.items()
    }
    target_labels["test"] = {
        label: total_labels.get(str(label), 0)
        - target_labels["train"].get(label, 0)
        - target_labels["validation"].get(label, 0)
        for label in (0, 1)
    }

    group_ids = sorted(group_stats)
    random.Random(seed).shuffle(group_ids)
    group_ids.sort(
        key=lambda group_id: (
            -sum(group_stats[group_id].values()),
            -len(group_stats[group_id]),
            group_id,
        )
    )

    partition_counts = {partition: 0 for partition in TARGET_RATIOS}
    partition_labels = {
        partition: {0: 0, 1: 0} for partition in TARGET_RATIOS
    }
    assignment: dict[str, str] = {}

    for group_id in group_ids:
        group_count = sum(group_stats[group_id].values())
        candidates: list[tuple[float, str]] = []
        for partition in ("train", "validation", "test"):
            proposed_counts = dict(partition_counts)
            proposed_labels = {
                key: dict(value)
                for key, value in partition_labels.items()
            }
            proposed_counts[partition] += group_count
            for label, count in group_stats[group_id].items():
                proposed_labels[partition][int(label)] += count
            candidates.append(
                (
                    _split_objective(
                        proposed_counts,
                        proposed_labels,
                        target_counts,
                        target_labels,
                    ),
                    partition,
                )
            )
        _, selected = min(candidates)
        assignment[group_id] = selected
        partition_counts[selected] += group_count
        for label, count in group_stats[group_id].items():
            partition_labels[selected][int(label)] += count

    return assignment


def _validate_split(
    frame: pd.DataFrame,
    partitions: dict[str, pd.DataFrame],
    pairs: pd.DataFrame,
) -> dict[str, Any]:
    article_sets = {
        partition: set(data["article_id"])
        for partition, data in partitions.items()
    }
    group_sets = {
        partition: set(data["duplicate_group_id"])
        for partition, data in partitions.items()
    }
    text_sets = {
        partition: set(data["normalized_text"])
        for partition, data in partitions.items()
    }

    article_overlap = {}
    group_overlap = {}
    text_overlap = {}
    for left_index, left in enumerate(("train", "validation", "test")):
        for right in ("train", "validation", "test")[left_index + 1 :]:
            article_overlap[f"{left}-{right}"] = len(
                article_sets[left] & article_sets[right]
            )
            group_overlap[f"{left}-{right}"] = len(
                group_sets[left] & group_sets[right]
            )
            text_overlap[f"{left}-{right}"] = len(
                text_sets[left] & text_sets[right]
            )

    partition_by_id = {
        article_id: partition
        for partition, data in partitions.items()
        for article_id in data["article_id"]
    }
    pair_crossings = []
    pair_group_mismatches = []
    group_by_id = dict(
        zip(
            frame["article_id"],
            frame["duplicate_group_id"],
            strict=True,
        )
    )
    for _, pair in pairs.iterrows():
        left_id = pair["article_id_a"]
        right_id = pair["article_id_b"]
        if left_id not in partition_by_id or right_id not in partition_by_id:
            continue
        if group_by_id[left_id] != group_by_id[right_id]:
            pair_group_mismatches.append(
                [left_id, right_id, group_by_id[left_id], group_by_id[right_id]]
            )
        if partition_by_id[left_id] != partition_by_id[right_id]:
            pair_crossings.append(
                [
                    left_id,
                    right_id,
                    partition_by_id[left_id],
                    partition_by_id[right_id],
                ]
            )

    article_conservation = (
        sum(len(data) for data in partitions.values())
        == len(frame)
        and set().union(*article_sets.values())
        == set(frame["article_id"])
    )
    label_presence = {
        partition: sorted(int(value) for value in data["label"].unique())
        for partition, data in partitions.items()
    }
    result = {
        "article_overlap": article_overlap,
        "duplicate_group_overlap": group_overlap,
        "exact_normalized_text_overlap": text_overlap,
        "verified_pair_crossings": pair_crossings,
        "verified_pair_group_mismatches": pair_group_mismatches,
        "article_conservation": article_conservation,
        "label_presence": label_presence,
    }
    if any(article_overlap.values()):
        raise AssertionError("Article ID overlap detected")
    if any(group_overlap.values()):
        raise AssertionError("Duplicate group overlap detected")
    if any(text_overlap.values()):
        raise AssertionError("Exact normalized text overlap detected")
    if pair_crossings:
        raise AssertionError("Verified near-duplicate pair crosses partitions")
    if pair_group_mismatches:
        raise AssertionError(
            "Verified near-duplicate pair does not share a duplicate group"
        )
    if not article_conservation:
        raise AssertionError("Article conservation failed")
    if any(set(labels) != {0, 1} for labels in label_presence.values()):
        raise AssertionError("A partition does not contain both labels")
    return result


def split_grouped_dataset(
    frame: pd.DataFrame,
    pairs: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> tuple[
    dict[str, pd.DataFrame],
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    _validate_grouped_frame(frame)
    _validate_pair_frame(pairs)

    mixed_group_ids = sorted(
        group_id
        for group_id, group in frame.groupby("duplicate_group_id", sort=True)
        if group["label"].nunique() > 1
    )
    quarantine = frame[
        frame["duplicate_group_id"].isin(mixed_group_ids)
    ].copy()
    primary = frame[
        ~frame["duplicate_group_id"].isin(mixed_group_ids)
    ].copy()

    assignment = _assign_groups(primary, seed=seed)
    partitions = {
        partition: primary[
            primary["duplicate_group_id"].map(assignment) == partition
        ].copy()
        for partition in TARGET_RATIOS
    }
    for partition in partitions:
        partitions[partition] = partitions[partition].sort_values(
            ["article_id"], kind="stable"
        ).reset_index(drop=True)

    quarantine = quarantine.sort_values(
        ["article_id"], kind="stable"
    ).reset_index(drop=True)
    isolation = _validate_split(primary, partitions, pairs)

    manifest_rows = []
    for partition, data in partitions.items():
        for _, row in data.iterrows():
            manifest_rows.append(
                {
                    "article_id": row["article_id"],
                    "duplicate_group_id": row["duplicate_group_id"],
                    "label": int(row["label"]),
                    "partition": partition,
                }
            )
    for _, row in quarantine.iterrows():
        manifest_rows.append(
            {
                "article_id": row["article_id"],
                "duplicate_group_id": row["duplicate_group_id"],
                "label": int(row["label"]),
                "partition": "quarantine",
            }
        )
    manifest = pd.DataFrame(
        manifest_rows,
        columns=[
            "article_id",
            "duplicate_group_id",
            "label",
            "partition",
        ],
    ).sort_values(["article_id"], kind="stable")

    audit = {
        "split_parameters": {
            "random_seed": seed,
            "train_ratio": TARGET_RATIOS["train"],
            "validation_ratio": TARGET_RATIOS["validation"],
            "test_ratio": TARGET_RATIOS["test"],
            "algorithm": "deterministic_greedy_group_stratification",
            "group_assignment": "complete duplicate_group_id",
        },
        "quarantine": {
            "mixed_label_group_ids": mixed_group_ids,
            "mixed_label_group_count": len(mixed_group_ids),
            "quarantined_article_count": len(quarantine),
            "quarantined_class_distribution": _class_distribution(quarantine),
            "mixed_label_group_details": [
                _mixed_group_details(frame, pairs, group_id)
                for group_id in mixed_group_ids
            ],
        },
        "primary_experiment": {
            "article_count": len(primary),
            "class_distribution": _class_distribution(primary),
        },
        "partition_sizes": {
            partition: len(data)
            for partition, data in partitions.items()
        },
        "partition_ratios": {
            partition: len(data) / len(primary)
            for partition, data in partitions.items()
        },
        "partition_class_distributions": {
            partition: _class_distribution(data)
            for partition, data in partitions.items()
        },
        "partition_group_counts": {
            partition: data["duplicate_group_id"].nunique()
            for partition, data in partitions.items()
        },
        "isolation_checks": isolation,
        "feature_policy": {
            "predictive_feature_columns": ["normalized_text"],
            "excluded_columns": [
                "article_id",
                "duplicate_group_id",
                "duplicate_group_size",
                "is_mixed_label_group",
                "source_dataset",
                "source_row",
                "title",
                "original_text",
                "subject",
                "date",
                "label",
            ],
        },
    }
    return partitions, quarantine, manifest, audit


def _write_outputs(
    grouped_path: Path,
    pairs_path: Path,
    output_dir: Path,
    partitions: dict[str, pd.DataFrame],
    quarantine: pd.DataFrame,
    manifest: pd.DataFrame,
    audit: dict[str, Any],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {
        "train": output_dir / "train.csv",
        "validation": output_dir / "validation.csv",
        "test": output_dir / "test.csv",
        "quarantine": output_dir / "quarantined_mixed_label.csv",
        "manifest": output_dir / "split_manifest.csv",
    }
    for partition, path in output_paths.items():
        if partition == "manifest":
            manifest.to_csv(path, index=False, encoding="utf-8")
        elif partition == "quarantine":
            quarantine.to_csv(path, index=False, encoding="utf-8")
        else:
            partitions[partition].to_csv(path, index=False, encoding="utf-8")

    audit["input_datasets"] = {
        "grouped_dataset": {
            "path": grouped_path.name,
            "sha256": sha256_file(grouped_path),
            "rows": int(audit["primary_experiment"]["article_count"])
            + int(audit["quarantine"]["quarantined_article_count"]),
        },
        "near_duplicate_pairs": {
            "path": pairs_path.name,
            "sha256": sha256_file(pairs_path),
        },
    }
    audit["output_datasets"] = {
        partition: {
            "path": path.name,
            "sha256": sha256_file(path),
            "rows": len(
                manifest
                if partition == "manifest"
                else quarantine
                if partition == "quarantine"
                else partitions[partition]
            ),
        }
        for partition, path in output_paths.items()
    }
    audit_path = output_dir / "split_audit.json"
    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return audit


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Create a reproducible group-aware research_v2 split."
    )
    parser.add_argument(
        "--grouped-csv",
        type=Path,
        default=project_root / "output" / "grouped_dataset.csv",
    )
    parser.add_argument(
        "--pairs-csv",
        type=Path,
        default=project_root / "output" / "near_duplicate_pairs.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "output",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    project_root = Path(__file__).resolve().parent
    hashes = verify_reported_hashes(
        args.grouped_csv,
        args.pairs_csv,
        project_root / "output" / "cleaned_dataset.csv",
        project_root / "output" / "dataset_audit.json",
        project_root / "output" / "near_duplicate_audit.json",
    )
    prefix_validation = validate_prefix_candidates()
    grouped = pd.read_csv(args.grouped_csv)
    pairs = pd.read_csv(args.pairs_csv)
    partitions, quarantine, manifest, audit = split_grouped_dataset(
        grouped, pairs, seed=args.seed
    )
    audit["reported_hash_verification"] = hashes
    audit["prefix_candidate_validation"] = prefix_validation
    _write_outputs(
        args.grouped_csv,
        args.pairs_csv,
        output_dir,
        partitions,
        quarantine,
        manifest,
        audit,
    )
    print(
        json.dumps(
            {
                "partition_sizes": audit["partition_sizes"],
                "partition_ratios": audit["partition_ratios"],
                "partition_class_distributions": (
                    audit["partition_class_distributions"]
                ),
                "quarantine": audit["quarantine"],
                "isolation_checks": audit["isolation_checks"],
                "prefix_candidate_validation": prefix_validation,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
