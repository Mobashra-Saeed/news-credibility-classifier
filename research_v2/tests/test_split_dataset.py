from __future__ import annotations

import unittest

import pandas as pd

from research_v2.split_dataset import (
    split_grouped_dataset,
    validate_prefix_candidates,
)


def make_frame() -> pd.DataFrame:
    rows = []
    for index in range(40):
        label = index % 2
        rows.append(
            {
                "article_id": f"article_{index:03d}",
                "source_dataset": "Fake.csv" if label == 0 else "True.csv",
                "source_row": index + 1,
                "title": f"Title {index}",
                "original_text": f"Original {index}",
                "subject": "subject",
                "date": "date",
                "label": label,
                "normalized_text": f"unique text {index}",
                "duplicate_group_id": f"group_{index:03d}",
                "duplicate_group_size": 1,
                "is_mixed_label_group": False,
            }
        )
    # Add a two-article mixed-label group.
    rows.extend(
        [
            {
                "article_id": "mixed_fake",
                "source_dataset": "Fake.csv",
                "source_row": 41,
                "title": "Mixed fake",
                "original_text": "Mixed fake",
                "subject": "subject",
                "date": "date",
                "label": 0,
                "normalized_text": "mixed fake text",
                "duplicate_group_id": "mixed_group",
                "duplicate_group_size": 2,
                "is_mixed_label_group": True,
            },
            {
                "article_id": "mixed_true",
                "source_dataset": "True.csv",
                "source_row": 42,
                "title": "Mixed true",
                "original_text": "Mixed true",
                "subject": "subject",
                "date": "date",
                "label": 1,
                "normalized_text": "mixed true text",
                "duplicate_group_id": "mixed_group",
                "duplicate_group_size": 2,
                "is_mixed_label_group": True,
            },
        ]
    )
    return pd.DataFrame(rows)


def make_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "article_id_a": "mixed_fake",
                "article_id_b": "mixed_true",
                "label_a": 0,
                "label_b": 1,
                "jaccard_similarity": 0.95,
            }
        ]
    )


class SplitDatasetTests(unittest.TestCase):
    def test_reproducible_and_article_conservation(self) -> None:
        frame = make_frame()
        pairs = make_pairs(frame)
        first = split_grouped_dataset(frame, pairs, seed=42)
        second = split_grouped_dataset(frame, pairs, seed=42)
        for partition in ("train", "validation", "test"):
            pd.testing.assert_frame_equal(
                first[0][partition], second[0][partition]
            )
        pd.testing.assert_frame_equal(first[1], second[1])
        pd.testing.assert_frame_equal(first[2], second[2])
        self.assertEqual(
            sum(len(first[0][key]) for key in ("train", "validation", "test"))
            + len(first[1]),
            len(frame),
        )

    def test_group_isolation_and_partition_overlap(self) -> None:
        frame = make_frame()
        partitions, quarantine, _, _ = split_grouped_dataset(
            frame, make_pairs(frame), seed=42
        )
        sets = {
            key: set(data["article_id"])
            for key, data in partitions.items()
        }
        groups = {
            key: set(data["duplicate_group_id"])
            for key, data in partitions.items()
        }
        self.assertEqual(
            sets["train"] & sets["validation"], set()
        )
        self.assertEqual(sets["train"] & sets["test"], set())
        self.assertEqual(sets["validation"] & sets["test"], set())
        self.assertEqual(
            groups["train"] & groups["validation"], set()
        )
        self.assertEqual(groups["train"] & groups["test"], set())
        self.assertEqual(groups["validation"] & groups["test"], set())
        self.assertEqual(
            set(quarantine["article_id"]), {"mixed_fake", "mixed_true"}
        )

    def test_label_balance_and_both_labels_in_each_partition(self) -> None:
        frame = make_frame()
        partitions, _, _, audit = split_grouped_dataset(
            frame, make_pairs(frame), seed=42
        )
        for partition in ("train", "validation", "test"):
            labels = partitions[partition]["label"].value_counts()
            self.assertEqual(set(labels.index), {0, 1})
            self.assertAlmostEqual(labels[0] / len(partitions[partition]), 0.5)
        self.assertEqual(
            audit["partition_class_distributions"]["train"],
            {"0": 14, "1": 14},
        )

    def test_prefix_validation_matches_exhaustive_comparison(self) -> None:
        result = validate_prefix_candidates()
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["missing_qualifying_pairs"], [])


if __name__ == "__main__":
    unittest.main()
