from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from research_v2.prepare_external_dataset import (
    _load_external,
    _resolve_internal_duplicates,
    prepare_external_dataset,
)


def write_external(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="latin1")


class ExternalPreparationTests(unittest.TestCase):
    def test_label_mapping_and_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "FA-KES-Dataset.csv"
            write_external(
                path,
                [
                    {
                        "unit_id": 1,
                        "article_title": "Title",
                        "article_content": "HTTP://example.com <b>Article</b> 2026!",
                        "source": "source",
                        "date": "date",
                        "location": "location",
                        "labels": 0,
                    }
                ],
            )
            external = _load_external(path)
            self.assertEqual(external["label"].tolist(), [0])
            self.assertEqual(
                external["normalized_text"].tolist(), ["article"]
            )

    def test_internal_duplicates_and_conflicting_labels(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "external_article_id": "fa_kes_000001",
                    "source_row": 1,
                    "normalized_text": "same text",
                    "label": 0,
                },
                {
                    "external_article_id": "fa_kes_000002",
                    "source_row": 2,
                    "normalized_text": "same text",
                    "label": 0,
                },
                {
                    "external_article_id": "fa_kes_000003",
                    "source_row": 3,
                    "normalized_text": "conflict text",
                    "label": 0,
                },
                {
                    "external_article_id": "fa_kes_000004",
                    "source_row": 4,
                    "normalized_text": "conflict text",
                    "label": 1,
                },
            ]
        )
        cleaned, audit = _resolve_internal_duplicates(frame)
        self.assertEqual(
            cleaned["external_article_id"].tolist(), ["fa_kes_000001"]
        )
        self.assertEqual(audit["same_label_duplicate_rows_removed"], 1)
        self.assertEqual(audit["conflicting_label_groups"], 1)
        self.assertEqual(audit["conflicting_label_rows_removed"], 2)

    def test_exact_and_near_overlap_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            external_path = root / "FA-KES-Dataset.csv"
            isot_path = root / "grouped.csv"
            rows = [
                {
                    "unit_id": 1,
                    "article_title": "Exact",
                    "article_content": "exact overlap text",
                    "source": "source",
                    "date": "date",
                    "location": "location",
                    "labels": 0,
                },
                {
                    "unit_id": 2,
                    "article_title": "Near",
                    "article_content": (
                        "one two three four five six seven eight nine ten"
                    ),
                    "source": "source",
                    "date": "date",
                    "location": "location",
                    "labels": 1,
                },
                {
                    "unit_id": 3,
                    "article_title": "Unique",
                    "article_content": "unique external article",
                    "source": "source",
                    "date": "date",
                    "location": "location",
                    "labels": 1,
                },
            ]
            write_external(external_path, rows)
            isot = pd.DataFrame(
                [
                    {
                        "article_id": "isot_exact",
                        "label": 0,
                        "normalized_text": "exact overlap text",
                    },
                    {
                        "article_id": "isot_near",
                        "label": 1,
                        "normalized_text": (
                            "one two three four five six seven eight nine ten eleven"
                        ),
                    },
                ]
            )
            isot.to_csv(isot_path, index=False)
            prepared, audit = prepare_external_dataset(
                external_path,
                isot_path,
                root / "output",
                verify_checksum=False,
            )
            self.assertEqual(
                prepared["external_article_id"].tolist(),
                ["fa_kes_000003"],
            )
            self.assertEqual(
                audit["overlap_detection"]["exact_normalized_overlap_article_count"],
                1,
            )
            self.assertEqual(
                audit["overlap_detection"]["near_duplicate_overlap_article_count"],
                1,
            )


if __name__ == "__main__":
    unittest.main()
