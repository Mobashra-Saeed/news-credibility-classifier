from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from research_v2.prepare_dataset import normalize_text, prepare_dataset


def write_source(path: Path, rows: list[dict[str, str]]) -> None:
    pd.DataFrame(rows, columns=["title", "text", "subject", "date"]).to_csv(
        path, index=False
    )


class DatasetPreparationTests(unittest.TestCase):
    def test_normalization_removes_urls_html_before_punctuation(self) -> None:
        result = normalize_text(
            "HTTP://example.com/a?x=1 <b>Breaking</b> 2026!"
        )
        self.assertEqual(result, "breaking")

    def test_article_ids_are_unique_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            fake_path = root / "Fake.csv"
            true_path = root / "True.csv"
            write_source(
                fake_path,
                [
                    {
                        "title": "Fake one",
                        "text": "Fake article",
                        "subject": "fake-subject",
                        "date": "2026-01-01",
                    }
                ],
            )
            write_source(
                true_path,
                [
                    {
                        "title": "True one",
                        "text": "True article",
                        "subject": "true-subject",
                        "date": "2026-01-02",
                    }
                ],
            )

            first, _ = prepare_dataset(fake_path, true_path, root / "first")
            second, _ = prepare_dataset(fake_path, true_path, root / "second")

            self.assertEqual(
                first["article_id"].tolist(),
                second["article_id"].tolist(),
            )
            self.assertTrue(first["article_id"].is_unique)
            self.assertEqual(
                set(first["article_id"]),
                {"fake_000001", "true_000001"},
            )

    def test_same_label_duplicates_removed_and_conflicts_excluded(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            fake_path = root / "Fake.csv"
            true_path = root / "True.csv"
            write_source(
                fake_path,
                [
                    {
                        "title": "Fake conflict",
                        "text": "WASHINGTON (Reuters) - Conflict text",
                        "subject": "fake-subject",
                        "date": "2026-01-01",
                    },
                    {
                        "title": "Fake conflict duplicate",
                        "text": "Conflict text",
                        "subject": "fake-subject",
                        "date": "2026-01-02",
                    },
                    {
                        "title": "Fake same-label duplicate",
                        "text": "Fake repeated text",
                        "subject": "fake-subject",
                        "date": "2026-01-03",
                    },
                    {
                        "title": "Fake same-label duplicate 2",
                        "text": "Fake repeated text!",
                        "subject": "fake-subject",
                        "date": "2026-01-04",
                    },
                    {
                        "title": "Fake unique",
                        "text": "Only fake text",
                        "subject": "fake-subject",
                        "date": "2026-01-05",
                    },
                ],
            )
            write_source(
                true_path,
                [
                    {
                        "title": "True conflict",
                        "text": "Conflict text",
                        "subject": "true-subject",
                        "date": "2026-02-01",
                    },
                    {
                        "title": "True unique",
                        "text": "Only true text",
                        "subject": "true-subject",
                        "date": "2026-02-02",
                    },
                ],
            )

            cleaned, audit = prepare_dataset(
                fake_path, true_path, root / "output"
            )

            duplicate_audit = audit["duplicate_detection"]
            self.assertEqual(
                duplicate_audit["same_label_duplicate_groups"], 1
            )
            self.assertEqual(
                duplicate_audit["same_label_duplicate_rows_removed"], 1
            )
            self.assertEqual(duplicate_audit["conflicting_label_groups"], 1)
            self.assertEqual(
                duplicate_audit["conflicting_label_rows_removed"], 3
            )
            self.assertEqual(len(cleaned), 3)
            self.assertEqual(
                cleaned["article_id"].tolist(),
                ["fake_000003", "fake_000005", "true_000002"],
            )
            self.assertEqual(
                cleaned["label"].value_counts().to_dict(), {0: 2, 1: 1}
            )


if __name__ == "__main__":
    unittest.main()
