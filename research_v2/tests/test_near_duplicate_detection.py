from __future__ import annotations

import unittest

import pandas as pd

from research_v2.near_duplicate_detection import (
    detect_near_duplicates,
    find_candidate_pairs,
    jaccard_similarity,
    make_five_word_shingles,
)


def frame_from_rows(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=[
            "article_id",
            "source_dataset",
            "source_row",
            "title",
            "original_text",
            "subject",
            "date",
            "label",
            "normalized_text",
        ],
    )


class NearDuplicateDetectionTests(unittest.TestCase):
    def test_jaccard_similarity_and_empty_sets(self) -> None:
        left = {("a",), ("b",)}
        right = {("b",), ("c",)}
        self.assertAlmostEqual(jaccard_similarity(left, right), 1 / 3)
        self.assertEqual(jaccard_similarity(set(), set()), 1.0)
        self.assertEqual(jaccard_similarity(set(), left), 0.0)

    def test_unique_article_ids_required(self) -> None:
        frame = frame_from_rows(
            [
                {
                    "article_id": "duplicate_id",
                    "source_dataset": "Fake.csv",
                    "source_row": 1,
                    "title": "A",
                    "original_text": "A",
                    "subject": "S",
                    "date": "D",
                    "label": 0,
                    "normalized_text": "one two three four five",
                },
                {
                    "article_id": "duplicate_id",
                    "source_dataset": "True.csv",
                    "source_row": 2,
                    "title": "B",
                    "original_text": "B",
                    "subject": "S",
                    "date": "D",
                    "label": 1,
                    "normalized_text": "one two three four five",
                },
            ]
        )
        with self.assertRaisesRegex(ValueError, "unique"):
            detect_near_duplicates(frame)

    def test_grouping_and_transitive_components(self) -> None:
        frame = frame_from_rows(
            [
                {
                    "article_id": "a",
                    "source_dataset": "Fake.csv",
                    "source_row": 1,
                    "title": "A",
                    "original_text": "A",
                    "subject": "S",
                    "date": "D",
                    "label": 0,
                    "normalized_text": "t0 t1 t2 t3 t4 t5 t6 t7 t8 t9",
                },
                {
                    "article_id": "b",
                    "source_dataset": "Fake.csv",
                    "source_row": 2,
                    "title": "B",
                    "original_text": "B",
                    "subject": "S",
                    "date": "D",
                    "label": 0,
                    "normalized_text": "t0 t1 t2 t3 t4 t5 t6 t7 t8 t9 t10",
                },
                {
                    "article_id": "c",
                    "source_dataset": "Fake.csv",
                    "source_row": 3,
                    "title": "C",
                    "original_text": "C",
                    "subject": "S",
                    "date": "D",
                    "label": 0,
                    "normalized_text": "t0 t1 t2 t3 t4 t5 t6 t7 t8 t9 t10 t11",
                },
            ]
        )
        grouped, pairs, audit = detect_near_duplicates(frame)
        self.assertEqual(len(grouped), 3)
        self.assertEqual(grouped["duplicate_group_id"].nunique(), 1)
        self.assertEqual(grouped["duplicate_group_size"].tolist(), [3, 3, 3])
        self.assertEqual(audit["duplicate_group_count"], 1)
        self.assertEqual(audit["largest_group_size"], 3)
        self.assertEqual(len(pairs), 2)

    def test_short_text_is_explicit_singleton(self) -> None:
        frame = frame_from_rows(
            [
                {
                    "article_id": "short",
                    "source_dataset": "Fake.csv",
                    "source_row": 1,
                    "title": "Short",
                    "original_text": "Short",
                    "subject": "S",
                    "date": "D",
                    "label": 0,
                    "normalized_text": "one two three four",
                }
            ]
        )
        grouped, pairs, audit = detect_near_duplicates(frame)
        self.assertEqual(make_five_word_shingles("one two three four"), set())
        self.assertEqual(len(grouped), 1)
        self.assertEqual(grouped["duplicate_group_size"].tolist(), [1])
        self.assertEqual(len(pairs), 0)
        self.assertEqual(audit["short_article_count"], 1)
        self.assertEqual(audit["empty_shingle_article_count"], 1)

    def test_mixed_label_group_is_identified_not_deleted(self) -> None:
        text = "one two three four five six"
        frame = frame_from_rows(
            [
                {
                    "article_id": "fake",
                    "source_dataset": "Fake.csv",
                    "source_row": 1,
                    "title": "Fake",
                    "original_text": "Fake",
                    "subject": "S",
                    "date": "D",
                    "label": 0,
                    "normalized_text": text,
                },
                {
                    "article_id": "true",
                    "source_dataset": "True.csv",
                    "source_row": 1,
                    "title": "True",
                    "original_text": "True",
                    "subject": "S",
                    "date": "D",
                    "label": 1,
                    "normalized_text": text,
                },
            ]
        )
        grouped, pairs, audit = detect_near_duplicates(frame)
        self.assertEqual(len(grouped), 2)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(audit["mixed_label_group_count"], 1)
        self.assertTrue(grouped["is_mixed_label_group"].all())

    def test_deterministic_results(self) -> None:
        frame = frame_from_rows(
            [
                {
                    "article_id": "z",
                    "source_dataset": "Fake.csv",
                    "source_row": 1,
                    "title": "Z",
                    "original_text": "Z",
                    "subject": "S",
                    "date": "D",
                    "label": 0,
                    "normalized_text": "one two three four five six",
                },
                {
                    "article_id": "a",
                    "source_dataset": "True.csv",
                    "source_row": 1,
                    "title": "A",
                    "original_text": "A",
                    "subject": "S",
                    "date": "D",
                    "label": 1,
                    "normalized_text": "one two three four five six",
                },
            ]
        )
        first_grouped, first_pairs, first_audit = detect_near_duplicates(frame)
        second_grouped, second_pairs, second_audit = detect_near_duplicates(frame)
        pd.testing.assert_frame_equal(first_grouped, second_grouped)
        pd.testing.assert_frame_equal(first_pairs, second_pairs)
        self.assertEqual(first_audit["duplicate_groups"], second_audit["duplicate_groups"])

    def test_prefix_candidate_generation_is_exhaustive_for_known_pair(
        self,
    ) -> None:
        article_shingles = {
            "a": make_five_word_shingles("t0 t1 t2 t3 t4 t5 t6 t7 t8 t9"),
            "b": make_five_word_shingles(
                "t0 t1 t2 t3 t4 t5 t6 t7 t8 t9 t10"
            ),
        }
        candidates = find_candidate_pairs(article_shingles, threshold=0.80)
        self.assertEqual(candidates, {("a", "b")})


if __name__ == "__main__":
    unittest.main()
