from __future__ import annotations

import unittest

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

from research_v2.evaluate_test import evaluate_test, verify_saved_outputs


class TestEvaluationTests(unittest.TestCase):
    def test_metrics_match_confusion_matrix_and_predictions(self) -> None:
        test = pd.DataFrame(
            {
                "article_id": ["a", "b", "c", "d"],
                "normalized_text": [
                    "real news",
                    "real report",
                    "fake rumor",
                    "fake story",
                ],
                "label": [1, 1, 0, 0],
            }
        )
        pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer()),
                ("classifier", LinearSVC(random_state=42)),
            ]
        )
        pipeline.fit(
            ["real news", "real report", "fake rumor", "fake story"],
            [1, 1, 0, 0],
        )
        result, predictions = evaluate_test(
            test, pipeline, expected_article_count=None
        )
        verification = verify_saved_outputs(result, predictions)
        self.assertEqual(verification["status"], "passed")
        self.assertEqual(len(predictions), 4)
        self.assertEqual(result["test_article_count"], 4)

    def test_saved_prediction_rows_reconcile(self) -> None:
        test = pd.DataFrame(
            {
                "article_id": ["a", "b", "c"],
                "normalized_text": ["real", "fake", "real"],
                "label": [1, 0, 1],
            }
        )
        pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer()),
                ("classifier", LinearSVC(random_state=42)),
            ]
        )
        pipeline.fit(["real", "fake"], [1, 0])
        result, predictions = evaluate_test(
            test, pipeline, expected_article_count=None
        )
        self.assertEqual(
            result["correct_predictions"] + result["incorrect_predictions"],
            len(predictions),
        )
        self.assertEqual(
            predictions["true_label"].tolist(),
            test["label"].tolist(),
        )


if __name__ == "__main__":
    unittest.main()
