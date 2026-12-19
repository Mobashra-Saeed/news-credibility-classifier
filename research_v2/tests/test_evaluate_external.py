from __future__ import annotations

import unittest

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from research_v2.evaluate_external import (
    evaluate_external,
    majority_baseline,
    verify_saved_outputs,
)


class ExternalEvaluationTests(unittest.TestCase):
    def test_external_metrics_reconcile_with_predictions(self) -> None:
        external = pd.DataFrame(
            {
                "external_article_id": ["a", "b", "c", "d"],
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
        result, predictions = evaluate_external(
            external,
            pipeline,
            expected_article_count=None,
        )
        # The production function enforces 771 rows; test the reconciliation
        # helper directly with a controlled four-row result.
        result["article_count"] = 4
        result["inference_seconds"] = 0.0
        self.assertEqual(
            verify_saved_outputs(result, predictions)["status"], "passed"
        )

    def test_fixed_majority_baseline_uses_training_distribution(self) -> None:
        train = pd.DataFrame({"label": [0, 1, 1, 1]})
        external = pd.DataFrame(
            {
                "external_article_id": ["a", "b", "c"],
                "normalized_text": ["x", "y", "z"],
                "label": [0, 1, 0],
            }
        )
        result = majority_baseline(train, external)
        self.assertEqual(result["majority_label"], 1)
        self.assertEqual(result["prediction_distribution"], {"1": 3})
        self.assertEqual(result["correct_predictions"], 1)


if __name__ == "__main__":
    unittest.main()
