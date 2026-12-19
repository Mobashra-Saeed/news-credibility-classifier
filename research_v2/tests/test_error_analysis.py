from __future__ import annotations

import unittest

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from research_v2.error_analysis import (
    extract_feature_weights,
    vocabulary_coverage,
)


class ErrorAnalysisTests(unittest.TestCase):
    def test_feature_direction_and_top_weights(self) -> None:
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
        weights = extract_feature_weights(pipeline, top_count=2)
        self.assertEqual(len(weights), 4)
        self.assertEqual(
            weights["rank_type"].tolist(),
            ["strongest_positive"] * 2
            + ["strongest_negative"] * 2,
        )
        self.assertEqual(
            weights.loc[
                weights["rank_type"] == "strongest_positive",
                "class_direction",
            ].tolist(),
            ["1", "1"],
        )

    def test_vocabulary_coverage_uses_existing_analyzer(self) -> None:
        vectorizer = TfidfVectorizer()
        vectorizer.fit(["known words"])
        coverage = vocabulary_coverage(
            vectorizer,
            pd.Series(["known words", "unknown tokens"]),
        )
        self.assertEqual(coverage["article_count"], 2)
        self.assertEqual(coverage["known_analyzer_tokens"], 2)
        self.assertEqual(coverage["oov_analyzer_tokens"], 2)
        self.assertAlmostEqual(coverage["oov_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
