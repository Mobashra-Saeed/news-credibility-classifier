from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from research_v2.train_models import (
    FEATURE_COLUMN,
    _build_pipeline,
    _metric_record,
    run_experiments,
    verify_preflight,
)


def make_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.DataFrame(
        {
            "article_id": [f"train_{index}" for index in range(8)],
            "duplicate_group_id": [f"group_{index}" for index in range(8)],
            "normalized_text": [
                "real news article",
                "real news report",
                "real facts report",
                "real information",
                "fake rumor story",
                "fake clickbait rumor",
                "fake hoax story",
                "fake misleading post",
            ],
            "label": [1, 1, 1, 1, 0, 0, 0, 0],
            "subject": ["metadata"] * 8,
            "date": ["metadata"] * 8,
            "source_dataset": ["metadata"] * 8,
        }
    )
    validation = pd.DataFrame(
        {
            "article_id": [f"validation_{index}" for index in range(4)],
            "duplicate_group_id": [f"v_group_{index}" for index in range(4)],
            "normalized_text": [
                "real news",
                "real report",
                "fake rumor",
                "fake story validation_only",
            ],
            "label": [1, 1, 0, 0],
            "subject": ["metadata"] * 4,
            "date": ["metadata"] * 4,
            "source_dataset": ["metadata"] * 4,
        }
    )
    return train, validation


class TrainingTests(unittest.TestCase):
    def test_preflight_independently_maps_pair_crossings(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            train, validation = make_data()
            train.to_csv(root / "train.csv", index=False)
            validation.to_csv(root / "validation.csv", index=False)
            test = validation.copy()
            test["article_id"] = [f"test_{index}" for index in range(4)]
            test["duplicate_group_id"] = [f"t_group_{index}" for index in range(4)]
            test["normalized_text"] = [f"test text {index}" for index in range(4)]
            test.to_csv(root / "test.csv", index=False)
            manifest = pd.DataFrame(
                [
                    {"article_id": "train_0", "partition": "train"},
                    {"article_id": "validation_0", "partition": "validation"},
                ]
            )
            manifest.to_csv(root / "manifest.csv", index=False)
            pairs = pd.DataFrame(
                [
                    {
                        "article_id_a": "train_0",
                        "article_id_b": "validation_0",
                        "jaccard_similarity": 0.95,
                    }
                ]
            )
            pairs.to_csv(root / "pairs.csv", index=False)
            audit = {
                "output_datasets": {
                    "train": {
                        "sha256": __import__("hashlib").sha256(
                            (root / "train.csv").read_bytes()
                        ).hexdigest()
                    },
                    "validation": {
                        "sha256": __import__("hashlib").sha256(
                            (root / "validation.csv").read_bytes()
                        ).hexdigest()
                    },
                    "test": {
                        "sha256": __import__("hashlib").sha256(
                            (root / "test.csv").read_bytes()
                        ).hexdigest()
                    },
                }
            }
            import json

            (root / "audit.json").write_text(json.dumps(audit))
            with self.assertRaisesRegex(AssertionError, "isolation failed"):
                verify_preflight(
                    root / "train.csv",
                    root / "validation.csv",
                    root / "test.csv",
                    root / "manifest.csv",
                    root / "pairs.csv",
                    root / "audit.json",
                )

    def test_feature_isolation_and_training_only_vectorizer_fit(self) -> None:
        train, validation = make_data()
        pipeline = _build_pipeline(
            {
                "vectorizer": TfidfVectorizer(),
                "model": __import__(
                    "sklearn.linear_model", fromlist=["LogisticRegression"]
                ).LogisticRegression(random_state=42),
            }
        )
        pipeline.fit(train[FEATURE_COLUMN], train["label"])
        vocabulary = set(pipeline.named_steps["tfidf"].vocabulary_)
        self.assertTrue(vocabulary)
        self.assertNotIn("metadata", vocabulary)
        self.assertEqual(
            set(pipeline.named_steps["tfidf"].get_feature_names_out()),
            vocabulary,
        )
        self.assertNotIn(
            "validation_only",
            pipeline.named_steps["tfidf"].vocabulary_,
        )

    def test_artifact_loading_and_prediction_consistency(self) -> None:
        train, validation = make_data()
        results, fitted = run_experiments(train, validation)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "pipeline.joblib"
            joblib.dump(fitted["lr_unigram"], path)
            loaded = joblib.load(path)
            expected = fitted["lr_unigram"].predict(validation[FEATURE_COLUMN])
            actual = loaded.predict(validation[FEATURE_COLUMN])
            self.assertEqual(actual.tolist(), expected.tolist())
        self.assertEqual(len(results), 4)

    def test_metric_calculation(self) -> None:
        pipeline = _build_pipeline(
            {
                "vectorizer": TfidfVectorizer(),
                "model": __import__(
                    "sklearn.linear_model", fromlist=["LogisticRegression"]
                ).LogisticRegression(random_state=42),
            }
        )
        pipeline.fit(
            pd.Series(["real news", "fake rumor"]),
            pd.Series([1, 0]),
        )
        record = _metric_record(
            pd.Series([1, 0]),
            __import__("numpy").array([1, 0]),
            training_seconds=1.0,
            inference_seconds=0.5,
            vocabulary_size=4,
            pipeline=pipeline,
            experiment_id="test",
            model_name="test",
        )
        self.assertEqual(record["accuracy"], 1.0)
        self.assertEqual(record["macro_f1"], 1.0)
        self.assertEqual(record["confusion_matrix"]["matrix"], [[1, 0], [0, 1]])


if __name__ == "__main__":
    unittest.main()
