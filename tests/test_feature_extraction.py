"""Small synthetic tests. Run: python -m unittest discover -s tests -v"""

import unittest

import numpy as np
import pandas as pd
from scipy.sparse import issparse

from src.feature_extraction import build_features, create_vectorizer, matrix_statistics


def make_split(name, texts, labels):
    return pd.DataFrame({"normalized_sentence": texts, "intent": labels, "split": name})


class TestFeatureExtraction(unittest.TestCase):
    def setUp(self):
        self.datasets = {
            "train": make_split("train", ["giá vé ở hà nội", "tìm chuyến bay", "vé máy bay 2"],
                                ["airfare", "flight", "flight"]),
            "dev": make_split("dev", ["giá vé", "tokenchiodev"], ["airfare", "unseen_dev"]),
            "test": make_split("test", ["chuyến bay", "tokenchiotest"], ["flight", "unseen_test"]),
        }

    def test_shapes_and_original_labels(self):
        f = build_features(self.datasets)
        vocab_size = len(f.vectorizer.vocabulary_)
        self.assertEqual(f.X_train.shape, (3, vocab_size))
        self.assertEqual(f.X_dev.shape, (2, vocab_size))
        self.assertEqual(f.X_test.shape, (2, vocab_size))
        self.assertEqual(f.y_dev.tolist(), ["airfare", "unseen_dev"])
        self.assertEqual(f.y_test.tolist(), ["flight", "unseen_test"])
        for X in (f.X_train, f.X_dev, f.X_test):
            self.assertTrue(issparse(X))
            self.assertEqual(X.dtype, np.float32)
            self.assertTrue((X.data >= 0).all())
        self.assertEqual(matrix_statistics(f.X_dev)["zero_rows"], 1)

    def test_train_only_fit(self):
        f = build_features(self.datasets)
        reference = create_vectorizer().fit(self.datasets["train"]["normalized_sentence"])
        self.assertEqual(f.vectorizer.vocabulary_, reference.vocabulary_)
        np.testing.assert_allclose(f.vectorizer.idf_, reference.idf_)
        self.assertNotIn("tokenchiodev", f.vectorizer.vocabulary_)
        self.assertNotIn("tokenchiotest", f.vectorizer.vocabulary_)

    def test_vietnamese_tokenization(self):
        tokens = create_vectorizer(ngram_range=(1, 1)).build_analyzer()("giá vé ở hà nội? 2")
        self.assertEqual(tokens, ["giá", "vé", "ở", "hà", "nội", "2"])
        f = build_features(self.datasets)
        self.assertIn("giá vé", f.vectorizer.vocabulary_)
        self.assertIn("ở", f.vectorizer.vocabulary_)

    def test_different_train_fresh_vectorizer(self):
        a = build_features(self.datasets)
        alternative = dict(self.datasets)
        alternative["train"] = self.datasets["train"].iloc[:2].copy()
        b = build_features(alternative)
        self.assertIsNot(a.vectorizer, b.vectorizer)
        self.assertIn("máy", a.vectorizer.vocabulary_)
        self.assertNotIn("máy", b.vectorizer.vocabulary_)

    def test_invalid_split_rejected(self):
        invalid = dict(self.datasets)
        invalid["train"] = self.datasets["dev"]
        with self.assertRaises(ValueError):
            build_features(invalid)

    def test_input_not_modified(self):
        copies = {name: df.copy(deep=True) for name, df in self.datasets.items()}
        build_features(self.datasets)
        for name in copies:
            pd.testing.assert_frame_equal(copies[name], self.datasets[name])


if __name__ == "__main__":
    unittest.main()
