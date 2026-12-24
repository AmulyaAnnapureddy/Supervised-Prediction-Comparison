"""Automated boundary and regression tests for the independent task."""
import unittest
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from supervised_prediction import (
    classification_models, regression_models, synthetic_data, validate_predict
)


class TestPrediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y = synthetic_data()
        cls.reg = regression_models()["Polynomial (degree 2)"].fit(X, y)
        wine = load_wine()
        cls.clf = classification_models()["Logistic regression"].fit(wine.data, wine.target)
        cls.sample = wine.data[:1]

    def test_dataset_shape(self):
        X, y = synthetic_data()
        self.assertEqual(X.shape, (20, 1))
        self.assertEqual(y.shape, (20,))

    def test_single_numeric_item(self):
        self.assertEqual(validate_predict(self.reg, [[3]], 1).shape, (1,))

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            validate_predict(self.reg, [], 1)

    def test_zero(self):
        self.assertTrue(np.isfinite(validate_predict(self.reg, [[0]], 1)).all())

    def test_negative(self):
        # Accepted mathematically, but outside the real-world meaning of hours.
        self.assertTrue(np.isfinite(validate_predict(self.reg, [[-1]], 1)).all())

    def test_duplicate_predictions(self):
        p = validate_predict(self.reg, [[4], [4]], 1)
        self.assertAlmostEqual(p[0], p[1])

    def test_wrong_feature_count(self):
        with self.assertRaises(ValueError):
            validate_predict(self.clf, [[1, 2]], 13)

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            validate_predict(self.reg, [[float("nan")]], 1)

    def test_category_output(self):
        p = validate_predict(self.clf, self.sample, 13)
        self.assertIn(int(p[0]), [0, 1, 2])

    def test_no_overlap_in_split(self):
        train, test = train_test_split(np.arange(20), test_size=.2, random_state=42)
        self.assertEqual(set(train).intersection(test), set())


if __name__ == "__main__":
    unittest.main()
