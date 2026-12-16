import unittest
import numpy as np
import train


class ModelTests(unittest.TestCase):
    def test_updated_scores(self):
        self.assertEqual(train.ACTUAL, [80, 0])
        self.assertEqual(train.BOUNDS, (0, 100))
        self.assertEqual(np.mean(train.ACTUAL), 40)
        np.testing.assert_array_equal(train.features(np.array([train.ACTUAL])), [[40, -80]])

    def test_boundaries(self):
        values = np.array([0, 59.99, 60, 79.99, 80, 100])
        np.testing.assert_array_equal(train.category(values), [0, 0, 1, 1, 2, 2])

    def test_regression_metrics(self):
        # Errors of 1 and -2 give MAE 1.5, MSE 2.5 and R² 0.375.
        scores = train.reg_metrics(np.array([[2.], [6.]]), np.array([[3.], [4.]]))
        np.testing.assert_allclose(scores, [1.5, 2.5, np.sqrt(2.5), .375])

    def test_classification_metrics(self):
        metrics, matrix = train.cls_metrics(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2]))
        np.testing.assert_array_equal(matrix, [[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        np.testing.assert_allclose(metrics, [.75, 5/6, 5/6, 7/9])

    def test_training(self):
        report = train.fit()
        self.assertEqual(len(report["reg"]), 2)
        self.assertEqual(len(report["cls"]), 2)
        self.assertEqual(report["regIndex"], np.argmin([m["val"] for m in report["reg"]]))
        self.assertEqual(report["clsIndex"], np.argmax([m["val"] for m in report["cls"]]))
        for m in report["cls"]:
            self.assertEqual(np.sum(m["matrix"]), 600)
            self.assertTrue(np.all((np.array(m["metrics"]) >= 0) & (np.array(m["metrics"]) <= 1)))
        for m in report["reg"]:
            self.assertEqual(len(m["pred"]), 3)
            self.assertTrue(np.isfinite(m["metrics"]).all())


if __name__ == "__main__":
    unittest.main()
