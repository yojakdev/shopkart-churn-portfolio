import unittest

import numpy as np

from churn import business_metrics, choose_threshold, demo_data, predictions, run


class ChurnTests(unittest.TestCase):
    def test_cost_and_confusion_matrix(self):
        result = business_metrics([1, 1, 0, 0], [0, 1, 1, 0])
        self.assertEqual(result["cost_rs"], 1950)
        self.assertEqual((result["tn"], result["fp"], result["fn"], result["tp"]), (1, 1, 1, 1))

    def test_threshold_uses_cost(self):
        labels, probabilities = [0, 0, 1, 1], [0.05, 0.1, 0.30, 0.85]
        cutoff, cost, alerts = choose_threshold(labels, probabilities)
        self.assertEqual((cost, alerts), (0, 2))
        np.testing.assert_array_equal(predictions(probabilities, cutoff), labels)

    def test_end_to_end_demo(self):
        info, validation, holdout = run(demo_data(400))
        self.assertEqual((info["train"], info["validation"], info["test"]), (240, 80, 80))
        self.assertEqual(info["model"], validation.iloc[0]["model"])
        self.assertEqual(info["cutoff"], validation.iloc[0]["cutoff"])
        self.assertEqual(len(holdout), 4)
        self.assertTrue((holdout[["tn", "fp", "fn", "tp"]].sum(axis=1) == 80).all())

    def test_missing_column(self):
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            run(demo_data(100).drop(columns=["device"]))
