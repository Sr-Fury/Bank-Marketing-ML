"""Small offline checks for the prediction boundary, scoring and saved results."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from bank_marketing import DERIVED, LR, features, load_data, logistic, ordered_split, pipeline, threshold_table


ROOT = Path(__file__).resolve().parents[1]


class ProjectTests(unittest.TestCase):
    def test_order_and_leakage(self):
        raw = pd.DataFrame({"duration": range(100), "y": ["yes", "no"] * 50})
        train, validation, test = ordered_split(raw)
        self.assertEqual([len(train), len(validation), len(test)], [70, 15, 15])
        pd.testing.assert_index_equal(pd.concat([train, validation, test]).index, raw.index)
        for frame in (train, validation, test):
            self.assertNotIn("duration", frame)
            self.assertEqual(set(frame.y), {0, 1})

    def test_derived_inputs(self):
        frame = pd.DataFrame({
            "duration": [50, 90, 120], "y": [1, 0, 1], "pdays": [-1, 0, 60],
            "housing": ["no", "yes", "no"], "loan": ["no", "no", "yes"],
            "balance": [0, -5, 110],
        })
        x = features(frame)
        self.assertTrue({"duration", "y"}.isdisjoint(x.columns))
        self.assertEqual(x[DERIVED].values.tolist(), [[0, 0, 0], [1, 1, 1], [1, 0, 1]])
        self.assertIn("duration", frame)

    def test_validation_ranking(self):
        models = pd.read_csv(ROOT / "results/Model_Comparison.csv")
        expected = 0.50 * models["F1-Score"] + 0.30 * models["Average Precision"] + 0.20 * models["ROC-AUC"]
        np.testing.assert_allclose(models["Selection Score"], expected)
        self.assertEqual(len(models), 9)
        self.assertEqual(models.loc[expected.idxmax(), "Model"], LR)

    def test_validation_cutoffs(self):
        table = pd.read_csv(ROOT / "results/Validation_Thresholds.csv")
        np.testing.assert_allclose(table.Threshold, np.arange(101) / 100)
        self.assertTrue((table.TP + table.FN == 781).all())
        self.assertTrue((table.TN + table.FP == 6001).all())
        self.assertTrue((table.TP + table.FP).is_monotonic_decreasing)
        self.assertEqual(table.loc[50, ["TN", "FP", "FN", "TP"]].tolist(), [4395, 1606, 369, 412])

    def test_held_out_metrics(self):
        tn, fp, fn, tp = 2510, 1604, 1047, 1621
        row = pd.read_csv(ROOT / "results/Test_Results.csv").iloc[0]
        self.assertAlmostEqual(row["Accuracy"], (tn + tp) / (tn + fp + fn + tp))
        self.assertAlmostEqual(row["Precision"], tp / (tp + fp))
        self.assertAlmostEqual(row["Recall"], tp / (tp + fn))
        self.assertAlmostEqual(row["F1-Score"], 2 * tp / (2 * tp + fp + fn))

    @unittest.skipUnless((ROOT / "data/bank-full.csv").exists(), "Run the quick benchmark to cache UCI data")
    def test_model_on_cached_data(self):
        train, val, test = ordered_split(load_data(ROOT / "data/bank-full.csv"))
        model = pipeline(logistic()).fit(features(train), train.y)
        pd.testing.assert_frame_equal(threshold_table(model, features(val), val.y),
                                      pd.read_csv(ROOT / "results/Validation_Thresholds.csv"))
        self.assertEqual(int((model.predict(features(test)) == test.y).sum()), 4131)


if __name__ == "__main__":
    unittest.main()
