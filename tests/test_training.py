import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

from train import FEATURES, TARGET, balance_training, train


class TrainingTests(unittest.TestCase):
    def test_sampling_and_training_contract(self):
        # Synthetic fixture checks wiring only; it is not performance evidence.
        rows = []
        for i in range(240):
            fraud = int(i % 8 == 0)
            rows.append({"type": "PAYMENT" if i % 2 else "TRANSFER",
                         "amount": 20 + i, "step": i + 1, TARGET: fraud})
        data = pd.DataFrame(rows)
        sampled = balance_training(data, max_majority_ratio=2)
        self.assertEqual(int(sampled[TARGET].sum()), int(data[TARGET].sum()))
        self.assertLessEqual(len(sampled) - int(sampled[TARGET].sum()), 2 * int(sampled[TARGET].sum()))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data.to_csv(root / "fixture.csv", index=False)
            model_path = root / "pipeline.joblib"
            report = train(root / "fixture.csv", model_path)
            self.assertIn("average_precision", report["test_metrics"])
            self.assertGreaterEqual(report["decision_threshold"], 0)
            self.assertLessEqual(report["decision_threshold"], 1)
            self.assertIn("default_threshold_test_metrics", report)
            self.assertEqual(sum(report["test_distribution"].values()), 36)
            self.assertTrue(model_path.with_suffix(".metrics.json").exists())
            model = joblib.load(model_path)
            self.assertEqual(len(model.predict(data[FEATURES].iloc[:1])), 1)


if __name__ == "__main__":
    unittest.main()
