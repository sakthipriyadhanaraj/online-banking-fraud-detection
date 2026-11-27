import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from app import create_app


class StubModel:
    def predict(self, data):
        assert list(data.columns) == ["type", "amount", "step"]
        return [0]


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app(StubModel()).test_client()
        self.payload = dict(transaction_type="PAYMENT", amount=50, step=12)

    def test_json_prediction(self):
        response = self.client.post("/api/predict", json=self.payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["model_prediction"], 0)

    def test_alias(self):
        self.assertEqual(self.client.post("/predict", json=self.payload).status_code, 200)

    def test_reject_invalid_fields(self):
        for invalid in ({"amount": -1}, {"amount": "50"}, {"amount": True},
                        {"transaction_type": "INVALID"}, {"step": None}, {"step": 745}, {"step": 1.5}):
            with self.subTest(invalid=invalid):
                response = self.client.post("/api/predict", json=self.payload | invalid)
                self.assertEqual(response.status_code, 400)

    def test_missing_and_malformed_json(self):
        self.assertEqual(self.client.post("/api/predict", json={}).status_code, 400)
        self.assertEqual(self.client.post("/api/predict", data="{", content_type="application/json").status_code, 400)
        self.assertEqual(self.client.post("/api/predict", data="form").status_code, 415)

    def test_missing_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'missing.joblib')
            with patch.dict('os.environ', {'FRAUD_MODEL_PATH': path}):
                client = create_app().test_client()
                self.assertEqual(client.get('/api/health').status_code, 503)
                self.assertEqual(client.post('/api/predict', json=self.payload).status_code, 503)

    def test_health_and_ui(self):
        self.assertEqual(self.client.get("/api/health").status_code, 200)
        self.assertEqual(self.client.get("/").status_code, 200)


if __name__ == "__main__":
    unittest.main()
