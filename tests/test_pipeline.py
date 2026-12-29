import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient


class ApiTests(unittest.TestCase):
    def test_validation_and_privacy(self):
        with patch("joblib.load") as load:
            load.return_value.predict.return_value = [1]
            load.return_value.predict_proba.return_value = [[.1, .8, .1]]
            from api.app import app
            client = TestClient(app)
            self.assertEqual(client.post("/predict", json={"password": ""}).status_code, 422)
            response = client.post("/predict", json={"password": "fictional sample"})
            self.assertEqual(response.json(), {"strength": "Medium", "confidence": .8})
            self.assertEqual(load.call_args.args[0].name, "lr_password_pipeline.pkl")
