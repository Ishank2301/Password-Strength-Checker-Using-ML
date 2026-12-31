"""Check identical input contracts on both SQLite deployments."""
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent


class ContractTests(unittest.TestCase):
    def test_services(self):
        with tempfile.TemporaryDirectory() as tmp:
            from unittest.mock import patch
            out = Path(tmp) / "release"
            subprocess.run([sys.executable, "prepare_release.py", str(out)], cwd=ROOT, check=True)
            with patch.dict(os.environ, APP_DB=str(Path(tmp) / "test.db")):
                for path in (ROOT / "service.py", out / "main.py"):
                    with self.subTest(target=path.name):
                        spec = importlib.util.spec_from_file_location("contract", path)
                        module = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(module)
                        with TestClient(module.app) as client:
                            self.check_api(client)

    def check_api(self, client):
        def post(payload):
            return client.post("/api/predict", json=payload)

        for valid in ([4, 1, 1, 1, 1, 4], [128, 0, 0, 128, 0, 10], [1, 0, 0, 0, 1, 1]):
            self.assertTrue(math.isfinite(post({"features": valid}).json()["score"]))
        for invalid in ([4, 1, 1, 1, 1, 3], [1, 1, 1, 1, 1, 4], [11, 0, 0, 11, 0, 11],
                        [1, 1.0, 0, 0, 0, 1], [1, True, 0, 0, 0, 1], [1, -1, 2, 0, 0, 1]):
            self.assertEqual(post({"features": invalid}).status_code, 422)
        response = post({"features": [1, 1, 0, 0, 0, 1], "source": "fictional"})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("fictional", response.text)
