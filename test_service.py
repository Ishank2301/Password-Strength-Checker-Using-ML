"""Database-backed HTTP smoke check. Install httpx and run python test_service.py."""
import os
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        os.environ["APP_DB"] = str(Path(directory) / "test.sqlite3")
        import service
        with TestClient(service.app) as client:
            assert client.get("/").status_code == 200
            assert client.get("/api/health").json()["status"] == "ok"
            payload = {"features":[10, 4, 2, 3, 1, 7]}
            assert client.post("/api/predict",json={}).status_code == 422
            result = client.post("/api/predict",json=payload).json()
            assert 0 <= result["score"] <= 1
            from contextlib import closing
            with closing(service.connect()) as db:
                assert db.execute("SELECT SUM(completed) FROM activity").fetchone()[0] == 1
