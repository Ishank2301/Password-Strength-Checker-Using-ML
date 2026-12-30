"""Production HTTP service. The API and client share an origin."""
import json
import math
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
DB = Path(os.environ.get("APP_DB", ROOT / "application.sqlite3"))
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


def connect():
    return sqlite3.connect(DB, timeout=10)


@app.get("/")
def home():
    return FileResponse(ROOT / "client/index.html")


@app.get("/app.js")
def script():
    return FileResponse(ROOT / "client/app.js")


with closing(connect()) as db, db:
    db.execute("CREATE TABLE IF NOT EXISTS activity (day TEXT PRIMARY KEY, completed INTEGER NOT NULL)")


@app.get("/api/health")
def health():
    with closing(connect()) as db:
        db.execute("SELECT day FROM activity LIMIT 1").fetchone()
    return {"status": "ok", "database": "connected"}


def record():
    # Only a daily total is retained. Never store a message, sketch, feature vector or prediction.
    with closing(connect()) as db, db:
        db.execute("""INSERT INTO activity VALUES (date('now'), 1)
                   ON CONFLICT(day) DO UPDATE SET completed = completed + 1""")
        db.execute("DELETE FROM activity WHERE day < date('now', '-30 days')")


model = json.loads((ROOT / "web/model.json").read_text(encoding="utf-8"))


class Request(BaseModel):
    features: list[float] = Field(min_length=6, max_length=6)


@app.post("/api/predict")
def predict(data: Request):
    x = data.features
    if any(not math.isfinite(v) or v < 0 or v > 128 for v in x):
        raise HTTPException(422, "Invalid features")
    if not any(x):
        raise HTTPException(422, "Missing features")
    scores = [bias + sum(w * v for w, v in zip(weights, x))
              for weights, bias in zip(model["weights"], model["bias"])]
    top = max(scores)
    probability = 1 / sum(math.exp(s - top) for s in scores)
    record()
    return {"label": scores.index(top), "score": probability}
