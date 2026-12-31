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
from pydantic import BaseModel, Field, ConfigDict
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parent
DB = Path(os.environ.get("APP_DB", ROOT / "application.sqlite3"))
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.exception_handler(RequestValidationError)
async def invalid_payload(request, error):
    # Framework validation details can include a complete copy of the input.
    return JSONResponse({"detail": "Invalid request body"}, status_code=422)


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
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    features: list[int] = Field(min_length=6, max_length=6)


@app.post("/api/predict")
def predict(data: Request):
    x = data.features
    length, lower, upper, digits, other, distinct = x
    groups = (lower, upper, digits, other)
    # Printable ASCII has 26 lowercase, 26 uppercase, 10 digits and 33 others.
    minimum = sum(count > 0 for count in groups)
    maximum = sum(min(count, size) for count, size in zip(groups, (26, 26, 10, 33)))
    if (not 1 <= length <= 128 or min(groups) < 0 or sum(groups) != length
            or not minimum <= distinct <= maximum):
        raise HTTPException(422, "Inconsistent character counts")
    scores = [bias + sum(w * v for w, v in zip(weights, x))
              for weights, bias in zip(model["weights"], model["bias"])]
    top = max(scores)
    probability = 1 / sum(math.exp(s - top) for s in scores)
    record()
    return {"label": scores.index(top), "score": probability}
