"""Fit a local demo on counts only. No character sequences are exported."""
import csv
import json
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent


def features(text):
    return [len(text), sum(c.islower() for c in text), sum(c.isupper() for c in text),
            sum(c.isdecimal() for c in text), sum(not c.isalnum() for c in text),
            len(set(text))]


if __name__ == "__main__":
    X, y = [], []
    with (ROOT / "data/processed/password_features.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["password"] and row["password"].isascii() and row["strength"] in ("0", "1", "2"):
                X.append(features(row["password"]))
                y.append(int(row["strength"]))
            if len(y) == 50000:
                break
    train, test, target, truth = train_test_split(X, y, stratify=y, random_state=42)
    model = LogisticRegression(max_iter=1000).fit(train, target)
    print(classification_report(truth, model.predict(test)))
    assert model.classes_.tolist() == [0, 1, 2]
    assert model.score(test, truth) > .8
    (ROOT / "web/model.json").write_text(json.dumps({
        "weights": model.coef_.tolist(), "bias": model.intercept_.tolist()
    }))
