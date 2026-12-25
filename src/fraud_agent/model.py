"""Train and load the fraud score."""

import json
from collections import defaultdict, deque
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import generate
from .features import FEATURES, HISTORY_LIMIT, build_features, needs_review


def make_matrix(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    history: dict[str, deque] = defaultdict(lambda: deque(maxlen=HISTORY_LIMIT))
    x, y = [], []
    for row in rows:  # rows are in time order, so each one sees only its past
        past = history[row["customer_id"]]
        f = build_features(row, list(reversed(past)))
        x.append([f[name] for name in FEATURES])
        y.append(row["fraud"])
        past.append(row)
    return np.array(x), np.array(y)


def train(path: str, seed: int = 7) -> dict:
    """Split by time. The threshold comes from validation, the metrics from the unseen test."""
    x, y = make_matrix(generate(seed=seed))
    a, b = int(len(x) * 0.6), int(len(x) * 0.8)
    model = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.06, max_leaf_nodes=15, class_weight="balanced",
        early_stopping=False, random_state=seed,
    ).fit(x[:a], y[:a])
    baseline = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
    ).fit(x[:a], y[:a])

    val = model.predict_proba(x[a:b])[:, 1]
    review = float(np.quantile(val[y[a:b] == 1], 0.15))  # keep about 85% of known fraud
    test_y, test = y[b:], model.predict_proba(x[b:])[:, 1]
    # Measure what the graph really does: the model score plus the warning sign rule.
    by_model = test >= review
    flagged = np.array(
        [
            needs_review(s, review, dict(zip(FEATURES, row, strict=True)))
            for s, row in zip(test, x[b:], strict=True)
        ]
    )
    metrics = {
        "test_rows": len(test_y),
        "fraud_rate": round(float(test_y.mean()), 4),
        "pr_auc": round(float(average_precision_score(test_y, test)), 3),
        "pr_auc_logistic_baseline": round(
            float(average_precision_score(test_y, baseline.predict_proba(x[b:])[:, 1])), 3
        ),
        "recall_model_only": round(float(recall_score(test_y, by_model)), 3),
        "precision_model_only": round(float(precision_score(test_y, by_model)), 3),
        "recall_at_review": round(float(recall_score(test_y, flagged)), 3),
        "precision_at_review": round(float(precision_score(test_y, flagged)), 3),
        "share_sent_to_review": round(float(flagged.mean()), 4),
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "review_threshold": review, "metrics": metrics}, out)
    out.with_name("metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


class Scorer:
    def __init__(self, path: str):
        # joblib can run code on load, so only load files this project trained.
        bundle = joblib.load(path)
        self._model = bundle["model"]
        self.review_threshold: float = bundle["review_threshold"]

    def score(self, features: dict[str, float]) -> float:
        row = np.array([[features[name] for name in FEATURES]])
        return float(self._model.predict_proba(row)[0, 1])
