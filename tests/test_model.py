import json
from pathlib import Path

from conftest import NOW, txn

from fraud_agent.features import build_features


def test_future_transactions_cannot_leak_into_features():
    later = txn("later", amount=9999.0, ts=NOW.replace(hour=20))
    assert build_features(txn(), [later]) == build_features(txn(), [])


def test_quality_gate(model_path):
    """CI fails, and nothing ships, if the fraud model gets worse than these limits."""
    m = json.loads(Path(model_path).with_name("metrics.json").read_text())
    assert m["pr_auc"] >= 0.82
    assert m["pr_auc"] > m["pr_auc_logistic_baseline"]
    assert m["recall_at_review"] >= 0.72
    assert m["precision_model_only"] >= 0.85
    assert m["precision_at_review"] >= 0.55  # lower on purpose, the warning sign rule adds cases
    assert m["share_sent_to_review"] <= 0.04
