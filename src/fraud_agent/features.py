"""One feature function shared by training and serving, so the two can't drift apart."""

import math
from datetime import datetime, timedelta

FEATURES = [
    "amount_log",
    "amount_ratio",
    "txns_last_hour",
    "new_device",
    "foreign",
    "risky_category",
    "night",
    "history_size",
]
RISKY = {"gift_cards", "crypto", "electronics"}
HISTORY_LIMIT = 50


def build_features(txn: dict, history: list[dict]) -> dict[str, float]:
    """`history` is the customer's most recent earlier transactions, at most HISTORY_LIMIT."""
    ts: datetime = txn["ts"]
    past = [h for h in history if h["ts"] < ts][:HISTORY_LIMIT]
    amounts = sorted(h["amount"] for h in past)
    typical = amounts[len(amounts) // 2] if amounts else txn["amount"]
    hour_ago = ts - timedelta(hours=1)
    return {
        "amount_log": math.log1p(txn["amount"]),
        "amount_ratio": txn["amount"] / max(typical, 1.0),
        "txns_last_hour": float(sum(h["ts"] >= hour_ago for h in past)),
        "new_device": float(bool(past) and txn["device_id"] not in {h["device_id"] for h in past}),
        "foreign": float(txn["country"] != txn["home_country"]),
        "risky_category": float(txn["category"] in RISKY),
        "night": float(ts.hour < 6),
        "history_size": float(len(past)),
    }


def strong_signals(f: dict[str, float]) -> int:
    """Count the warning signs an analyst would look for first."""
    return sum(
        [
            f["new_device"] == 1,
            f["foreign"] == 1,
            f["amount_ratio"] >= 4,
            f["txns_last_hour"] >= 3,
            f["risky_category"] == 1,
        ]
    )


def needs_review(score: float, threshold: float, f: dict[str, float]) -> bool:
    """The model can send a case to a person, but it can't clear one with obvious warning signs."""
    return score >= threshold or strong_signals(f) >= 2
