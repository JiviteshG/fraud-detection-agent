"""Seeded synthetic transactions. No real customer data is used anywhere in this project."""

import random
from datetime import UTC, datetime, timedelta

CATEGORIES = ["groceries", "fuel", "dining", "travel", "clothing", "electronics", "gift_cards"]
COUNTRIES = ["CA", "US", "GB", "FR", "MX", "IN"]
START = datetime(2026, 1, 1, tzinfo=UTC)


def generate(customers: int = 500, per_customer: int = 60, seed: int = 7) -> list[dict]:
    """Normal and fraudulent behaviour overlap on purpose: honest customers travel and buy phones,
    and some fraud looks ordinary. A perfect score on this data would mean a leak."""
    rng = random.Random(seed)
    rows: list[dict] = []
    for c in range(customers):
        cid, home = f"C{c:05d}", rng.choice(COUNTRIES[:3])
        spend = rng.lognormvariate(3.6, 0.5)
        devices = [f"{cid}-d0"]
        ts = START + timedelta(hours=rng.uniform(0, 72))

        def add(when, amount, country, device, category, fraud, cid=cid, home=home):
            rows.append(
                {
                    "txn_id": f"T{len(rows):07d}",
                    "customer_id": cid,
                    "amount": round(max(amount, 1.0), 2),
                    "merchant": f"{category}-{rng.randint(1, 400)}",
                    "category": category,
                    "country": country,
                    "home_country": home,
                    "device_id": device,
                    "ts": when,
                    "fraud": fraud,
                }
            )

        for i in range(per_customer):
            ts += timedelta(hours=rng.expovariate(1 / 40))
            if rng.random() < 0.02:
                devices.append(f"{cid}-d{len(devices)}")
            amount = spend * rng.lognormvariate(0, 0.6) * (6 if rng.random() < 0.02 else 1)
            country = home if rng.random() < 0.95 else rng.choice(COUNTRIES)
            category = rng.choices(CATEGORIES, [30, 15, 20, 5, 12, 6, 3])[0]
            add(ts, amount, country, rng.choice(devices[-2:]), category, 0)
            if i < 1 or rng.random() > 0.012:
                continue
            kind = rng.random()
            device = f"stolen-{rng.randint(0, 10**9)}"
            if kind < 0.5:  # account takeover
                away = rng.choice(COUNTRIES)
                add(ts + timedelta(hours=2), spend * rng.uniform(2, 10), away, device,
                    rng.choice(["electronics", "gift_cards"]), 1)
            elif kind < 0.85:  # card testing burst
                for k in range(rng.randint(3, 6)):
                    add(ts + timedelta(hours=1, minutes=4 * k), rng.uniform(1, 30), home, device,
                        rng.choice(CATEGORIES), 1)
            else:  # quiet fraud that looks normal
                add(ts + timedelta(hours=3), spend * rng.lognormvariate(0.3, 0.6), home,
                    devices[0], category, 1)
    rows.sort(key=lambda r: r["ts"])
    return rows
