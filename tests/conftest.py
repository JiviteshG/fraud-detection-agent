import os
import uuid
from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from fraud_agent.config import Settings
from fraud_agent.db import make_pool, setup
from fraud_agent.model import Scorer, train
from fraud_agent.worker import Worker

ADMIN_URL = os.environ.get(
    "FRAUD_TEST_DATABASE_URL", "postgresql://fraud:fraud@localhost:5433/fraud"
)
NOW = datetime(2026, 12, 1, 15, 0, tzinfo=UTC)


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("model") / "model.joblib")
    train(path)
    return path


@pytest.fixture(scope="session")
def scorer(model_path):
    return Scorer(model_path)


@pytest.fixture
def settings(model_path):
    """A new database for every test, so tests can't affect each other."""
    name = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        conn.execute(f"CREATE DATABASE {name}")
    yield Settings(
        _env_file=None,
        database_url=ADMIN_URL.rsplit("/", 1)[0] + "/" + name,
        model_path=model_path,
        analyst_keys="alice:alice-key,bob:bob-key",
        ingest_key="ingest-key",
        lease_seconds=2,
        max_attempts=3,
    )
    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        conn.execute(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
def pool(settings):
    pool = make_pool(settings.database_url)
    setup(pool)
    yield pool
    pool.close()


@pytest.fixture
def make_worker(pool, settings, scorer):
    return lambda **kw: Worker(pool, settings, scorer, **kw)


def txn(txn_id="T1", **changes) -> dict:
    base = {
        "txn_id": txn_id, "customer_id": "C1", "amount": 40.0, "merchant": "Corner Shop",
        "category": "groceries", "country": "CA", "home_country": "CA",
        "device_id": "d1", "ts": NOW,
    }
    return base | changes


def suspicious(txn_id="T1", **changes) -> dict:
    return txn(txn_id, amount=900.0, category="gift_cards", country="MX", device_id="new") | changes


def add_history(pool, count=20, customer_id="C1") -> None:
    with pool.connection() as conn:
        for i in range(count):
            ts = NOW - timedelta(days=i + 1)
            row = txn(f"{customer_id}-H{i}", customer_id=customer_id, ts=ts)
            insert(conn, row)


def insert(conn, row: dict) -> None:
    conn.execute(
        "INSERT INTO transactions VALUES (%(txn_id)s, %(customer_id)s, %(amount)s, %(merchant)s, "
        "%(category)s, %(country)s, %(home_country)s, %(device_id)s, %(ts)s)",
        row,
    )


def submit(pool, row: dict) -> str:
    from fraud_agent import jobs

    with pool.connection() as conn, conn.transaction():
        insert(conn, row)
        conn.execute("INSERT INTO cases (case_id, status) VALUES (%s, 'queued')", (row["txn_id"],))
        jobs.enqueue(conn, f"{row['txn_id']}:start", row["txn_id"], "start", {})
    return row["txn_id"]


def decide(pool, case_id: str, action="block") -> None:
    from fraud_agent import jobs

    decision = {"action": action, "reason": "test", "analyst": "alice"}
    with pool.connection() as conn:
        jobs.enqueue(conn, f"{case_id}:decision", case_id, "decision", {"decision": decision})


def one(pool, sql: str, *args):
    with pool.connection() as conn:
        return conn.execute(sql, args).fetchone()
