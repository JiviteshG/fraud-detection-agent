from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import add_history, one, suspicious
from fastapi.testclient import TestClient

from fraud_agent.api import create_app

INGEST, ALICE, BOB = ({"X-API-Key": k} for k in ("ingest-key", "alice-key", "bob-key"))
BLOCK = {"action": "block", "reason": "Customer confirmed fraud"}


@pytest.fixture
def client(settings, pool):
    with TestClient(create_app(settings)) as client:
        yield client


def body(**changes) -> dict:
    row = suspicious(**changes)
    return row | {"ts": row["ts"].isoformat()}


def test_full_path_over_http(client, pool, make_worker):
    add_history(pool)
    assert client.post("/transactions", json=body(), headers=INGEST).status_code == 202
    worker = make_worker()
    worker.run_once()
    assert [c["case_id"] for c in client.get("/cases", headers=ALICE).json()] == ["T1"]
    assert client.post("/cases/T1/decision", json=BLOCK, headers=ALICE).status_code == 202
    worker.run_once()
    case = client.get("/cases/T1", headers=ALICE).json()
    assert case["status"] == "blocked"
    assert [(a["actor"], a["event"]) for a in case["audit"]] == [
        ("agent", "awaiting_review"),
        ("alice", "decided"),
        ("alice", "card_blocked"),
        ("agent", "blocked"),
    ]


def test_only_one_of_two_analysts_wins(client, pool, make_worker):
    add_history(pool)
    client.post("/transactions", json=body(), headers=INGEST)
    make_worker().run_once()
    with ThreadPoolExecutor(2) as threads:
        send = lambda h: client.post("/cases/T1/decision", json=BLOCK, headers=h)  # noqa: E731
        codes = sorted(r.status_code for r in threads.map(send, [ALICE, BOB]))
    assert codes == [202, 409]
    assert one(pool, "SELECT count(*) AS n FROM jobs WHERE kind = 'decision'")["n"] == 1


def test_resending_is_safe_but_changing_it_is_refused(client, pool):
    assert client.post("/transactions", json=body(), headers=INGEST).json()["duplicate"] is False
    assert client.post("/transactions", json=body(), headers=INGEST).json()["duplicate"] is True
    changed = client.post("/transactions", json=body(amount=5.0), headers=INGEST)
    assert changed.status_code == 409
    assert one(pool, "SELECT count(*) AS n FROM jobs")["n"] == 1


def test_keys_are_checked_and_not_interchangeable(client):
    assert client.post("/transactions", json=body()).status_code == 401
    assert client.post("/transactions", json=body(), headers=ALICE).status_code == 401
    assert client.get("/cases").status_code == 401
    assert client.get("/cases", headers=INGEST).status_code == 401


def test_api_is_closed_when_no_keys_are_set(settings, pool):
    locked = settings.model_copy(update={"analyst_keys": "", "ingest_key": ""})
    with TestClient(create_app(locked)) as client:
        assert client.get("/cases", headers={"X-API-Key": ""}).status_code == 401
        assert client.post("/transactions", json=body()).status_code == 401


@pytest.mark.parametrize("bad", [{"amount": -1}, {"country": "Canada"}, {"extra": 1}])
def test_bad_input_is_rejected(bad, client):
    assert client.post("/transactions", json=body() | bad, headers=INGEST).status_code == 422
