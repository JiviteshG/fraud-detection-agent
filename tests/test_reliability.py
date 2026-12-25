"""Crash and concurrency tests. The crash test kills a real process, it doesn't mock one."""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from conftest import add_history, decide, one, submit, suspicious, txn

from fraud_agent import jobs

RUN_ONE = "from fraud_agent.cli import make_worker; make_worker().run_once()"


def run_process(settings, **extra) -> int:
    env = os.environ | {
        "FRAUD_DATABASE_URL": settings.database_url,
        "FRAUD_MODEL_PATH": settings.model_path,
        "FRAUD_LEASE_SECONDS": "2",
        "FRAUD_LLM_MODEL": "",
    } | extra
    return subprocess.run([sys.executable, "-c", RUN_ONE], env=env, timeout=60).returncode


def test_crash_after_blocking_never_blocks_twice(pool, settings, make_worker):
    add_history(pool)
    submit(pool, suspicious())
    make_worker().run_once()
    decide(pool, "T1")

    # The worker dies after the issuer blocked the card and before anything was saved.
    assert run_process(settings, FRAUD_CRASH_AT="after_block") == 137
    assert one(pool, "SELECT status FROM jobs WHERE kind = 'decision'")["status"] == "running"
    assert one(pool, "SELECT count(*) AS n FROM issuer.blocks")["n"] == 1

    time.sleep(2.2)  # let the dead worker's lease expire
    assert run_process(settings) == 0
    assert one(pool, "SELECT status FROM cases")["status"] == "blocked"
    assert one(pool, "SELECT count(*) AS n FROM issuer.requests")["n"] == 2  # it did ask twice
    assert one(pool, "SELECT count(*) AS n FROM issuer.blocks")["n"] == 1  # but blocked once
    events = one(pool, "SELECT count(*) AS n FROM audit_log WHERE event = 'card_blocked'")
    assert events["n"] == 1


def test_many_workers_never_share_a_job(pool, make_worker):
    for i in range(24):
        submit(pool, txn(f"T{i}", customer_id=f"C{i}"))
    claimed = []

    def drain(_):
        while True:
            with pool.connection() as conn:
                job = jobs.claim(conn, 60)
            if job is None:
                return
            claimed.append(job["case_id"])

    with ThreadPoolExecutor(6) as threads:
        list(threads.map(drain, range(6)))
    assert sorted(claimed) == sorted(f"T{i}" for i in range(24))


def test_worker_that_lost_its_lease_cannot_finish(pool):
    submit(pool, txn())
    with pool.connection() as conn:
        slow = jobs.claim(conn, 0)
        time.sleep(0.05)
        current = jobs.claim(conn, 60)
        assert current["job_id"] == slow["job_id"]
        assert jobs.finish(conn, slow) is False
        assert jobs.finish(conn, current) is True


def test_two_workers_cannot_run_one_case(pool, make_worker):
    submit(pool, txn())
    with pool.connection() as other:
        other.execute("SELECT pg_advisory_lock(hashtextextended('T1', 0))")
        make_worker().run_once()
        other.execute("SELECT pg_advisory_unlock(hashtextextended('T1', 0))")
    job = one(pool, "SELECT * FROM jobs")
    assert (job["status"], job["attempts"]) == ("queued", 0)
    assert one(pool, "SELECT status FROM cases")["status"] == "queued"


def test_job_that_keeps_failing_is_parked_for_a_person(pool, make_worker, settings):
    submit(pool, txn())
    worker = make_worker()
    worker.graph.invoke = lambda *a, **k: 1 / 0
    for _ in range(settings.max_attempts):
        with pool.connection() as conn:
            conn.execute("UPDATE jobs SET run_after = now()")
        worker.run_once()
    job = one(pool, "SELECT * FROM jobs")
    assert job["status"] == "dead" and "ZeroDivisionError" in job["last_error"]
    assert one(pool, "SELECT status FROM cases")["status"] == "needs_attention"
    assert worker.run_once() is False


def test_repeated_start_job_does_not_restart_a_waiting_case(pool, make_worker):
    add_history(pool)
    submit(pool, suspicious())
    worker = make_worker()
    worker.run_once()
    with pool.connection() as conn:
        conn.execute("UPDATE jobs SET status = 'queued'")
    worker.run_once()
    assert one(pool, "SELECT status FROM cases")["status"] == "awaiting_review"
    n = one(pool, "SELECT count(*) AS n FROM audit_log WHERE event = 'awaiting_review'")["n"]
    assert n == 1
