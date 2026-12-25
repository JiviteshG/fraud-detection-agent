"""A small job queue in PostgreSQL. Delivery is at least once, so every step must be replay safe."""

import random

from opentelemetry import propagate
from psycopg.types.json import Jsonb


def enqueue(conn, dedupe_key: str, case_id: str, kind: str, payload: dict) -> bool:
    carrier: dict[str, str] = {}
    propagate.inject(carrier)  # keep one trace across the API and the worker
    row = conn.execute(
        "INSERT INTO jobs (dedupe_key, case_id, kind, payload) VALUES (%s, %s, %s, %s) "
        "ON CONFLICT (dedupe_key) DO NOTHING RETURNING job_id",
        (dedupe_key, case_id, kind, Jsonb({**payload, "_trace": carrier})),
    ).fetchone()
    return row is not None


def claim(conn, lease_seconds: int) -> dict | None:
    """Take one ready job, or one whose worker died and let its lease expire.
    SKIP LOCKED lets many workers claim at once without blocking or sharing a job."""
    return conn.execute(
        """
        UPDATE jobs SET status = 'running', attempts = attempts + 1,
               lease_until = now() + make_interval(secs => %s)
        WHERE job_id = (
            SELECT job_id FROM jobs
            WHERE (status = 'queued' AND run_after <= now())
               OR (status = 'running' AND lease_until < now())
            ORDER BY run_after, job_id
            FOR UPDATE SKIP LOCKED LIMIT 1
        )
        RETURNING *
        """,
        (lease_seconds,),
    ).fetchone()


def finish(conn, job: dict) -> bool:
    """`attempts` works as a fencing token: a worker that lost its lease can't finish the job."""
    cur = conn.execute(
        "UPDATE jobs SET status = 'done', lease_until = NULL, last_error = NULL "
        "WHERE job_id = %s AND attempts = %s AND status = 'running'",
        (job["job_id"], job["attempts"]),
    )
    return cur.rowcount == 1


def postpone(conn, job: dict, seconds: float) -> None:
    """Give the job back without using up an attempt."""
    conn.execute(
        "UPDATE jobs SET status = 'queued', attempts = attempts - 1, lease_until = NULL, "
        "run_after = now() + make_interval(secs => %s) "
        "WHERE job_id = %s AND attempts = %s AND status = 'running'",
        (seconds, job["job_id"], job["attempts"]),
    )


def fail(conn, job: dict, error: str, max_attempts: int) -> str:
    """Retry with exponential backoff and jitter, then park the job for a person to look at."""
    dead = job["attempts"] >= max_attempts
    delay = min(60, 2 ** job["attempts"]) * random.uniform(0.5, 1.0)
    conn.execute(
        "UPDATE jobs SET status = %s, last_error = %s, lease_until = NULL, "
        "run_after = now() + make_interval(secs => %s) WHERE job_id = %s AND attempts = %s",
        ("dead" if dead else "queued", error[:500], delay, job["job_id"], job["attempts"]),
    )
    return "dead" if dead else "queued"
