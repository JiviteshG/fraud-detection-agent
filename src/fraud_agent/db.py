"""PostgreSQL schema and pool. Postgres holds graph state, the queue and the audit log."""

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    txn_id text PRIMARY KEY,
    customer_id text NOT NULL,
    amount double precision NOT NULL CHECK (amount > 0),
    merchant text NOT NULL,
    category text NOT NULL,
    country text NOT NULL,
    home_country text NOT NULL,
    device_id text NOT NULL,
    ts timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS transactions_customer_ts ON transactions (customer_id, ts DESC);

CREATE TABLE IF NOT EXISTS cases (
    case_id text PRIMARY KEY REFERENCES transactions (txn_id),
    status text NOT NULL,
    score double precision,
    recommendation text,
    report jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id bigserial PRIMARY KEY,
    dedupe_key text UNIQUE NOT NULL,
    case_id text NOT NULL,
    kind text NOT NULL,
    payload jsonb NOT NULL,
    status text NOT NULL DEFAULT 'queued',
    attempts int NOT NULL DEFAULT 0,
    run_after timestamptz NOT NULL DEFAULT now(),
    lease_until timestamptz,
    last_error text
);
CREATE INDEX IF NOT EXISTS jobs_ready ON jobs (run_after) WHERE status IN ('queued', 'running');

CREATE TABLE IF NOT EXISTS audit_log (
    audit_id bigserial PRIMARY KEY,
    dedupe_key text UNIQUE NOT NULL,
    case_id text NOT NULL,
    actor text NOT NULL,
    event text NOT NULL,
    detail jsonb NOT NULL,
    at timestamptz NOT NULL DEFAULT now()
);
CREATE OR REPLACE FUNCTION audit_is_append_only() RETURNS trigger AS $$
BEGIN RAISE EXCEPTION 'audit_log is append only'; END $$ LANGUAGE plpgsql;
CREATE OR REPLACE TRIGGER audit_no_change BEFORE UPDATE OR DELETE ON audit_log
    FOR EACH ROW EXECUTE FUNCTION audit_is_append_only();

CREATE TABLE IF NOT EXISTS policies (
    policy_id text PRIMARY KEY,
    title text NOT NULL,
    body text NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', title || ' ' || body)) STORED
);

-- Stands in for the card issuer's own system. The agent never reads or joins these tables.
CREATE SCHEMA IF NOT EXISTS issuer;
CREATE TABLE IF NOT EXISTS issuer.blocks (
    idempotency_key text PRIMARY KEY,
    customer_id text NOT NULL,
    blocked_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS issuer.requests (
    request_id bigserial PRIMARY KEY,
    idempotency_key text NOT NULL
);
"""


def make_pool(url: str, max_size: int = 10) -> ConnectionPool:
    # autocommit and dict_row are what LangGraph's PostgresSaver requires.
    kwargs = {"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0}
    return ConnectionPool(url, min_size=1, max_size=max_size, kwargs=kwargs, open=True)


def setup(pool: ConnectionPool) -> None:
    from langgraph.checkpoint.postgres import PostgresSaver

    from .policies import POLICIES

    with pool.connection() as conn:
        # Several processes may start together, so only one runs the migration at a time.
        conn.execute("SELECT pg_advisory_lock(727001)")
        try:
            conn.execute(SCHEMA, prepare=False)
            for policy_id, title, body in POLICIES:
                conn.execute(
                    "INSERT INTO policies (policy_id, title, body) VALUES (%s, %s, %s) "
                    "ON CONFLICT (policy_id) DO UPDATE SET title = excluded.title, "
                    "body = excluded.body",
                    (policy_id, title, body),
                )
            PostgresSaver(conn).setup()
        finally:
            conn.execute("SELECT pg_advisory_unlock(727001)")


def audit(conn, key: str, case_id: str, actor: str, event: str, detail: dict) -> None:
    """Write one audit row. The key makes a replayed step a no-op instead of a duplicate."""
    conn.execute(
        "INSERT INTO audit_log (dedupe_key, case_id, actor, event, detail) "
        "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (dedupe_key) DO NOTHING",
        (key, case_id, actor, event, Jsonb(detail)),
    )
