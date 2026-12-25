"""HTTP API. It only records requests and queues work, so a slow LLM can't slow it down."""

import hmac
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from . import jobs
from .config import Settings, get_settings
from .db import audit, make_pool, setup
from .telemetry import setup_tracing, tracer


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    txn_id: str = Field(min_length=1, max_length=64, pattern=r"^[\w-]+$")
    customer_id: str = Field(min_length=1, max_length=64, pattern=r"^[\w-]+$")
    amount: float = Field(gt=0, le=1_000_000, allow_inf_nan=False)
    merchant: str = Field(min_length=1, max_length=200)
    category: str = Field(min_length=1, max_length=50)
    country: str = Field(pattern=r"^[A-Z]{2}$")
    home_country: str = Field(pattern=r"^[A-Z]{2}$")
    device_id: str = Field(min_length=1, max_length=64)
    ts: AwareDatetime


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["block", "clear"]
    reason: str = Field(min_length=3, max_length=500)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    analysts = dict(p.split(":", 1) for p in settings.analyst_keys.split(",") if ":" in p)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_tracing("fraud-api")
        app.state.pool = make_pool(settings.database_url)
        setup(app.state.pool)
        yield
        app.state.pool.close()

    app = FastAPI(title="Fraud Detection and Explanation Agent", lifespan=lifespan)

    def matches(given: str, expected: str) -> bool:
        return bool(expected) and hmac.compare_digest(given.encode(), expected.encode())

    def ingest(x_api_key: Annotated[str, Header()] = "") -> None:
        if not matches(x_api_key, settings.ingest_key):
            raise HTTPException(401, "Invalid API key")

    def analyst(x_api_key: Annotated[str, Header()] = "") -> str:
        for name, key in analysts.items():
            if matches(x_api_key, key):
                return name
        raise HTTPException(401, "Invalid API key")

    def connection(request: Request):
        with request.app.state.pool.connection() as conn:
            yield conn

    @app.post("/transactions", status_code=202, dependencies=[Depends(ingest)])
    def submit(txn: Transaction, conn=Depends(connection)) -> dict:
        row = txn.model_dump()
        with tracer.start_as_current_span("submit_transaction"), conn.transaction():
            created = conn.execute(
                "INSERT INTO transactions VALUES (%(txn_id)s, %(customer_id)s, %(amount)s, "
                "%(merchant)s, %(category)s, %(country)s, %(home_country)s, %(device_id)s, %(ts)s) "
                "ON CONFLICT (txn_id) DO NOTHING RETURNING txn_id",
                row,
            ).fetchone()
            if created is None:
                saved = conn.execute(
                    "SELECT * FROM transactions WHERE txn_id = %s", (txn.txn_id,)
                ).fetchone()
                if saved != row:
                    raise HTTPException(409, "txn_id was already used for a different transaction")
                return {"case_id": txn.txn_id, "duplicate": True}
            conn.execute(
                "INSERT INTO cases (case_id, status) VALUES (%s, 'queued')", (txn.txn_id,)
            )
            jobs.enqueue(conn, f"{txn.txn_id}:start", txn.txn_id, "start", {})
        return {"case_id": txn.txn_id, "duplicate": False}

    @app.get("/cases")
    def list_cases(
        status: str = "awaiting_review", _: str = Depends(analyst), conn=Depends(connection)
    ) -> list[dict]:
        return conn.execute(
            "SELECT case_id, status, score, recommendation, created_at FROM cases "
            "WHERE status = %s ORDER BY score DESC NULLS LAST LIMIT 100",
            (status,),
        ).fetchall()

    @app.get("/cases/{case_id}")
    def get_case(case_id: str, _: str = Depends(analyst), conn=Depends(connection)) -> dict:
        case = conn.execute("SELECT * FROM cases WHERE case_id = %s", (case_id,)).fetchone()
        if case is None:
            raise HTTPException(404, "Case not found")
        case["audit"] = conn.execute(
            "SELECT at, actor, event, detail FROM audit_log WHERE case_id = %s ORDER BY audit_id",
            (case_id,),
        ).fetchall()
        return case

    @app.post("/cases/{case_id}/decision", status_code=202)
    def decide(
        case_id: str,
        body: Decision,
        name: str = Depends(analyst),
        conn=Depends(connection),
    ) -> dict:
        with conn.transaction():
            # One atomic update, so if two analysts click together only the first one counts.
            won = conn.execute(
                "UPDATE cases SET status = 'decided', updated_at = now() "
                "WHERE case_id = %s AND status = 'awaiting_review' RETURNING case_id",
                (case_id,),
            ).fetchone()
            if won is None:
                raise HTTPException(409, "This case is not waiting for a decision")
            decision = {"action": body.action, "reason": body.reason, "analyst": name}
            jobs.enqueue(conn, f"{case_id}:decision", case_id, "decision", {"decision": decision})
            audit(conn, f"{case_id}:decided", case_id, name, "decided", decision)
        return {"case_id": case_id, "status": "decided"}

    @app.get("/health")
    def health(conn=Depends(connection)) -> dict:
        rows = conn.execute("SELECT status, count(*) AS n FROM jobs GROUP BY status").fetchall()
        return {"database": "ok", "jobs": {r["status"]: r["n"] for r in rows}}

    return app


