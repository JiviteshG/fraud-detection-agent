"""Runs queued work through the graph. Safe to run many copies and safe to kill at any moment."""

import logging
import time

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from opentelemetry import propagate
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from . import jobs
from .config import Settings
from .db import audit
from .graph import build_graph
from .telemetry import tracer

log = logging.getLogger("fraud_agent.worker")


class Worker:
    def __init__(
        self, pool: ConnectionPool, settings: Settings, scorer, explainer=None, issuer=None
    ):
        self.pool, self.settings = pool, settings
        self.graph = build_graph(pool, scorer, PostgresSaver(pool), explainer, issuer)

    def run_once(self) -> bool:
        """Handle one job. Returns False when there was nothing to do."""
        with self.pool.connection() as conn:
            job = jobs.claim(conn, self.settings.lease_seconds)
        if job is None:
            return False
        if job["attempts"] > self.settings.max_attempts:  # it keeps killing its worker
            self._fail(job, "Worker died on every attempt")
            return True

        parent = propagate.extract(job["payload"].get("_trace", {}))
        with tracer.start_as_current_span(f"job.{job['kind']}", context=parent) as span:
            span.set_attribute("case.id", job["case_id"])
            span.set_attribute("job.attempt", job["attempts"])
            # The lock belongs to this connection, so Postgres frees it if the process dies.
            # It stops two workers running one case if a slow job outlives its lease.
            with self.pool.connection() as lock:
                got = lock.execute(
                    "SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS ok", (job["case_id"],)
                ).fetchone()["ok"]
                if not got:
                    jobs.postpone(lock, job, 1.0)
                    return True
                try:
                    self._advance(job)
                    self._save(job)
                except Exception as exc:
                    log.exception("job %s failed", job["job_id"])
                    span.record_exception(exc)
                    self._fail(job, f"{type(exc).__name__}: {exc}")
                finally:
                    lock.execute(
                        "SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (job["case_id"],)
                    )
        return True

    def _config(self, job: dict) -> dict:
        return {"configurable": {"thread_id": job["case_id"]}}

    def _advance(self, job: dict) -> None:
        """Work out where the case stopped from its saved state, then continue from there."""
        config = self._config(job)
        state = self.graph.get_state(config)
        if not state.values:
            step = {"case_id": job["case_id"]}
        elif state.interrupts:
            if job["kind"] != "decision":
                return  # a repeated start job, and the case is already waiting for a person
            step = Command(resume=job["payload"]["decision"])
        elif state.next:
            step = None  # the last worker died partway, so carry on from the checkpoint
        else:
            return  # already finished
        # "sync" saves each step before the next one starts.
        self.graph.invoke(step, config, durability="sync")

    def _save(self, job: dict) -> None:
        state = self.graph.get_state(self._config(job))
        v = state.values
        status = "awaiting_review" if state.interrupts else v["outcome"]
        report = {
            "source": v.get("report_source"),
            "claims": (v.get("report") or {}).get("claims", []),
            "evidence": v.get("evidence", []),
        }
        with self.pool.connection() as conn, conn.transaction():
            if not jobs.finish(conn, job):
                return
            conn.execute(
                "UPDATE cases SET status = %s, score = %s, recommendation = %s, report = %s, "
                "updated_at = now() WHERE case_id = %s",
                (status, v["score"], v.get("recommendation"), Jsonb(report), job["case_id"]),
            )
            audit(conn, f"{job['case_id']}:{status}", job["case_id"], "agent", status,
                  {"score": round(v["score"], 4)})

    def _fail(self, job: dict, error: str) -> None:
        with self.pool.connection() as conn, conn.transaction():
            if jobs.fail(conn, job, error, self.settings.max_attempts) == "dead":
                conn.execute(
                    "UPDATE cases SET status = 'needs_attention', updated_at = now() "
                    "WHERE case_id = %s",
                    (job["case_id"],),
                )
                audit(conn, f"job-{job['job_id']}:dead", job["case_id"], "agent",
                      "needs_attention", {"error": error[:200]})

    def run_forever(self, idle_seconds: float = 0.5) -> None:
        log.info("worker started")
        while True:
            try:
                if not self.run_once():
                    time.sleep(idle_seconds)
            except KeyboardInterrupt:
                return
            except Exception:  # for example, the database restarted
                log.exception("worker loop error")
                time.sleep(2)
