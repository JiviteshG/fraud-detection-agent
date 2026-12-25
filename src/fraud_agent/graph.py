"""The investigation graph.

score -> clear
      -> investigate (three checks in parallel) -> explain <-> verify -> human_review -> block/close
"""

import operator
import os
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, interrupt
from psycopg_pool import ConnectionPool

from .db import audit
from .explain import Explainer, Report, find_problems, template_report
from .features import HISTORY_LIMIT, build_features, needs_review, strong_signals
from .issuer import Issuer, IssuerUnavailable
from .model import Scorer
from .telemetry import traced

MAX_EXPLAIN_TRIES = 2


def merge_evidence(left: list[dict], right: list[dict]) -> list[dict]:
    """Reducer for parallel branches. Merging by ID means a replayed branch can't add duplicates."""
    merged = {e["id"]: e for e in [*left, *right]}
    return [merged[k] for k in sorted(merged)]


class CaseState(TypedDict, total=False):
    case_id: str
    features: dict[str, float]
    score: float
    evidence: Annotated[list[dict], merge_evidence]
    report: dict
    report_source: str
    problems: list[str]
    explain_tries: Annotated[int, operator.add]
    recommendation: str
    decision: dict
    outcome: str


class InvestigationState(TypedDict, total=False):
    features: dict[str, float]
    evidence: Annotated[list[dict], merge_evidence]


def recommend(features: dict[str, float]) -> str:
    """A plain rule, so nothing written by a merchant or an LLM can change the recommendation."""
    return "block" if strong_signals(features) >= 2 else "review"


def _crash_point(name: str) -> None:
    if os.environ.get("FRAUD_CRASH_AT") == name:
        os._exit(137)


def build_investigation(pool: ConnectionPool):
    """Subgraph: independent checks that run in parallel and share one evidence list."""

    @traced("check_spending")
    def check_spending(state: InvestigationState) -> dict:
        f = state["features"]
        text = (
            f"The amount is {f['amount_ratio']:.1f} times this customer's typical purchase, "
            f"based on {int(f['history_size'])} earlier purchases."
        )
        return {"evidence": [{"id": "SPEND-1", "text": text}]}

    @traced("check_behaviour")
    def check_behaviour(state: InvestigationState) -> dict:
        f = state["features"]
        found = []
        if f["txns_last_hour"]:
            text = f"There were {int(f['txns_last_hour'])} other purchases in the previous hour."
            found.append({"id": "SPEED-1", "text": text})
        if f["new_device"]:
            found.append({"id": "DEVICE-1", "text": "This customer has never used this device."})
        if f["foreign"]:
            found.append({"id": "PLACE-1", "text": "The purchase is outside the home country."})
        if f["risky_category"]:
            found.append({"id": "GOODS-1", "text": "The category is easy to resell."})
        return {"evidence": found}

    @traced("search_policies")
    def search_policies(state: InvestigationState) -> dict:
        f = state["features"]
        terms = ["unusual amount"] if f["amount_ratio"] >= 2 else []
        terms += ["rapid purchases"] if f["txns_last_hour"] else []
        terms += ["new device"] if f["new_device"] else []
        terms += ["foreign country"] if f["foreign"] else []
        terms += ["resell category"] if f["risky_category"] else []
        with pool.connection() as conn:
            rows = conn.execute(
                "SELECT policy_id, body FROM policies, websearch_to_tsquery('english', %s) q "
                "WHERE tsv @@ q ORDER BY ts_rank(tsv, q) DESC, policy_id LIMIT 3",
                (" or ".join(terms or ["blocking card"]),),
            ).fetchall()
        return {"evidence": [{"id": r["policy_id"], "text": r["body"]} for r in rows]}

    g = StateGraph(InvestigationState)
    for node in (check_spending, check_behaviour, search_policies):
        g.add_node(node.__name__, node)
        g.add_edge(START, node.__name__)
        g.add_edge(node.__name__, END)
    return g.compile()


def build_graph(
    pool: ConnectionPool,
    scorer: Scorer,
    checkpointer,
    explainer: Explainer | None = None,
    issuer: Issuer | None = None,
):
    issuer = issuer or Issuer(pool)

    @traced("score")
    def score(state: CaseState) -> dict:
        with pool.connection() as conn:
            txn = conn.execute(
                "SELECT * FROM transactions WHERE txn_id = %s", (state["case_id"],)
            ).fetchone()
            history = conn.execute(
                "SELECT * FROM transactions WHERE customer_id = %s AND ts < %s "
                "ORDER BY ts DESC LIMIT %s",
                (txn["customer_id"], txn["ts"], HISTORY_LIMIT),
            ).fetchall()
        features = build_features(txn, history)
        return {"features": features, "score": scorer.score(features)}

    def route_score(state: CaseState) -> Literal["clear", "investigate"]:
        flagged = needs_review(state["score"], scorer.review_threshold, state["features"])
        return "investigate" if flagged else "clear"

    def clear(state: CaseState) -> dict:
        return {"outcome": "cleared"}

    @traced("explain")
    def explain(state: CaseState) -> dict:
        if explainer is None:
            report = template_report(state["evidence"])
            return {"report": report.model_dump(), "report_source": "template", "problems": []}
        try:
            report = explainer(state["evidence"], state.get("problems", []))
            problems = find_problems(report, state["evidence"])
        except Exception as exc:  # an LLM outage must not stop an investigation
            return {"problems": [f"LLM failed: {type(exc).__name__}"], "explain_tries": 1}
        return {
            "report": report.model_dump(),
            "report_source": "llm",
            "problems": problems,
            "explain_tries": 1,
        }

    def route_report(state: CaseState) -> Literal["explain", "use_template", "human_review"]:
        if not state["problems"]:
            return "human_review"
        return "explain" if state["explain_tries"] < MAX_EXPLAIN_TRIES else "use_template"

    def use_template(state: CaseState) -> dict:
        report: Report = template_report(state["evidence"])
        return {"report": report.model_dump(), "report_source": "template_fallback"}

    def human_review(state: CaseState) -> dict:
        # LangGraph runs this node again from the top on resume, so nothing before
        # interrupt() may have a side effect.
        decision = interrupt({"recommendation": recommend(state["features"])})
        return {"decision": decision}

    def add_recommendation(state: CaseState) -> dict:
        return {"recommendation": recommend(state["features"])}

    def route_decision(state: CaseState) -> Literal["block_card", "close"]:
        return "block_card" if state["decision"]["action"] == "block" else "close"

    @traced("block_card")
    def block_card(state: CaseState) -> dict:
        case_id, decision = state["case_id"], state["decision"]
        with pool.connection() as conn:
            row = conn.execute(
                "SELECT customer_id FROM transactions WHERE txn_id = %s", (case_id,)
            ).fetchone()
        # The key comes from the case, not the attempt. A retry repeats the same request.
        key = f"{case_id}:block"
        result = issuer.block_card(row["customer_id"], key)
        _crash_point("after_block")
        with pool.connection() as conn:
            audit(conn, key, case_id, decision["analyst"], "card_blocked", result)
        return {"outcome": "blocked"}

    def close(state: CaseState) -> dict:
        return {"outcome": "closed_no_action"}

    g = StateGraph(CaseState)
    g.add_node("score", score)
    g.add_node("clear", clear)
    g.add_node("investigate", build_investigation(pool))
    g.add_node("add_recommendation", add_recommendation)
    g.add_node("explain", explain)
    g.add_node("use_template", use_template)
    g.add_node("human_review", human_review)
    g.add_node(
        "block_card",
        block_card,
        retry_policy=RetryPolicy(
            max_attempts=3, initial_interval=0.2, retry_on=IssuerUnavailable
        ),
    )
    g.add_node("close", close)
    g.add_edge(START, "score")
    g.add_conditional_edges("score", route_score)
    g.add_edge("investigate", "add_recommendation")
    g.add_edge("add_recommendation", "explain")
    g.add_conditional_edges("explain", route_report)
    g.add_edge("use_template", "human_review")
    g.add_conditional_edges("human_review", route_decision)
    for last in ("clear", "block_card", "close"):
        g.add_edge(last, END)
    return g.compile(checkpointer=checkpointer)
