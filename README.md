# Fraud Detection and Explanation Agent

[![CI](https://github.com/JiviteshG/fraud-detection-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/JiviteshG/fraud-detection-agent/actions/workflows/ci.yml)

A LangGraph agent that investigates suspicious card transactions, explains them with evidence, and
waits for an analyst before blocking a card. **You can kill it at any moment and it won't block the
same case twice.**

This is a personal project. It uses synthetic data and a simulated card issuer.

## How it works

```mermaid
flowchart LR
    API[FastAPI] --> Q[(Postgres queue)] --> W[Workers]
    W --> S[Score with ML]
    S -->|low risk| C[Clear]
    S -->|flagged| I
    subgraph I[Investigate in parallel]
        direction TB
        A1[Spending]
        A2[Behaviour]
        A3[Policy search]
    end
    I --> E[Explain] --> V{Citations and<br/>numbers valid?}
    V -->|no, retry once| E
    V -->|still no| T[Plain template] --> H
    V -->|yes| H[/Analyst decides/]
    H -->|block| B[Block card]
    H -->|clear| D[Close]
```

| Part | Job | What it is not allowed to do |
|---|---|---|
| ML model | Score the transaction | Clear a case that has two or more strong warning signs |
| LLM (optional) | Describe the evidence | Choose an action, or add facts without a source |
| Analyst | Approve or reject | Decide a case that was already decided |

## What happens when things break

| Failure | Result | Test |
|---|---|---|
| Worker is killed after the block, before saving | Another worker resumes. The issuer is asked twice and blocks once | `test_crash_after_blocking_never_blocks_twice` |
| Issuer replies too late | Retried with the same idempotency key | `test_issuer_outage_is_retried_with_the_same_key` |
| Slow worker loses its job to another one | Its late result is refused | `test_worker_that_lost_its_lease_cannot_finish` |
| Two analysts click at once | The first one counts, the second gets a 409 | `test_only_one_of_two_analysts_wins` |
| LLM is down or invents a number | The analyst gets a plain template | `test_invented_claims_never_reach_the_analyst` |
| A job keeps failing | It is parked and marked for a person | `test_job_that_keeps_failing_is_parked_for_a_person` |

The crash test kills a real process. It doesn't mock the crash.

## Results

Measured on the last 20% of the synthetic data by time (6,154 transactions, 2.4% fraud).

| Metric | Model only | Model plus warning sign rule |
|---|---|---|
| Recall | 0.796 | 0.810 |
| Precision | 0.951 | 0.633 |
| Sent to an analyst | - | 3.1% |

PR-AUC is 0.886, against 0.757 for logistic regression. CI fails if these drop below set limits.
These numbers describe synthetic data and say nothing about performance on real transactions.

**Why accept lower precision?** In a live run the model cleared a purchase that was 22 times the
normal amount, on a new device, in another country, for gift cards. It scored just under the
threshold because the account had little history. All the tests passed at the time. The rule now
sends cases like that to a person whatever the model says, and there is a test for it.

## Run it

```bash
docker compose up --build
```

Then open http://localhost:8000/docs. The demo keys are in `docker-compose.yml`. To run without
containers for the app:

```bash
docker compose up -d db
uv sync
cp .env.example .env
uv run fraud-agent train
uv run fraud-agent worker   # terminal 1
uv run fraud-agent api      # terminal 2
uv run pytest
```

Set `FRAUD_LLM_MODEL` (for example `openai:gpt-4o-mini`) to use an LLM. Without it, explanations come
from a template and nothing is sent to an outside service. Set `OTEL_EXPORTER_OTLP_ENDPOINT` to
export traces. One trace covers the API call and the worker.

## Design choices

- **Postgres for everything.** Graph checkpoints, the queue and the audit log share one database, so
  a new case and its job are saved together or not at all. A separate broker would need extra work
  to give the same guarantee.
- **At least once delivery plus idempotency.** Exactly once delivery isn't realistic across two
  systems, so steps are safe to repeat.
- **The LLM gets no tools.** It never sees the merchant name or customer ID, and a plain rule makes
  the recommendation, so prompt injection has nothing to take over.
- **One feature function** for training and serving, so the two can't drift apart.

## Limits

- The issuer is simulated. A real one must support idempotency keys for the guarantee to hold.
- The checker confirms citations and numbers, not whether the wording is fair, so the analyst always
  sees the raw evidence.
- API keys are fine for a demo. A real deployment needs single sign-on, roles and rate limits.
- The policies are examples written for this project, not AML guidance.
