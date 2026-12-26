# transactional-ai-agent-outbox

Production reference architecture for **safe, auditable 1-to-1 autonomous AI messaging** (inbound lead qualification, support triage, and follow-up automation) built with **Python, FastAPI, and PostgreSQL**.

> **Portfolio & Production Case Studies:** [gabriel-romme-reyes.github.io](https://gabriel-romme-reyes.github.io/)

---

## Why Naive AI Messaging Bots Break in Production

Most LLM webhook wrappers fail the first week they hit real customer traffic for five predictable reasons:

1. **Double-texting over live human reps:** A queued follow-up fires 4 minutes after a human closer takes over the thread.
2. **Duplicate sends on webhook retries:** Unbounded queue consumers or missing idempotency keys spam customers twice.
3. **Hallucinated pricing & unauthorized promises:** Unchecked prompts invent discounts or leak raw template placeholders (`[name]`, `{{price}}`).
4. **Fake ROI attribution:** Teams count every organic purchase as "AI-generated" without a real control holdout or tight post-send attribution window.
5. **No kill switch:** One bad prompt rollout burns through an entire tenant before anyone can halt sends.

This repository isolates the **deterministic backend control plane** that solves all five problems cleanly.

---

## Architecture

```mermaid
flowchart LR
    IN["Inbound Webhook / PubSub"] --> LOCK{"Fail-Closed Check\n(Kill Switch · Holdout · Rep Lock)"}
    LOCK -->|"Control Cohort"| CTRL["Suppress & Log\n(Causal Baseline)"]
    LOCK -->|"Rep Active"| YIELD["Yield Immediately\n(Zero Collisions)"]
    LOCK -->|"Eligible"| LLM["Bounded Draft Generator\n(Local LLM / Retrieval)"]
    LLM --> GATE{"Deterministic Safety Gate\n($0, <1ms)"}
    GATE -->|"Fail / Weak Evidence"| ABSTAIN["Visibly Abstain"]
    GATE -->|"Pass"| OB[("PostgreSQL Outbox\n(Unique Idempotency Key\n+ Durable Timer Wheel)")]
    OB -->|"SELECT ... FOR UPDATE\nSKIP LOCKED"| WORKER["Outbox Worker\n(Re-checks Rep Lock)"]
    WORKER --> SEND["External Transport\n(Durable Receipt ID)"]
    SEND --> LEDGER[("Attribution Ledger\n(<=30m Window · Treatment vs Control)")]
```

### Key Patterns Implemented

| Module | Production Invariant |
|---|---|
| `src/outbox_agent/models.py` | Lean 5-table SQLAlchemy 2.0 schema (`threads`, `messages`, `follow_up_timers`, `outbox_events`, `attribution_events`) with unique `idempotency_key` enforcement. |
| `src/outbox_agent/ownership.py` | **Fail-closed human-takeover lock:** `acquire_human_takeover()` atomically locks the thread to the human rep and cancels every armed follow-up timer and pending outbox row. |
| `src/outbox_agent/holdout.py` | **Deterministic SHA-256 cohort assignment:** Zero cohort drift across restarts/retries so treatment vs. control revenue lift is auditable. |
| `src/outbox_agent/safety_gate.py` | **Deterministic abstention gate:** Blocks hallucinated prices outside an explicit catalog allowlist, forbidden promises, unfilled placeholders, weak retrieval evidence, and near-duplicate reply loops. |
| `src/outbox_agent/engine.py` | **Transactional outbox worker:** Uses PostgreSQL `SELECT ... FOR UPDATE SKIP LOCKED` for horizontal concurrency, re-verifies human locks right before external dispatch, and enforces a bounded attribution window (`<=30m`). |
| `src/outbox_agent/api.py` | FastAPI control plane exposing inbound intake, human takeover, outbox dispatch, per-tenant kill switch, and canonical treatment/control attribution metrics. |

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

### PostgreSQL Local Stack (Optional)

```bash
docker compose up -d postgres
```

---

## Design Philosophy

- **Deterministic code owns state, concurrency, and safety invariants** (`SKIP LOCKED`, unique keys, rep custody locks, price allowlists).
- **Models own bounded language generation only** — and visibly abstain whenever evidence or policy checks fail.
- **Revenue claims require counterfactual proof** — deterministic hash holdouts reconciled against a canonical ledger inside a tight post-send window.

---

## License

MIT — built clean-room as a standalone reference architecture.
