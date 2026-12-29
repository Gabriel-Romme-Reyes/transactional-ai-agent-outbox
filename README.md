# chat-automation

Clean-room Python / FastAPI / PostgreSQL reference implementation of an automated 1-to-1 messaging engine built around a **split Policy Brain + Voice Writer**, fail-closed human-takeover locks, a `SKIP LOCKED` transactional outbox, and deterministic SHA-256 A/B holdouts.

> **Portfolio & Production Case Studies:** [gabriel-romme-reyes.github.io](https://gabriel-romme-reyes.github.io/)

---

## Why Split the Brain From the Writer?

Cramming strategy, pricing rules, escalation, and conversational voice into **one giant prompt** fails in production: the model breaks voice when following rules, invents prices when being persuasive, and drifts across prompt tweaks.

`chat-automation` splits inference into **two isolated roles** guarded by deterministic Python + PostgreSQL:

1. **Policy Brain (`src/chat_automation/brain.py`) — Decides *WHAT* to do (never writes prose):**
   A small JSON-schema constrained Instruct LLM outputs a strict `BrainDecision` (`reply`, `pitch_offer`, `escalate_human`, or `abstain`), a concise `objective`, an `allowed_offer_id`, and a `confidence` score. Deterministic code validates every field against the offer catalog *before* generating a single word.
2. **Voice Writer (`src/chat_automation/writer.py`) — Decides *HOW* to say it (never decides policy):**
   An isolated fine-tuned local model (e.g., LoRA served via `llama-server`) receives only the thread transcript plus the Brain's validated objective and offer metadata, producing `1–N` natural prose candidates.
3. **Fail-Closed Safety Gate & Reranker (`safety_gate.py` + `writer.py`):**
   Every candidate is checked deterministically (`$0`, `<1ms`) against verified catalog prices, forbidden promises, unfilled placeholders, and near-duplicate loops. Survivors are ranked on concision and novelty; if `0/N` pass, the runtime **visibly abstains**.
4. **Human-Takeover Custody Lock & Two-Phase `SKIP LOCKED` Outbox (`ownership.py` + `engine.py`):**
   If a live human rep enters a thread (or the Brain outputs `escalate_human`), custody locks fail-closed and cancel every armed follow-up timer and pending outbox row atomically. Approved sends drain concurrently via a two-phase PostgreSQL `SELECT ... FOR UPDATE SKIP LOCKED` worker (short claim transaction -> external HTTP transport outside DB locks -> short completion transaction) with DB-backed multi-worker tenant kill switches, unique idempotency keys, and deterministic SHA-256 control holdouts inside a tight `<=30m` attribution window.

---

## Architecture

```mermaid
flowchart LR
    IN["Inbound Webhook / PubSub"] --> ARB{"Fail-Closed Guard\n(Kill Switch · Holdout · Rep Lock)"}
    ARB -->|"Control Cohort"| CTRL["Suppress & Log\n(Causal Baseline)"]
    ARB -->|"Rep Active"| YIELD["Yield Immediately"]
    ARB -->|"Eligible"| BRAIN["1. Policy Brain (Small LLM)\nStrict JSON: action + offer_id"]
    BRAIN -->|"escalate_human"| ESC["Lock Thread to\nHuman Queue"]
    BRAIN -->|"Validated JSON"| WRITER["2. Isolated Voice Writer\n(Local LoRA · 1-N Drafts)"]
    WRITER --> GATE{"3. Safety Gate + Reranker\n(Price · Promise · Loop Checks)"}
    GATE -->|"0 / N Safe"| ABSTAIN["Visibly Abstain"]
    GATE -->|"Best Safe Draft"| OB[("4. PostgreSQL Outbox\n(SKIP LOCKED + Timer Wheel)")]
    OB -->|"Re-check Rep Lock"| SEND["External Transport\n(Durable Receipt ID)"]
    SEND --> LEDGER[("Attribution Ledger\n(<=30m Window · Treatment vs Control)")]
```

---

## Module Map

| File | Responsibility |
|---|---|
| `src/chat_automation/brain.py` | Strict `BrainDecision` JSON schema (`reply`, `pitch_offer`, `escalate_human`, `abstain`) + deterministic catalog & confidence validation. |
| `src/chat_automation/writer.py` | Isolated `VoiceWriter` interface + fail-closed safety filtering & lightweight candidate reranking (`select_best_safe_candidate`). |
| `src/chat_automation/safety_gate.py` | Deterministic `$0` guards blocking hallucinated prices, unauthorized promises, template leaks (`[name]`, `{{price}}`), and near-duplicate loops. |
| `src/chat_automation/ownership.py` | Atomic human-takeover lock (`acquire_human_takeover`) cancelling armed timers and pending outbox rows so AI never double-texts a human closer. |
| `src/chat_automation/holdout.py` | Deterministic SHA-256 customer cohort assignment (`treatment` vs. `control`) with zero drift across restarts. |
| `src/chat_automation/engine.py` | End-to-end runtime (`ChatAutomationEngine`), PostgreSQL `SKIP LOCKED` outbox worker, idempotent delivery receipts, and bounded `<=30m` attribution. |
| `src/chat_automation/api.py` | FastAPI control plane exposing inbound intake, human takeover, outbox dispatch, per-tenant kill switch, and treatment/control attribution metrics. |

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests
pytest -v
```

### Optional Local PostgreSQL

```bash
docker compose up -d postgres
```

---

## License

MIT — clean-room standalone reference architecture.
