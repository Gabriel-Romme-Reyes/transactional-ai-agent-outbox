from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Protocol

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from outbox_agent.holdout import assign_cohort
from outbox_agent.models import (
    AttributionEvent,
    Cohort,
    FollowUpTimer,
    Message,
    OutboxEvent,
    OutboxStatus,
    Thread,
    TimerStatus,
    utcnow,
)
from outbox_agent.ownership import is_human_locked
from outbox_agent.safety_gate import GatePolicy, evaluate_draft


class MessageTransport(Protocol):
    def send(self, *, thread_id: str, body: str, idempotency_key: str) -> str:
        """Send a message externally and return a durable provider receipt ID."""


class DraftGenerator(Protocol):
    def generate(self, *, thread_id: str, inbound_text: str) -> tuple[str, float]:
        """Return (draft_text, retrieval_confidence_score)."""


@dataclass(frozen=True)
class EngineConfig:
    experiment_salt: str = "revival-v1"
    holdout_ratio: float = 0.20
    attribution_window_minutes: int = 30
    follow_up_delay_minutes: int = 15
    gate_policy: GatePolicy = field(default_factory=GatePolicy)


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


class OutboxAgentEngine:
    """Core state machine orchestrating ingestion, holdouts, locks, safety gates, and outbox."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.paused_tenants: set[str] = set()

    def set_tenant_kill_switch(self, tenant_id: str, paused: bool) -> None:
        if paused:
            self.paused_tenants.add(tenant_id)
        else:
            self.paused_tenants.discard(tenant_id)

    def handle_inbound_message(
        self,
        session: Session,
        *,
        thread_id: str,
        tenant_id: str,
        customer_id: str,
        message_id: str,
        body: str,
        generator: DraftGenerator,
        now: datetime | None = None,
    ) -> dict[str, object]:
        current = _as_utc(now) or utcnow()
        thread = session.get(Thread, thread_id)
        if thread is None:
            cohort = assign_cohort(
                customer_id,
                experiment_salt=self.config.experiment_salt,
                holdout_ratio=self.config.holdout_ratio,
            )
            thread = Thread(
                id=thread_id,
                tenant_id=tenant_id,
                customer_id=customer_id,
                cohort=cohort.value,
                updated_at=current,
            )
            session.add(thread)
            session.flush()

        session.add(Message(thread_id=thread_id, sender_role="customer", body=body, created_at=current))

        if tenant_id in self.paused_tenants:
            return {"decision": "abstain", "reason": "tenant_kill_switch", "cohort": thread.cohort}

        if thread.cohort == Cohort.CONTROL.value:
            return {"decision": "holdout_suppressed", "reason": "control_cohort", "cohort": thread.cohort}

        if is_human_locked(thread, now=current):
            return {"decision": "yield", "reason": "human_ownership_lock", "cohort": thread.cohort}

        draft_text, retrieval_score = generator.generate(thread_id=thread_id, inbound_text=body)
        prior_bot = list(
            session.scalars(
                select(Message.body)
                .where(Message.thread_id == thread_id, Message.sender_role == "bot")
                .order_by(Message.id.asc())
            ).all()
        )
        verdict = evaluate_draft(
            draft_text,
            prior_bot_messages=prior_bot,
            retrieval_score=retrieval_score,
            policy=self.config.gate_policy,
        )
        if not verdict.passed:
            return {
                "decision": "abstain",
                "reasons": list(verdict.reasons),
                "cohort": thread.cohort,
            }

        idempotency_key = f"reply:{thread_id}:{message_id}"
        outbox_row = OutboxEvent(
            thread_id=thread_id,
            idempotency_key=idempotency_key,
            payload_text=draft_text,
            status=OutboxStatus.PENDING,
            available_at=current,
            created_at=current,
        )
        try:
            with session.begin_nested():
                session.add(outbox_row)
                session.flush()
        except IntegrityError:
            return {"decision": "duplicate_ignored", "idempotency_key": idempotency_key}

        session.add(
            FollowUpTimer(
                thread_id=thread_id,
                step_name="nudge_15m",
                fire_at=current + timedelta(minutes=self.config.follow_up_delay_minutes),
                status=TimerStatus.ARMED,
            )
        )
        return {
            "decision": "enqueued",
            "outbox_id": outbox_row.id,
            "idempotency_key": idempotency_key,
            "cohort": thread.cohort,
        }

    def dispatch_pending_outbox(
        self,
        session: Session,
        *,
        transport: MessageTransport,
        batch_size: int = 20,
        now: datetime | None = None,
    ) -> list[dict[str, object]]:
        """Claim and dispatch pending rows using SELECT FOR UPDATE SKIP LOCKED on PostgreSQL."""
        current = _as_utc(now) or utcnow()
        stmt = (
            select(OutboxEvent)
            .where(
                OutboxEvent.status == OutboxStatus.PENDING,
                OutboxEvent.available_at <= current,
            )
            .order_by(OutboxEvent.id.asc())
            .limit(batch_size)
        )
        if session.bind is not None and session.bind.dialect.name == "postgresql":
            stmt = stmt.with_for_update(skip_locked=True)

        rows = list(session.scalars(stmt).all())
        results: list[dict[str, object]] = []

        for row in rows:
            thread = session.get(Thread, row.thread_id)
            if thread is None or thread.tenant_id in self.paused_tenants or is_human_locked(thread, now=current):
                row.status = OutboxStatus.CANCELLED
                row.last_error = "cancelled_at_dispatch_lock_check"
                results.append({"outbox_id": row.id, "status": row.status})
                continue

            row.status = OutboxStatus.CLAIMED
            row.attempts += 1
            try:
                receipt_id = transport.send(
                    thread_id=row.thread_id,
                    body=row.payload_text,
                    idempotency_key=row.idempotency_key,
                )
            except Exception as exc:  # noqa: BLE001 - outbox records arbitrary transport failures
                row.status = OutboxStatus.FAILED
                row.last_error = str(exc)
                results.append({"outbox_id": row.id, "status": row.status, "error": str(exc)})
                continue

            row.status = OutboxStatus.SENT
            row.provider_receipt_id = receipt_id
            row.sent_at = current
            thread.last_bot_sent_at = current
            session.add(
                Message(thread_id=row.thread_id, sender_role="bot", body=row.payload_text, created_at=current)
            )
            results.append({"outbox_id": row.id, "status": row.status, "receipt_id": receipt_id})

        return results

    def record_conversion(
        self,
        session: Session,
        *,
        thread_id: str,
        amount_usd: float,
        now: datetime | None = None,
    ) -> AttributionEvent:
        """Attribute a conversion to the bot ONLY inside the tight post-send window."""
        current = _as_utc(now) or utcnow()
        thread = session.get(Thread, thread_id)
        if thread is None:
            raise KeyError(f"Unknown thread_id: {thread_id}")

        last_sent = _as_utc(thread.last_bot_sent_at)
        minutes_since: float | None = None
        attributed = False
        if thread.cohort == Cohort.TREATMENT.value and last_sent is not None:
            delta_min = (current - last_sent).total_seconds() / 60.0
            minutes_since = round(delta_min, 2)
            attributed = 0.0 <= delta_min <= self.config.attribution_window_minutes

        event = AttributionEvent(
            thread_id=thread_id,
            cohort=thread.cohort,
            amount_usd=amount_usd,
            attributed_to_bot=attributed,
            minutes_since_bot_send=minutes_since,
            recorded_at=current,
        )
        session.add(event)
        session.flush()
        return event

    def attribution_summary(self, session: Session) -> dict[str, dict[str, float | int]]:
        """Aggregate canonical treatment vs. control revenue for causal lift inspection."""
        rows = session.execute(
            select(
                AttributionEvent.cohort,
                func.count(AttributionEvent.id),
                func.coalesce(func.sum(AttributionEvent.amount_usd), 0.0),
            ).group_by(AttributionEvent.cohort)
        ).all()
        summary: dict[str, dict[str, float | int]] = {
            Cohort.TREATMENT.value: {"conversions": 0, "revenue_usd": 0.0},
            Cohort.CONTROL.value: {"conversions": 0, "revenue_usd": 0.0},
        }
        for cohort, count, rev in rows:
            summary[cohort] = {"conversions": int(count), "revenue_usd": round(float(rev), 2)}
        return summary
