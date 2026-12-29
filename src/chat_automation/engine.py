from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Protocol

from sqlalchemy import and_, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from chat_automation.brain import (
    BrainAction,
    BrainInput,
    OfferCatalogItem,
    PolicyBrain,
    validate_brain_decision,
)
from chat_automation.holdout import assign_cohort
from chat_automation.models import (
    AttributionEvent,
    Cohort,
    FollowUpTimer,
    Message,
    OutboxEvent,
    OutboxStatus,
    TenantControl,
    Thread,
    TimerStatus,
    utcnow,
)
from chat_automation.ownership import acquire_human_takeover, is_human_locked
from chat_automation.safety_gate import GatePolicy
from chat_automation.writer import VoiceWriter, WriterContext, select_best_safe_candidate


class MessageTransport(Protocol):
    def send(self, *, thread_id: str, body: str, idempotency_key: str) -> str:
        """Send a message externally and return a durable provider receipt ID."""


@dataclass(frozen=True)
class AutomationConfig:
    experiment_salt: str = "chat-auto-v1"
    holdout_ratio: float = 0.20
    attribution_window_minutes: int = 30
    follow_up_delay_minutes: int = 15
    claim_timeout_seconds: int = 120
    max_delivery_attempts: int = 3
    writer_candidates: int = 3
    catalog: tuple[OfferCatalogItem, ...] = ()
    gate_policy: GatePolicy = field(default_factory=GatePolicy)

    def catalog_map(self) -> dict[str, OfferCatalogItem]:
        return {item.offer_id: item for item in self.catalog}

    def effective_gate_policy(self, selected_offer: OfferCatalogItem | None) -> GatePolicy:
        allowed = set(self.gate_policy.allowed_prices_usd)
        if selected_offer is not None:
            allowed.add(selected_offer.price_usd)
        return GatePolicy(
            allowed_prices_usd=frozenset(allowed),
            min_confidence=self.gate_policy.min_confidence,
            max_similarity_ratio=self.gate_policy.max_similarity_ratio,
            max_length_chars=self.gate_policy.max_length_chars,
        )


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


@dataclass(frozen=True)
class ClaimedOutboxItem:
    """Immutable snapshot of a claimed outbox row dispatched outside any DB transaction."""

    outbox_id: int
    thread_id: str
    tenant_id: str
    payload_text: str
    idempotency_key: str


class ChatAutomationEngine:
    """Decoupled Brain -> Writer -> Safety Gate -> PostgreSQL SKIP LOCKED Outbox runtime."""

    def __init__(self, config: AutomationConfig | None = None) -> None:
        self.config = config or AutomationConfig()

    def set_tenant_kill_switch(
        self,
        session: Session,
        tenant_id: str,
        paused: bool,
        *,
        now: datetime | None = None,
    ) -> TenantControl:
        """Persist per-tenant kill-switch state in the database for multi-worker consistency."""
        current = _as_utc(now) or utcnow()
        control = session.get(TenantControl, tenant_id)
        if control is None:
            control = TenantControl(tenant_id=tenant_id, paused=paused, updated_at=current)
            session.add(control)
        else:
            control.paused = paused
            control.updated_at = current
        session.flush()
        return control

    def is_tenant_paused(self, session: Session, tenant_id: str) -> bool:
        control = session.get(TenantControl, tenant_id)
        return bool(control is not None and control.paused)

    def _get_or_create_thread(
        self,
        session: Session,
        *,
        thread_id: str,
        tenant_id: str,
        customer_id: str,
        now: datetime,
    ) -> Thread:
        thread = session.get(Thread, thread_id)
        if thread is not None:
            return thread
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
            updated_at=now,
        )
        session.add(thread)
        session.flush()
        return thread

    def _enqueue_outbox_with_timer(
        self,
        session: Session,
        *,
        thread: Thread,
        message_id: str,
        brain_action: str,
        brain_objective: str,
        selected_text: str,
        now: datetime,
    ) -> dict[str, object]:
        idempotency_key = f"reply:{thread.id}:{message_id}"
        outbox_row = OutboxEvent(
            thread_id=thread.id,
            idempotency_key=idempotency_key,
            brain_action=brain_action,
            brain_objective=brain_objective,
            payload_text=selected_text,
            status=OutboxStatus.PENDING,
            available_at=now,
            created_at=now,
        )
        try:
            with session.begin_nested():
                session.add(outbox_row)
                session.flush()
        except IntegrityError:
            return {"decision": "duplicate_ignored", "idempotency_key": idempotency_key}

        session.add(
            FollowUpTimer(
                thread_id=thread.id,
                step_name="nudge_15m",
                fire_at=now + timedelta(minutes=self.config.follow_up_delay_minutes),
                status=TimerStatus.ARMED,
            )
        )
        return {
            "decision": "enqueued",
            "outbox_id": outbox_row.id,
            "idempotency_key": idempotency_key,
            "brain_action": brain_action,
            "selected_text": selected_text,
            "cohort": thread.cohort,
        }

    def handle_inbound_message(
        self,
        session: Session,
        *,
        thread_id: str,
        tenant_id: str,
        customer_id: str,
        message_id: str,
        body: str,
        brain: PolicyBrain,
        writer: VoiceWriter,
        now: datetime | None = None,
    ) -> dict[str, object]:
        current = _as_utc(now) or utcnow()
        idempotency_key = f"reply:{thread_id}:{message_id}"
        existing_outbox = session.scalar(
            select(OutboxEvent.id).where(OutboxEvent.idempotency_key == idempotency_key)
        )
        if existing_outbox is not None:
            return {"decision": "duplicate_ignored", "idempotency_key": idempotency_key}

        thread = self._get_or_create_thread(
            session,
            thread_id=thread_id,
            tenant_id=tenant_id,
            customer_id=customer_id,
            now=current,
        )
        session.add(
            Message(thread_id=thread_id, sender_role="customer", body=body, created_at=current)
        )
        session.flush()

        if self.is_tenant_paused(session, tenant_id):
            return {"decision": "abstain", "reason": "tenant_kill_switch", "cohort": thread.cohort}
        if thread.cohort == Cohort.CONTROL.value:
            return {
                "decision": "holdout_suppressed",
                "reason": "control_cohort",
                "cohort": thread.cohort,
            }
        if is_human_locked(thread, now=current):
            return {"decision": "yield", "reason": "human_ownership_lock", "cohort": thread.cohort}

        history_rows = session.execute(
            select(Message.sender_role, Message.body)
            .where(Message.thread_id == thread_id)
            .order_by(Message.id.asc())
        ).all()
        recent_history = tuple((role, text) for role, text in history_rows[-12:])

        # Stage 1: Policy Brain decides WHAT to do (strict JSON schema, zero prose)
        brain_decision = brain.decide(
            BrainInput(
                thread_id=thread_id,
                inbound_text=body,
                recent_history=recent_history,
                available_offers=self.config.catalog,
            )
        )
        if brain_decision.action == BrainAction.ESCALATE_HUMAN:
            acquire_human_takeover(
                session, thread_id=thread_id, rep_id="escalation_queue", now=current
            )
            return {
                "decision": "escalated",
                "reason": brain_decision.reason or "brain_requested_human",
                "cohort": thread.cohort,
            }

        validation = validate_brain_decision(
            brain_decision,
            catalog=self.config.catalog_map(),
            min_confidence=self.config.gate_policy.min_confidence,
        )
        if not validation.valid:
            return {"decision": "abstain", "reason": validation.reason, "cohort": thread.cohort}

        # Stage 2 & 3: Isolated Voice Writer generates 1-N drafts -> Safety Gate + Reranker
        candidates = writer.generate_candidates(
            WriterContext(
                thread_id=thread_id,
                recent_history=recent_history,
                decision=brain_decision,
                offer=validation.selected_offer,
            ),
            num_candidates=self.config.writer_candidates,
        )
        prior_bot = [text for role, text in history_rows if role == "bot"]
        ranked = select_best_safe_candidate(
            candidates,
            prior_bot_messages=prior_bot,
            brain_confidence=brain_decision.confidence,
            policy=self.config.effective_gate_policy(validation.selected_offer),
        )
        if ranked.selected_text is None:
            return {
                "decision": "abstain",
                "reason": "all_candidates_rejected",
                "rejected": list(ranked.rejected_reasons),
                "cohort": thread.cohort,
            }

        return self._enqueue_outbox_with_timer(
            session,
            thread=thread,
            message_id=message_id,
            brain_action=brain_decision.action.value,
            brain_objective=brain_decision.objective,
            selected_text=ranked.selected_text,
            now=current,
        )

    def claim_pending_outbox(
        self,
        session: Session,
        *,
        batch_size: int = 20,
        now: datetime | None = None,
    ) -> tuple[list[ClaimedOutboxItem], list[dict[str, object]]]:
        """Claim pending rows via SELECT FOR UPDATE SKIP LOCKED inside a short DB transaction.

        Eligible rows transition to CLAIMED before the transaction commits so external HTTP
        transport I/O never holds PostgreSQL row locks or exhausts DB connection pools.
        """
        current = _as_utc(now) or utcnow()
        stale_before = current - timedelta(seconds=self.config.claim_timeout_seconds)
        stmt = (
            select(OutboxEvent)
            .where(
                or_(
                    and_(
                        OutboxEvent.status == OutboxStatus.PENDING,
                        OutboxEvent.available_at <= current,
                    ),
                    and_(
                        OutboxEvent.status == OutboxStatus.CLAIMED,
                        OutboxEvent.claimed_at.is_not(None),
                        OutboxEvent.claimed_at <= stale_before,
                    ),
                )
            )
            .order_by(OutboxEvent.id.asc())
            .limit(batch_size)
        )
        if session.bind is not None and session.bind.dialect.name == "postgresql":
            stmt = stmt.with_for_update(skip_locked=True)

        rows = list(session.scalars(stmt).all())
        claimed: list[ClaimedOutboxItem] = []
        cancelled: list[dict[str, object]] = []

        for row in rows:
            thread = session.get(Thread, row.thread_id)
            if (
                thread is None
                or self.is_tenant_paused(session, thread.tenant_id)
                or is_human_locked(thread, now=current)
            ):
                row.status = OutboxStatus.CANCELLED
                row.last_error = "cancelled_at_dispatch_lock_check"
                cancelled.append({"outbox_id": row.id, "status": row.status})
                continue

            if row.attempts >= self.config.max_delivery_attempts:
                row.status = OutboxStatus.FAILED
                row.last_error = "max_delivery_attempts_exceeded"
                cancelled.append({"outbox_id": row.id, "status": row.status})
                continue

            row.status = OutboxStatus.CLAIMED
            row.claimed_at = current
            row.attempts += 1
            claimed.append(
                ClaimedOutboxItem(
                    outbox_id=row.id,
                    thread_id=row.thread_id,
                    tenant_id=thread.tenant_id,
                    payload_text=row.payload_text,
                    idempotency_key=row.idempotency_key,
                )
            )

        session.flush()
        return claimed, cancelled

    def complete_outbox_delivery(
        self,
        session: Session,
        *,
        outbox_id: int,
        receipt_id: str | None = None,
        error: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, object]:
        """Finalize a claimed outbox row in a short post-I/O transaction."""
        current = _as_utc(now) or utcnow()
        row = session.get(OutboxEvent, outbox_id)
        if row is None:
            raise KeyError(f"Unknown outbox_id: {outbox_id}")

        if error is not None:
            row.status = OutboxStatus.FAILED
            row.last_error = error
            session.flush()
            return {"outbox_id": row.id, "status": row.status, "error": error}

        row.status = OutboxStatus.SENT
        row.provider_receipt_id = receipt_id
        row.sent_at = current
        thread = session.get(Thread, row.thread_id)
        if thread is not None:
            thread.last_bot_sent_at = current
        session.add(
            Message(
                thread_id=row.thread_id,
                sender_role="bot",
                body=row.payload_text,
                created_at=current,
            )
        )
        session.flush()
        return {"outbox_id": row.id, "status": row.status, "receipt_id": receipt_id}

    def dispatch_pending_outbox(
        self,
        session_factory: sessionmaker[Session],
        *,
        transport: MessageTransport,
        batch_size: int = 20,
        now: datetime | None = None,
    ) -> list[dict[str, object]]:
        """Two-phase outbox worker: short SKIP LOCKED claim tx -> unlocked HTTP send -> finalize tx."""
        current = _as_utc(now) or utcnow()
        with session_factory.begin() as session:
            claimed, results = self.claim_pending_outbox(
                session, batch_size=batch_size, now=current
            )

        for item in claimed:
            try:
                receipt_id = transport.send(
                    thread_id=item.thread_id,
                    body=item.payload_text,
                    idempotency_key=item.idempotency_key,
                )
            except Exception as exc:  # noqa: BLE001 - outbox captures arbitrary transport errors
                with session_factory.begin() as session:
                    results.append(
                        self.complete_outbox_delivery(
                            session, outbox_id=item.outbox_id, error=str(exc), now=current
                        )
                    )
                continue

            with session_factory.begin() as session:
                results.append(
                    self.complete_outbox_delivery(
                        session, outbox_id=item.outbox_id, receipt_id=receipt_id, now=current
                    )
                )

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
