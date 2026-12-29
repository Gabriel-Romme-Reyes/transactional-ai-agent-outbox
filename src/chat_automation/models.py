from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Cohort(StrEnum):
    TREATMENT = "treatment"
    CONTROL = "control"


class OutboxStatus(StrEnum):
    PENDING = "pending"
    CLAIMED = "claimed"
    SENT = "sent"
    CANCELLED = "cancelled"
    FAILED = "failed"


class TimerStatus(StrEnum):
    ARMED = "armed"
    FIRED = "fired"
    CANCELLED = "cancelled"


class TenantControl(Base):
    """Durable per-tenant kill switch shared across all API and worker processes."""

    __tablename__ = "tenant_controls"

    tenant_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    paused: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class Thread(Base):
    """Canonical state for a single 1-to-1 conversation thread."""

    __tablename__ = "threads"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    customer_id: Mapped[str] = mapped_column(String(64), index=True)
    cohort: Mapped[str] = mapped_column(String(16), nullable=False)
    human_owner_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    human_locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    automation_paused: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    last_bot_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class Message(Base):
    """Append-only conversation transcript feeding Brain context and loop guards."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    thread_id: Mapped[str] = mapped_column(ForeignKey("threads.id"), index=True)
    sender_role: Mapped[str] = mapped_column(String(16), nullable=False)  # customer | human | bot
    body: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class FollowUpTimer(Base):
    """Durable DB timer wheel for timed follow-ups (cancelled atomically on human reply)."""

    __tablename__ = "follow_up_timers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    thread_id: Mapped[str] = mapped_column(ForeignKey("threads.id"), index=True)
    step_name: Mapped[str] = mapped_column(String(64), nullable=False)
    fire_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    status: Mapped[str] = mapped_column(String(16), default=TimerStatus.ARMED, index=True)
    cancel_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)


class OutboxEvent(Base):
    """Transactional outbox drained concurrently via SELECT FOR UPDATE SKIP LOCKED."""

    __tablename__ = "outbox_events"
    __table_args__ = (
        UniqueConstraint("idempotency_key", name="uq_outbox_idempotency_key"),
        Index("ix_outbox_pending_available", "status", "available_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    thread_id: Mapped[str] = mapped_column(ForeignKey("threads.id"), index=True)
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=False)
    brain_action: Mapped[str] = mapped_column(String(32), nullable=False)
    brain_objective: Mapped[str] = mapped_column(String(256), nullable=False)
    payload_text: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(16), default=OutboxStatus.PENDING, nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    provider_receipt_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AttributionEvent(Base):
    """Canonical conversion ledger linking outcomes strictly within a bounded window."""

    __tablename__ = "attribution_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    thread_id: Mapped[str] = mapped_column(ForeignKey("threads.id"), index=True)
    cohort: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    amount_usd: Mapped[float] = mapped_column(Float, nullable=False)
    attributed_to_bot: Mapped[bool] = mapped_column(Boolean, nullable=False)
    minutes_since_bot_send: Mapped[float | None] = mapped_column(Float, nullable=True)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
