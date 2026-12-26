from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from outbox_agent.models import (
    FollowUpTimer,
    Message,
    OutboxEvent,
    OutboxStatus,
    Thread,
    TimerStatus,
    utcnow,
)


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def is_human_locked(thread: Thread, now: datetime | None = None) -> bool:
    """Fail-closed check: return True whenever a human rep owns or recently touched the thread."""
    if thread.automation_paused:
        return True
    if thread.human_owner_id is not None:
        return True
    locked_until = _as_utc(thread.human_locked_until)
    if locked_until is not None:
        current = _as_utc(now) or utcnow()
        if locked_until > current:
            return True
    return False


def acquire_human_takeover(
    session: Session,
    *,
    thread_id: str,
    rep_id: str,
    rep_message: str | None = None,
    cooldown_minutes: int = 120,
    now: datetime | None = None,
) -> dict[str, int]:
    """Atomically transfer custody to a human rep and cancel all armed bot work.

    Prevents the classic autonomous-agent failure mode where a queued bot nudge fires
    minutes after a human closer enters the conversation.
    """
    current = _as_utc(now) or utcnow()
    thread = session.get(Thread, thread_id)
    if thread is None:
        raise KeyError(f"Unknown thread_id: {thread_id}")

    thread.human_owner_id = rep_id
    thread.human_locked_until = current + timedelta(minutes=cooldown_minutes)

    if rep_message:
        session.add(Message(thread_id=thread_id, sender_role="human", body=rep_message, created_at=current))

    timers = session.scalars(
        select(FollowUpTimer).where(
            FollowUpTimer.thread_id == thread_id,
            FollowUpTimer.status == TimerStatus.ARMED,
        )
    ).all()
    for timer in timers:
        timer.status = TimerStatus.CANCELLED
        timer.cancel_reason = f"human_takeover:{rep_id}"

    pending_outbox = session.scalars(
        select(OutboxEvent).where(
            OutboxEvent.thread_id == thread_id,
            OutboxEvent.status == OutboxStatus.PENDING,
        )
    ).all()
    for event in pending_outbox:
        event.status = OutboxStatus.CANCELLED
        event.last_error = f"human_takeover:{rep_id}"

    return {"cancelled_timers": len(timers), "cancelled_outbox": len(pending_outbox)}
