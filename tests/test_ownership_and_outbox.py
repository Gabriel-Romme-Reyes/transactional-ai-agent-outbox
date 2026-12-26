from datetime import UTC, datetime, timedelta

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from outbox_agent.engine import EngineConfig, OutboxAgentEngine
from outbox_agent.holdout import assign_cohort
from outbox_agent.models import (
    Base,
    Cohort,
    FollowUpTimer,
    OutboxEvent,
    OutboxStatus,
    TimerStatus,
)
from outbox_agent.ownership import acquire_human_takeover
from outbox_agent.safety_gate import GatePolicy


class StubGenerator:
    def __init__(self, reply: str = "Our Starter plan is $49/mo. Want to book a call?", score: float = 0.9):
        self.reply = reply
        self.score = score

    def generate(self, *, thread_id: str, inbound_text: str) -> tuple[str, float]:
        return self.reply, self.score


class StubTransport:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.sent: list[tuple[str, str, str]] = []

    def send(self, *, thread_id: str, body: str, idempotency_key: str) -> str:
        if self.fail:
            raise RuntimeError("upstream_timeout")
        self.sent.append((thread_id, body, idempotency_key))
        return f"rcpt-{len(self.sent)}"


def _make_session_factory():
    eng = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng, expire_on_commit=False)


def _find_customer_in(target: Cohort, salt: str = "revival-v1") -> str:
    for i in range(1, 500):
        cid = f"cust-{i}"
        if assign_cohort(cid, experiment_salt=salt, holdout_ratio=0.2) == target:
            return cid
    raise AssertionError("No customer found for cohort")


def test_full_treatment_outbox_idempotency_and_bounded_attribution():
    SessionLocal = _make_session_factory()
    cfg = EngineConfig(
        attribution_window_minutes=30,
        gate_policy=GatePolicy(allowed_prices_usd=frozenset({49.0})),
    )
    engine = OutboxAgentEngine(cfg)
    gen = StubGenerator()
    transport = StubTransport()
    cid = _find_customer_in(Cohort.TREATMENT)
    t0 = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)

    with SessionLocal.begin() as s:
        res1 = engine.handle_inbound_message(
            s,
            thread_id="th-1",
            tenant_id="acme",
            customer_id=cid,
            message_id="msg-1",
            body="How much is starter?",
            generator=gen,
            now=t0,
        )
        # Duplicate webhook replay with same message_id must be ignored cleanly
        res_dup = engine.handle_inbound_message(
            s,
            thread_id="th-1",
            tenant_id="acme",
            customer_id=cid,
            message_id="msg-1",
            body="How much is starter?",
            generator=gen,
            now=t0,
        )
        assert res1["decision"] == "enqueued"
        assert res_dup["decision"] == "duplicate_ignored"

        dispatched = engine.dispatch_pending_outbox(s, transport=transport, now=t0 + timedelta(seconds=5))
        assert len(dispatched) == 1
        assert dispatched[0]["status"] == OutboxStatus.SENT
        assert len(transport.sent) == 1

        # Conversion 18m after bot send -> attributed
        ev_in = engine.record_conversion(s, thread_id="th-1", amount_usd=49.0, now=t0 + timedelta(minutes=18))
        assert ev_in.attributed_to_bot is True
        # Conversion 45m after bot send -> outside 30m window, not attributed to bot
        ev_out = engine.record_conversion(s, thread_id="th-1", amount_usd=99.0, now=t0 + timedelta(minutes=45))
        assert ev_out.attributed_to_bot is False


def test_control_holdout_suppresses_bot_sends():
    SessionLocal = _make_session_factory()
    engine = OutboxAgentEngine()
    cid = _find_customer_in(Cohort.CONTROL)

    with SessionLocal.begin() as s:
        res = engine.handle_inbound_message(
            s,
            thread_id="th-ctrl",
            tenant_id="acme",
            customer_id=cid,
            message_id="msg-c1",
            body="Interested in pricing",
            generator=StubGenerator(),
        )
        assert res["decision"] == "holdout_suppressed"
        assert s.scalars(select(OutboxEvent)).all() == []


def test_human_takeover_cancels_pending_outbox_and_armed_timers():
    SessionLocal = _make_session_factory()
    cfg = EngineConfig(gate_policy=GatePolicy(allowed_prices_usd=frozenset({49.0})))
    engine = OutboxAgentEngine(cfg)
    transport = StubTransport()
    cid = _find_customer_in(Cohort.TREATMENT)
    t0 = datetime(2026, 12, 26, 14, 0, tzinfo=UTC)

    with SessionLocal.begin() as s:
        res = engine.handle_inbound_message(
            s,
            thread_id="th-human",
            tenant_id="acme",
            customer_id=cid,
            message_id="msg-h1",
            body="Can someone help me onboard?",
            generator=StubGenerator(),
            now=t0,
        )
        assert res["decision"] == "enqueued"

        cancelled = acquire_human_takeover(
            s,
            thread_id="th-human",
            rep_id="rep-alex",
            rep_message="Hey! Alex here — I can walk you through onboarding right now.",
            now=t0 + timedelta(seconds=10),
        )
        assert cancelled == {"cancelled_timers": 1, "cancelled_outbox": 1}

        # Dispatch worker must send zero messages
        dispatched = engine.dispatch_pending_outbox(s, transport=transport, now=t0 + timedelta(seconds=20))
        assert dispatched == []
        assert transport.sent == []

        # Subsequent customer reply while rep owns thread must yield immediately
        res2 = engine.handle_inbound_message(
            s,
            thread_id="th-human",
            tenant_id="acme",
            customer_id=cid,
            message_id="msg-h2",
            body="Awesome, thanks Alex!",
            generator=StubGenerator(),
            now=t0 + timedelta(minutes=2),
        )
        assert res2["decision"] == "yield"
        timers = s.scalars(select(FollowUpTimer).where(FollowUpTimer.thread_id == "th-human")).all()
        assert all(t.status == TimerStatus.CANCELLED for t in timers)


def test_tenant_kill_switch_blocks_enqueue_and_dispatch():
    SessionLocal = _make_session_factory()
    cfg = EngineConfig(gate_policy=GatePolicy(allowed_prices_usd=frozenset({49.0})))
    engine = OutboxAgentEngine(cfg)
    transport = StubTransport()
    cid = _find_customer_in(Cohort.TREATMENT)

    with SessionLocal.begin() as s:
        engine.handle_inbound_message(
            s,
            thread_id="th-ks",
            tenant_id="beta",
            customer_id=cid,
            message_id="msg-k1",
            body="Pricing?",
            generator=StubGenerator(),
        )
        engine.set_tenant_kill_switch("beta", True)
        res_dispatch = engine.dispatch_pending_outbox(s, transport=transport)
        assert res_dispatch[0]["status"] == OutboxStatus.CANCELLED
        assert transport.sent == []

        res_new = engine.handle_inbound_message(
            s,
            thread_id="th-ks",
            tenant_id="beta",
            customer_id=cid,
            message_id="msg-k2",
            body="Still there?",
            generator=StubGenerator(),
        )
        assert res_new["decision"] == "abstain"
        assert res_new["reason"] == "tenant_kill_switch"
