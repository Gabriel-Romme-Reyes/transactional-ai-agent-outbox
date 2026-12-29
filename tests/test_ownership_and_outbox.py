from datetime import UTC, datetime, timedelta

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from chat_automation.brain import BrainAction, BrainDecision, BrainInput, OfferCatalogItem
from chat_automation.engine import AutomationConfig, ChatAutomationEngine
from chat_automation.holdout import assign_cohort
from chat_automation.models import (
    Base,
    Cohort,
    FollowUpTimer,
    Message,
    OutboxEvent,
    OutboxStatus,
    TimerStatus,
)
from chat_automation.ownership import acquire_human_takeover
from chat_automation.writer import WriterContext


class StubBrain:
    def decide(self, ctx: BrainInput) -> BrainDecision:
        return BrainDecision(
            action=BrainAction.PITCH_OFFER,
            objective="Share Starter pricing cleanly",
            allowed_offer_id="starter-49",
            confidence=0.92,
        )


class StubWriter:
    def __init__(self, reply: str = "Our Starter plan is $49/mo. Want to book a quick call?"):
        self.reply = reply

    def generate_candidates(self, ctx: WriterContext, *, num_candidates: int = 3) -> list[str]:
        return [self.reply]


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
    eng = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng, expire_on_commit=False)


def _find_customer_in(target: Cohort, salt: str = "chat-auto-v1") -> str:
    for i in range(1, 500):
        cid = f"cust-{i}"
        if assign_cohort(cid, experiment_salt=salt, holdout_ratio=0.2) == target:
            return cid
    raise AssertionError("No customer found for cohort")


def _cfg() -> AutomationConfig:
    return AutomationConfig(
        attribution_window_minutes=30,
        catalog=(OfferCatalogItem("starter-49", "Starter", 49.0, "Starter plan at $49/mo"),),
    )


def test_full_treatment_outbox_idempotency_and_bounded_attribution():
    SessionLocal = _make_session_factory()
    runtime = ChatAutomationEngine(_cfg())
    transport = StubTransport()
    cid = _find_customer_in(Cohort.TREATMENT)
    t0 = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)

    with SessionLocal.begin() as s:
        res1 = runtime.handle_inbound_message(
            s,
            thread_id="th-1",
            tenant_id="acme",
            customer_id=cid,
            message_id="msg-1",
            body="How much is starter?",
            brain=StubBrain(),
            writer=StubWriter(),
            now=t0,
        )
        res_dup = runtime.handle_inbound_message(
            s,
            thread_id="th-1",
            tenant_id="acme",
            customer_id=cid,
            message_id="msg-1",
            body="How much is starter?",
            brain=StubBrain(),
            writer=StubWriter(),
            now=t0,
        )
        assert res1["decision"] == "enqueued"
        assert res_dup["decision"] == "duplicate_ignored"

    dispatched = runtime.dispatch_pending_outbox(
        SessionLocal, transport=transport, now=t0 + timedelta(seconds=5)
    )
    assert len(dispatched) == 1
    assert dispatched[0]["status"] == OutboxStatus.SENT
    assert len(transport.sent) == 1

    with SessionLocal.begin() as s:
        ev_in = runtime.record_conversion(
            s, thread_id="th-1", amount_usd=49.0, now=t0 + timedelta(minutes=18)
        )
        assert ev_in.attributed_to_bot is True
        ev_out = runtime.record_conversion(
            s, thread_id="th-1", amount_usd=99.0, now=t0 + timedelta(minutes=45)
        )
        assert ev_out.attributed_to_bot is False


def test_control_holdout_suppresses_bot_sends():
    SessionLocal = _make_session_factory()
    runtime = ChatAutomationEngine(_cfg())
    cid = _find_customer_in(Cohort.CONTROL)

    with SessionLocal.begin() as s:
        res = runtime.handle_inbound_message(
            s,
            thread_id="th-ctrl",
            tenant_id="acme",
            customer_id=cid,
            message_id="msg-c1",
            body="Interested in pricing",
            brain=StubBrain(),
            writer=StubWriter(),
        )
        assert res["decision"] == "holdout_suppressed"
        assert s.scalars(select(OutboxEvent)).all() == []


def test_human_takeover_cancels_pending_outbox_and_armed_timers():
    SessionLocal = _make_session_factory()
    runtime = ChatAutomationEngine(_cfg())
    transport = StubTransport()
    cid = _find_customer_in(Cohort.TREATMENT)
    t0 = datetime(2026, 12, 26, 14, 0, tzinfo=UTC)

    with SessionLocal.begin() as s:
        res = runtime.handle_inbound_message(
            s,
            thread_id="th-human",
            tenant_id="acme",
            customer_id=cid,
            message_id="msg-h1",
            body="Can someone help me onboard?",
            brain=StubBrain(),
            writer=StubWriter(),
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

    dispatched = runtime.dispatch_pending_outbox(
        SessionLocal, transport=transport, now=t0 + timedelta(seconds=20)
    )
    assert dispatched == []
    assert transport.sent == []

    with SessionLocal.begin() as s:
        res2 = runtime.handle_inbound_message(
            s,
            thread_id="th-human",
            tenant_id="acme",
            customer_id=cid,
            message_id="msg-h2",
            body="Awesome, thanks Alex!",
            brain=StubBrain(),
            writer=StubWriter(),
            now=t0 + timedelta(minutes=2),
        )
        assert res2["decision"] == "yield"
        timers = s.scalars(select(FollowUpTimer).where(FollowUpTimer.thread_id == "th-human")).all()
        assert all(t.status == TimerStatus.CANCELLED for t in timers)


def test_tenant_kill_switch_blocks_enqueue_and_dispatch():
    SessionLocal = _make_session_factory()
    worker_a = ChatAutomationEngine(_cfg())
    worker_b = ChatAutomationEngine(_cfg())
    transport = StubTransport()
    cid = _find_customer_in(Cohort.TREATMENT)

    with SessionLocal.begin() as s:
        worker_a.handle_inbound_message(
            s,
            thread_id="th-ks",
            tenant_id="beta",
            customer_id=cid,
            message_id="msg-k1",
            body="Pricing?",
            brain=StubBrain(),
            writer=StubWriter(),
        )
        # Worker A persists kill switch to DB; independent Worker B must enforce it
        worker_a.set_tenant_kill_switch(s, "beta", True)

    res_dispatch = worker_b.dispatch_pending_outbox(SessionLocal, transport=transport)
    assert res_dispatch[0]["status"] == OutboxStatus.CANCELLED
    assert transport.sent == []

    with SessionLocal.begin() as s:
        res_new = worker_b.handle_inbound_message(
            s,
            thread_id="th-ks",
            tenant_id="beta",
            customer_id=cid,
            message_id="msg-k2",
            body="Still there?",
            brain=StubBrain(),
            writer=StubWriter(),
        )
        assert res_new["decision"] == "abstain"
        assert res_new["reason"] == "tenant_kill_switch"


def test_dispatch_commits_claimed_state_before_external_transport_io():
    SessionLocal = _make_session_factory()
    runtime = ChatAutomationEngine(_cfg())
    cid = _find_customer_in(Cohort.TREATMENT)
    t0 = datetime(2026, 12, 26, 16, 0, tzinfo=UTC)

    with SessionLocal.begin() as s:
        res = runtime.handle_inbound_message(
            s,
            thread_id="th-io",
            tenant_id="acme",
            customer_id=cid,
            message_id="msg-io-1",
            body="What is Starter pricing?",
            brain=StubBrain(),
            writer=StubWriter(),
            now=t0,
        )
        assert res["decision"] == "enqueued"
        outbox_id = int(res["outbox_id"])

    observed_mid_flight: list[tuple[str, int]] = []

    class InspectingTransport:
        def send(self, *, thread_id: str, body: str, idempotency_key: str) -> str:
            # Independent session verifies CLAIMED was committed before HTTP I/O started
            with SessionLocal() as check_session:
                row = check_session.get(OutboxEvent, outbox_id)
                assert row is not None
                observed_mid_flight.append((row.status, row.attempts))
            return "rcpt-io-1"

    dispatched = runtime.dispatch_pending_outbox(
        SessionLocal, transport=InspectingTransport(), now=t0 + timedelta(seconds=5)
    )
    assert observed_mid_flight == [(OutboxStatus.CLAIMED, 1)]
    assert dispatched == [{"outbox_id": outbox_id, "status": OutboxStatus.SENT, "receipt_id": "rcpt-io-1"}]

    with SessionLocal() as s:
        row = s.get(OutboxEvent, outbox_id)
        assert row is not None
        assert row.status == OutboxStatus.SENT
        assert row.provider_receipt_id == "rcpt-io-1"


def test_duplicate_inbound_short_circuits_before_llm_calls_and_message_insert():
    SessionLocal = _make_session_factory()
    runtime = ChatAutomationEngine(_cfg())
    cid = _find_customer_in(Cohort.TREATMENT)
    t0 = datetime(2026, 12, 26, 17, 0, tzinfo=UTC)
    calls = {"brain": 0, "writer": 0}

    class CountingBrain(StubBrain):
        def decide(self, ctx: BrainInput) -> BrainDecision:
            calls["brain"] += 1
            return super().decide(ctx)

    class CountingWriter(StubWriter):
        def generate_candidates(self, ctx: WriterContext, *, num_candidates: int = 3) -> list[str]:
            calls["writer"] += 1
            return super().generate_candidates(ctx, num_candidates=num_candidates)

    with SessionLocal.begin() as s:
        r1 = runtime.handle_inbound_message(
            s,
            thread_id="th-dup",
            tenant_id="acme",
            customer_id=cid,
            message_id="msg-dup-1",
            body="Starter price?",
            brain=CountingBrain(),
            writer=CountingWriter(),
            now=t0,
        )
        r2 = runtime.handle_inbound_message(
            s,
            thread_id="th-dup",
            tenant_id="acme",
            customer_id=cid,
            message_id="msg-dup-1",
            body="Starter price?",
            brain=CountingBrain(),
            writer=CountingWriter(),
            now=t0 + timedelta(seconds=1),
        )
        assert r1["decision"] == "enqueued"
        assert r2["decision"] == "duplicate_ignored"
        assert calls == {"brain": 1, "writer": 1}
        msgs = s.scalars(select(Message).where(Message.thread_id == "th-dup")).all()
        assert len(msgs) == 1


def test_stale_claimed_outbox_reclaims_after_worker_crash_and_caps_attempts():
    SessionLocal = _make_session_factory()
    cfg = AutomationConfig(
        claim_timeout_seconds=60,
        max_delivery_attempts=2,
        catalog=(OfferCatalogItem("starter-49", "Starter", 49.0, "Starter plan at $49/mo"),),
    )
    runtime = ChatAutomationEngine(cfg)
    cid = _find_customer_in(Cohort.TREATMENT)
    t0 = datetime(2026, 12, 26, 18, 0, tzinfo=UTC)

    with SessionLocal.begin() as s:
        res = runtime.handle_inbound_message(
            s,
            thread_id="th-crash",
            tenant_id="acme",
            customer_id=cid,
            message_id="msg-crash-1",
            body="Price?",
            brain=StubBrain(),
            writer=StubWriter(),
            now=t0,
        )
        outbox_id = int(res["outbox_id"])
        # Simulate worker 1 claiming the row and crashing before completing delivery
        claimed, _ = runtime.claim_pending_outbox(s, now=t0 + timedelta(seconds=5))
        assert len(claimed) == 1

    # Before lease expiry, worker 2 does NOT double-claim
    with SessionLocal.begin() as s:
        early, _ = runtime.claim_pending_outbox(s, now=t0 + timedelta(seconds=30))
        assert early == []

    # After lease expiry, worker 2 reclaims and completes delivery cleanly
    transport = StubTransport()
    recovered = runtime.dispatch_pending_outbox(
        SessionLocal, transport=transport, now=t0 + timedelta(seconds=70)
    )
    assert recovered == [{"outbox_id": outbox_id, "status": OutboxStatus.SENT, "receipt_id": "rcpt-1"}]
    with SessionLocal() as s:
        row = s.get(OutboxEvent, outbox_id)
        assert row is not None
        assert row.attempts == 2
        assert row.status == OutboxStatus.SENT
