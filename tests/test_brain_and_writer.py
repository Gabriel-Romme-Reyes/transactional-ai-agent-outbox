from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from chat_automation.brain import (
    BrainAction,
    BrainDecision,
    BrainInput,
    OfferCatalogItem,
    validate_brain_decision,
)
from chat_automation.engine import AutomationConfig, ChatAutomationEngine
from chat_automation.holdout import assign_cohort
from chat_automation.models import Base, Cohort, Thread
from chat_automation.writer import WriterContext


class CountingWriter:
    def __init__(self, candidates: list[str]):
        self.candidates = candidates
        self.calls = 0

    def generate_candidates(self, ctx: WriterContext, *, num_candidates: int = 3) -> list[str]:
        self.calls += 1
        return self.candidates[:num_candidates]


class FixedBrain:
    def __init__(self, decision: BrainDecision):
        self.decision = decision

    def decide(self, ctx: BrainInput) -> BrainDecision:
        return self.decision


def _make_session_factory():
    eng = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng, expire_on_commit=False)


def _treatment_customer() -> str:
    return next(
        f"cust-{i}"
        for i in range(1, 300)
        if assign_cohort(f"cust-{i}", experiment_salt="chat-auto-v1", holdout_ratio=0.2)
        == Cohort.TREATMENT
    )


def test_brain_hallucinated_offer_fails_closed_before_writer_runs():
    SessionLocal = _make_session_factory()
    catalog = (OfferCatalogItem("starter-49", "Starter", 49.0, "Starter plan at $49/mo"),)
    runtime = ChatAutomationEngine(AutomationConfig(catalog=catalog))
    brain = FixedBrain(
        BrainDecision(
            action=BrainAction.PITCH_OFFER,
            objective="Pitch non-existent VIP discount",
            allowed_offer_id="vip-free-999",
            confidence=0.95,
        )
    )
    writer = CountingWriter(["Grab our secret VIP plan!"])

    with SessionLocal.begin() as s:
        res = runtime.handle_inbound_message(
            s,
            thread_id="th-bad-offer",
            tenant_id="acme",
            customer_id=_treatment_customer(),
            message_id="m-1",
            body="Any hidden discounts?",
            brain=brain,
            writer=writer,
        )
        assert res["decision"] == "abstain"
        assert res["reason"] == "invalid_offer_id:vip-free-999"
        assert writer.calls == 0


def test_brain_escalate_human_locks_thread_and_skips_writer():
    SessionLocal = _make_session_factory()
    runtime = ChatAutomationEngine()
    brain = FixedBrain(
        BrainDecision(
            action=BrainAction.ESCALATE_HUMAN,
            objective="Route enterprise security review to human rep",
            confidence=0.98,
            reason="enterprise_procurement",
        )
    )
    writer = CountingWriter(["Should never run"])

    with SessionLocal.begin() as s:
        res = runtime.handle_inbound_message(
            s,
            thread_id="th-esc",
            tenant_id="acme",
            customer_id=_treatment_customer(),
            message_id="m-1",
            body="Can you sign our SOC2 DPA?",
            brain=brain,
            writer=writer,
        )
        assert res["decision"] == "escalated"
        assert writer.calls == 0
        thread = s.get(Thread, "th-esc")
        assert thread is not None
        assert thread.human_owner_id == "escalation_queue"


def test_writer_reranker_filters_unsafe_candidates_and_picks_safe_winner():
    SessionLocal = _make_session_factory()
    catalog = (OfferCatalogItem("starter-49", "Starter", 49.0, "Starter plan at $49/mo"),)
    runtime = ChatAutomationEngine(AutomationConfig(catalog=catalog))
    brain = FixedBrain(
        BrainDecision(
            action=BrainAction.PITCH_OFFER,
            objective="Share verified Starter pricing and offer a walkthrough",
            allowed_offer_id="starter-49",
            confidence=0.91,
        )
    )
    writer = CountingWriter(
        [
            "Grab our secret $19 plan today!",  # fails: unverified price
            "Hey [name], Starter is $49/mo!",  # fails: unfilled placeholder
            "Starter is $49/mo with API access included. Want to book a quick walkthrough?",  # safe!
        ]
    )

    with SessionLocal.begin() as s:
        res = runtime.handle_inbound_message(
            s,
            thread_id="th-rerank",
            tenant_id="acme",
            customer_id=_treatment_customer(),
            message_id="m-1",
            body="How much is Starter?",
            brain=brain,
            writer=writer,
        )
        assert res["decision"] == "enqueued"
        assert res["selected_text"] == (
            "Starter is $49/mo with API access included. Want to book a quick walkthrough?"
        )


def test_validate_brain_decision_enforces_confidence_floor():
    res = validate_brain_decision(
        BrainDecision(action=BrainAction.REPLY, objective="Say hi", confidence=0.40),
        catalog={},
        min_confidence=0.65,
    )
    assert res.valid is False
    assert res.reason is not None and res.reason.startswith("brain_low_confidence")
