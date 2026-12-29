from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from chat_automation.api import create_app
from chat_automation.brain import BrainAction, BrainDecision, BrainInput, OfferCatalogItem
from chat_automation.engine import AutomationConfig
from chat_automation.holdout import assign_cohort
from chat_automation.models import Base, Cohort
from chat_automation.writer import WriterContext


class FakeBrain:
    def decide(self, ctx: BrainInput) -> BrainDecision:
        return BrainDecision(
            action=BrainAction.PITCH_OFFER,
            objective="Answer pricing question with Starter plan",
            allowed_offer_id="starter-49",
            confidence=0.92,
        )


class FakeWriter:
    def generate_candidates(self, ctx: WriterContext, *, num_candidates: int = 3) -> list[str]:
        return ["Starter is $49/mo. Happy to share a booking link."]


class FakeTransport:
    def send(self, *, thread_id: str, body: str, idempotency_key: str) -> str:
        return f"ext-{idempotency_key}"


def test_fastapi_control_plane_end_to_end():
    eng = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(eng)
    SessionLocal = sessionmaker(bind=eng, expire_on_commit=False)
    app = create_app(
        session_factory=SessionLocal,
        brain=FakeBrain(),
        writer=FakeWriter(),
        transport=FakeTransport(),
        config=AutomationConfig(
            catalog=(OfferCatalogItem("starter-49", "Starter", 49.0, "Starter plan at $49/mo"),)
        ),
    )
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}

    treatment_cid = next(
        f"u-{i}"
        for i in range(1, 200)
        if assign_cohort(f"u-{i}", experiment_salt="chat-auto-v1", holdout_ratio=0.2)
        == Cohort.TREATMENT
    )

    r_in = client.post(
        "/events/inbound",
        json={
            "thread_id": "t-api-1",
            "tenant_id": "acme",
            "customer_id": treatment_cid,
            "message_id": "m-1",
            "body": "What does Starter cost?",
        },
    )
    assert r_in.status_code == 200
    assert r_in.json()["decision"] == "enqueued"
    assert r_in.json()["brain_action"] == "pitch_offer"

    r_disp = client.post("/outbox/dispatch")
    assert r_disp.status_code == 200
    assert r_disp.json()["count"] == 1
    assert r_disp.json()["results"][0]["status"] == "sent"

    r_conv = client.post(
        "/events/conversion", json={"thread_id": "t-api-1", "amount_usd": 49.0}
    )
    assert r_conv.status_code == 200
    assert r_conv.json()["attributed_to_bot"] is True

    r_metrics = client.get("/metrics/attribution").json()
    assert r_metrics["treatment"]["conversions"] == 1
    assert r_metrics["treatment"]["revenue_usd"] == 49.0

    r_takeover = client.post(
        "/events/human-takeover",
        json={"thread_id": "t-api-1", "rep_id": "rep-1", "rep_message": "Taking over!"},
    )
    assert r_takeover.status_code == 200
    assert r_takeover.json()["cancelled_timers"] == 1

    r_pause = client.post("/tenants/acme/kill-switch", json={"paused": True})
    assert r_pause.status_code == 200
    assert r_pause.json() == {"tenant_id": "acme", "paused": True}

    r_paused_in = client.post(
        "/events/inbound",
        json={
            "thread_id": "t-api-2",
            "tenant_id": "acme",
            "customer_id": treatment_cid,
            "message_id": "m-2",
            "body": "Anyone there?",
        },
    )
    assert r_paused_in.status_code == 200
    assert r_paused_in.json()["reason"] == "tenant_kill_switch"
