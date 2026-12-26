from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from outbox_agent.api import create_app
from outbox_agent.engine import EngineConfig
from outbox_agent.holdout import assign_cohort
from outbox_agent.models import Base, Cohort
from outbox_agent.safety_gate import GatePolicy


class FakeGen:
    def generate(self, *, thread_id: str, inbound_text: str) -> tuple[str, float]:
        return "Starter is $49/mo. Happy to share a booking link.", 0.92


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
        generator=FakeGen(),
        transport=FakeTransport(),
        config=EngineConfig(gate_policy=GatePolicy(allowed_prices_usd=frozenset({49.0}))),
    )
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}

    treatment_cid = next(
        f"u-{i}"
        for i in range(1, 200)
        if assign_cohort(f"u-{i}", experiment_salt="revival-v1", holdout_ratio=0.2)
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
