from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session, sessionmaker

from chat_automation.brain import PolicyBrain
from chat_automation.engine import AutomationConfig, ChatAutomationEngine, MessageTransport
from chat_automation.ownership import acquire_human_takeover
from chat_automation.writer import VoiceWriter


class InboundRequest(BaseModel):
    thread_id: str
    tenant_id: str
    customer_id: str
    message_id: str
    body: str


class HumanTakeoverRequest(BaseModel):
    thread_id: str
    rep_id: str
    rep_message: str | None = None
    cooldown_minutes: int = Field(default=120, ge=1, le=1440)


class ConversionRequest(BaseModel):
    thread_id: str
    amount_usd: float = Field(gt=0)


class KillSwitchRequest(BaseModel):
    paused: bool


def create_app(
    *,
    session_factory: sessionmaker[Session],
    brain: PolicyBrain,
    writer: VoiceWriter,
    transport: MessageTransport,
    config: AutomationConfig | None = None,
) -> FastAPI:
    app = FastAPI(title="chat-automation", version="0.2.0")
    runtime = ChatAutomationEngine(config=config)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/tenants/{tenant_id}/kill-switch")
    def set_kill_switch(tenant_id: str, req: KillSwitchRequest) -> dict[str, object]:
        with session_factory.begin() as session:
            runtime.set_tenant_kill_switch(session, tenant_id, req.paused)
        return {"tenant_id": tenant_id, "paused": req.paused}

    @app.post("/events/inbound")
    def inbound(req: InboundRequest) -> dict[str, object]:
        with session_factory.begin() as session:
            return runtime.handle_inbound_message(
                session,
                thread_id=req.thread_id,
                tenant_id=req.tenant_id,
                customer_id=req.customer_id,
                message_id=req.message_id,
                body=req.body,
                brain=brain,
                writer=writer,
            )

    @app.post("/events/human-takeover")
    def human_takeover(req: HumanTakeoverRequest) -> dict[str, int]:
        with session_factory.begin() as session:
            try:
                return acquire_human_takeover(
                    session,
                    thread_id=req.thread_id,
                    rep_id=req.rep_id,
                    rep_message=req.rep_message,
                    cooldown_minutes=req.cooldown_minutes,
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/outbox/dispatch")
    def dispatch(batch_size: int = Query(default=20, ge=1, le=200)) -> dict[str, object]:
        dispatched = runtime.dispatch_pending_outbox(
            session_factory, transport=transport, batch_size=batch_size
        )
        return {"count": len(dispatched), "results": dispatched}

    @app.post("/events/conversion")
    def conversion(req: ConversionRequest) -> dict[str, object]:
        with session_factory.begin() as session:
            try:
                ev = runtime.record_conversion(
                    session, thread_id=req.thread_id, amount_usd=req.amount_usd
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return {
                "thread_id": ev.thread_id,
                "cohort": ev.cohort,
                "attributed_to_bot": ev.attributed_to_bot,
                "minutes_since_bot_send": ev.minutes_since_bot_send,
            }

    @app.get("/metrics/attribution")
    def metrics() -> dict[str, dict[str, float | int]]:
        with session_factory() as session:
            return runtime.attribution_summary(session)

    return app
