from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, Field


class BrainAction(StrEnum):
    REPLY = "reply"
    PITCH_OFFER = "pitch_offer"
    ESCALATE_HUMAN = "escalate_human"
    ABSTAIN = "abstain"


class BrainDecision(BaseModel):
    """Strict JSON-schema contract returned by the Policy Brain LLM.

    The Brain NEVER writes customer-facing prose; it only chooses a bounded action,
    conversational objective, and optional catalog offer ID for deterministic verification.
    """

    action: BrainAction
    objective: str = Field(min_length=1, max_length=256)
    allowed_offer_id: str | None = None
    tone: str = Field(default="concise_helpful", max_length=64)
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=256)


@dataclass(frozen=True)
class OfferCatalogItem:
    offer_id: str
    name: str
    price_usd: float
    summary: str


@dataclass(frozen=True)
class BrainInput:
    thread_id: str
    inbound_text: str
    recent_history: tuple[tuple[str, str], ...]
    available_offers: tuple[OfferCatalogItem, ...]


class PolicyBrain(Protocol):
    """Small JSON-schema constrained Instruct LLM (e.g., local llama-server) deciding WHAT to do."""

    def decide(self, ctx: BrainInput) -> BrainDecision: ...


@dataclass(frozen=True)
class BrainValidation:
    valid: bool
    reason: str | None = None
    selected_offer: OfferCatalogItem | None = None


def validate_brain_decision(
    decision: BrainDecision,
    *,
    catalog: dict[str, OfferCatalogItem],
    min_confidence: float = 0.65,
) -> BrainValidation:
    """Deterministic validation of Brain JSON before the Writer is ever invoked."""
    if decision.action == BrainAction.ABSTAIN:
        return BrainValidation(valid=False, reason=f"brain_abstain:{decision.reason or 'policy'}")
    if decision.action == BrainAction.ESCALATE_HUMAN:
        return BrainValidation(valid=False, reason="brain_escalate_human")
    if decision.confidence < min_confidence:
        return BrainValidation(
            valid=False,
            reason=f"brain_low_confidence:{decision.confidence:.2f}<{min_confidence:.2f}",
        )

    selected_offer: OfferCatalogItem | None = None
    if decision.action == BrainAction.PITCH_OFFER:
        if not decision.allowed_offer_id or decision.allowed_offer_id not in catalog:
            return BrainValidation(
                valid=False,
                reason=f"invalid_offer_id:{decision.allowed_offer_id}",
            )
        selected_offer = catalog[decision.allowed_offer_id]
    elif decision.allowed_offer_id is not None:
        if decision.allowed_offer_id not in catalog:
            return BrainValidation(
                valid=False,
                reason=f"invalid_offer_id:{decision.allowed_offer_id}",
            )
        selected_offer = catalog[decision.allowed_offer_id]

    return BrainValidation(valid=True, selected_offer=selected_offer)
