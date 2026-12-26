from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Protocol

from thread_autopilot.brain import BrainDecision, OfferCatalogItem
from thread_autopilot.safety_gate import GatePolicy, GateVerdict, evaluate_draft


@dataclass(frozen=True)
class WriterContext:
    """Bounded prompt input passed to the isolated Voice Writer.

    The Writer never invents strategy or pricing — it only renders natural prose
    satisfying the Brain's already-validated directive and offer constraints.
    """

    thread_id: str
    recent_history: tuple[tuple[str, str], ...]
    decision: BrainDecision
    offer: OfferCatalogItem | None = None


class VoiceWriter(Protocol):
    """Isolated fine-tuned local model (e.g., LoRA on llama-server) generating 1-N reply drafts."""

    def generate_candidates(self, ctx: WriterContext, *, num_candidates: int = 3) -> list[str]: ...


@dataclass(frozen=True)
class RankedSelection:
    selected_text: str | None
    selected_score: float | None
    candidate_count: int
    rejected_reasons: tuple[tuple[int, tuple[str, ...]], ...]


def select_best_safe_candidate(
    candidates: list[str],
    *,
    prior_bot_messages: list[str],
    brain_confidence: float,
    policy: GatePolicy,
) -> RankedSelection:
    """Filter Writer candidates through the fail-closed Safety Gate, then rank survivors.

    If every candidate fails deterministic guards, returns selected_text=None so the
    runtime visibly abstains rather than shipping an unsafe fallback.
    """
    rejected: list[tuple[int, tuple[str, ...]]] = []
    survivors: list[tuple[float, str]] = []

    for idx, text in enumerate(candidates):
        verdict: GateVerdict = evaluate_draft(
            text,
            prior_bot_messages=prior_bot_messages,
            confidence_score=brain_confidence,
            policy=policy,
        )
        if not verdict.passed:
            rejected.append((idx, verdict.reasons))
            continue

        # Lightweight CPU reranking: reward concise, non-repetitive, natural-length replies
        cleaned = text.strip()
        length_score = 1.0 - min(abs(len(cleaned) - 110) / 300.0, 0.7)
        novelty_penalty = 0.0
        if prior_bot_messages:
            max_sim = max(
                SequenceMatcher(None, cleaned.lower(), prev.strip().lower()).ratio()
                for prev in prior_bot_messages[-5:]
            )
            novelty_penalty = max_sim * 0.5
        score = round(length_score - novelty_penalty, 4)
        survivors.append((score, cleaned))

    if not survivors:
        return RankedSelection(
            selected_text=None,
            selected_score=None,
            candidate_count=len(candidates),
            rejected_reasons=tuple(rejected),
        )

    survivors.sort(key=lambda item: item[0], reverse=True)
    best_score, best_text = survivors[0]
    return RankedSelection(
        selected_text=best_text,
        selected_score=best_score,
        candidate_count=len(candidates),
        rejected_reasons=tuple(rejected),
    )
