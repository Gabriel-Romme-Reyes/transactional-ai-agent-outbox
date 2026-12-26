from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

PRICE_RE = re.compile(r"\$\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)")
PLACEHOLDER_RE = re.compile(r"(\{\{[^}]+\}\}|\[(?:name|price|company|link|rep)\])", re.IGNORECASE)
FORBIDDEN_PROMISE_RE = re.compile(
    r"\b(100%\s+guaranteed|guaranteed\s+roi|full\s+refund\s+no\s+questions|free\s+forever)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GatePolicy:
    allowed_prices_usd: frozenset[float] = field(default_factory=frozenset)
    min_confidence: float = 0.65
    max_similarity_ratio: float = 0.85
    max_length_chars: int = 600


@dataclass(frozen=True)
class GateVerdict:
    passed: bool
    reasons: tuple[str, ...] = ()


def evaluate_draft(
    draft_text: str,
    *,
    prior_bot_messages: list[str],
    confidence_score: float,
    policy: GatePolicy,
) -> GateVerdict:
    """Deterministic fail-closed safety & abstention gate for Writer candidates."""
    reasons: list[str] = []
    cleaned = draft_text.strip()

    if not cleaned:
        reasons.append("empty_draft")
    if len(cleaned) > policy.max_length_chars:
        reasons.append("exceeds_max_length")
    if confidence_score < policy.min_confidence:
        reasons.append(f"weak_evidence:{confidence_score:.2f}<{policy.min_confidence:.2f}")
    if PLACEHOLDER_RE.search(cleaned):
        reasons.append("unfilled_template_placeholder")
    if FORBIDDEN_PROMISE_RE.search(cleaned):
        reasons.append("unauthorized_promise")

    for match in PRICE_RE.finditer(cleaned):
        val = float(match.group(1).replace(",", ""))
        if val not in policy.allowed_prices_usd:
            reasons.append(f"unverified_price:${val:g}")

    norm_draft = cleaned.lower()
    for prev in prior_bot_messages[-5:]:
        ratio = SequenceMatcher(None, norm_draft, prev.strip().lower()).ratio()
        if ratio >= policy.max_similarity_ratio:
            reasons.append(f"near_duplicate_loop:{ratio:.2f}")
            break

    return GateVerdict(passed=len(reasons) == 0, reasons=tuple(reasons))
