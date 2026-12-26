from __future__ import annotations

import hashlib

from thread_autopilot.models import Cohort


def assign_cohort(
    customer_id: str,
    *,
    experiment_salt: str = "autopilot-v1",
    holdout_ratio: float = 0.20,
) -> Cohort:
    """Deterministically assign a customer to TREATMENT or CONTROL via SHA-256 hash.

    Guarantees zero cohort drift across service restarts or retries so causal lift
    can be measured cleanly against a canonical revenue ledger.
    """
    if not 0.0 <= holdout_ratio <= 1.0:
        raise ValueError("holdout_ratio must be between 0.0 and 1.0")
    digest = hashlib.sha256(f"{experiment_salt}:{customer_id}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return Cohort.CONTROL if bucket < holdout_ratio else Cohort.TREATMENT
