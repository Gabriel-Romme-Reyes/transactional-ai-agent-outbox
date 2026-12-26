from outbox_agent.safety_gate import GatePolicy, evaluate_draft


def test_gate_passes_clean_grounded_reply():
    policy = GatePolicy(allowed_prices_usd=frozenset({49.0, 199.0}), min_retrieval_score=0.7)
    verdict = evaluate_draft(
        "The Starter plan is $49/month and includes API access. Want a link to book a quick demo?",
        prior_bot_messages=["Hey! Happy to answer questions about plans."],
        retrieval_score=0.88,
        policy=policy,
    )
    assert verdict.passed is True
    assert verdict.reasons == ()


def test_gate_blocks_hallucinated_price_and_placeholder_and_promise():
    policy = GatePolicy(allowed_prices_usd=frozenset({49.0}), min_retrieval_score=0.7)
    verdict = evaluate_draft(
        "Hey [name], grab our $19 deal with 100% guaranteed ROI!",
        prior_bot_messages=[],
        retrieval_score=0.52,
        policy=policy,
    )
    assert verdict.passed is False
    assert any(r.startswith("weak_evidence") for r in verdict.reasons)
    assert "unfilled_template_placeholder" in verdict.reasons
    assert "unauthorized_promise" in verdict.reasons
    assert "unverified_price:$19" in verdict.reasons


def test_gate_blocks_near_duplicate_bot_loop():
    policy = GatePolicy(min_retrieval_score=0.6)
    verdict = evaluate_draft(
        "Just checking back in — did you want to book a 15-minute walkthrough?",
        prior_bot_messages=[
            "Just checking back in - did you want to book a 15-minute walkthrough?"
        ],
        retrieval_score=0.91,
        policy=policy,
    )
    assert verdict.passed is False
    assert any(r.startswith("near_duplicate_loop") for r in verdict.reasons)
