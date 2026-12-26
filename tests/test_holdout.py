from thread_autopilot.holdout import assign_cohort
from thread_autopilot.models import Cohort


def test_holdout_assignment_is_deterministic():
    first = assign_cohort("cust-1042", experiment_salt="exp-a", holdout_ratio=0.2)
    for _ in range(50):
        assert assign_cohort("cust-1042", experiment_salt="exp-a", holdout_ratio=0.2) == first


def test_holdout_distribution_matches_target_ratio():
    total = 2000
    controls = sum(
        1
        for i in range(total)
        if assign_cohort(f"cust-{i}", experiment_salt="dist-check", holdout_ratio=0.2)
        == Cohort.CONTROL
    )
    ratio = controls / total
    assert 0.17 <= ratio <= 0.23
