"""Policy evaluation metrics."""
from collections.abc import Iterable


def stage_rates(rows: Iterable[tuple[int | None, int]], stages: int):
    """Yield (stage, reached, eligible, rate). Missing stage counts are unknown."""
    trials = list(rows)
    for stage in range(1, stages + 1):
        eligible = [reached for total, reached in trials if total is not None and total >= stage]
        count = sum(reached >= stage for reached in eligible)
        yield stage, count, len(eligible), count / len(eligible) if eligible else 0.0
