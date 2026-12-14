"""The three numbers a service firm lives on, read from the cases themselves.

Cycle time, throughput and first-pass acceptance are product metrics, not
platform health: a client fires a firm for slow work and, faster, for work that
comes back different each time. They are computed from the case rows rather than
held in memory, so a restart does not lose the week and two processes read the
same answer.

Nothing here writes. A number that cannot be computed from what happened is not
reported at all: an empty queue is ``0``, and a queue wait nobody measured is
absent rather than guessed.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from internal_ai.domain import Case, CaseKind, CaseState
from internal_ai.services.metrics import percentile
from internal_ai.services.permissions import Action, require

CLOSED = frozenset({CaseState.ACCEPTED, CaseState.REJECTED, CaseState.WITHDRAWN})
# Everything that arrived and has not been delivered or closed: a case nobody has
# started drafting is exactly the queue a service firm is late on.
OPEN = frozenset({CaseState.RECEIVED, CaseState.DRAFTED, CaseState.IN_REVIEW})
DEFAULT_DAYS = 7


def _moment(value: str) -> datetime | None:
    """An ISO stamp as an aware moment, or nothing when the stamp is unusable."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _hours(case: Case) -> float | None:
    received = _moment(case.created_at)
    delivered = _moment(case.delivered_at)
    if received is None or delivered is None:
        return None
    return max(0.0, (delivered - received).total_seconds() / 3600)


def _kind_rows(delivered: list[Case]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for kind in CaseKind:
        subset = [case for case in delivered if case.kind == kind]
        if not subset:
            continue
        hours = [value for value in (_hours(case) for case in subset) if value is not None]
        rows.append(
            {
                "kind": str(kind),
                "delivered": len(subset),
                "p50_hours": round(percentile(hours, 0.5), 2),
            }
        )
    return rows


def case_metrics(platform: Any, actor: Any, days: int = DEFAULT_DAYS) -> dict[str, Any]:
    """What the window delivered, how long it took, and what came back."""
    require(platform.audit, actor, Action.VIEW_CASE_METRICS, "cases")
    now = datetime.now(UTC)
    start = now - timedelta(days=max(days, 1))
    cases = platform.store.list_cases(limit=5000)

    def since(value: str) -> bool:
        moment = _moment(value)
        return moment is not None and moment >= start

    delivered = [case for case in cases if since(case.delivered_at)]
    decided = [case for case in cases if since(case.decided_at)]
    accepted = [case for case in decided if case.state == CaseState.ACCEPTED]
    first_pass = [case for case in accepted if case.returns == 0]
    queue = [case for case in cases if case.state in OPEN]
    overdue = [
        case
        for case in cases
        if case.state not in CLOSED and (due := _moment(case.sla_due_at)) is not None and due < now
    ]
    hours = [value for value in (_hours(case) for case in delivered) if value is not None]
    opened = [case for case in cases if since(case.created_at)]

    return {
        "window_days": max(days, 1),
        "since": start.isoformat(timespec="seconds"),
        "opened": len(opened),
        "delivered": len(delivered),
        "accepted": len(accepted),
        "rejected": len([case for case in decided if case.state == CaseState.REJECTED]),
        "first_pass": len(first_pass),
        "first_pass_rate": round(len(first_pass) / len(accepted), 4) if accepted else 0.0,
        "throughput_per_day": round(len(delivered) / max(days, 1), 4),
        "queue": len(queue),
        "overdue": len(overdue),
        "cycle_hours": {
            "p50": round(percentile(hours, 0.5), 2),
            "p95": round(percentile(hours, 0.95), 2),
        },
        "by_kind": _kind_rows(delivered),
    }
