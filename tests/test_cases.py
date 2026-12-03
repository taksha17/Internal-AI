"""A case is the unit a client bought, and the rules that keep it honest.

The rules under test: a case cannot jump from arrival to delivery, the person
who drafted it cannot deliver it, a delivery needs a named reviewer who is not
the drafter, the client's decision needs a reason, finance reads cost and state
but not the client's content, a role without the capability is refused, a case
of another tenant is refused rather than answered empty, and the clock reports
cycle time, throughput, first-pass acceptance and the queue from the rows.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from conftest import csrf_from, enroll, sign_in
from fastapi.testclient import TestClient

from internal_ai.api import create_app
from internal_ai.domain import Case, CaseKind, CaseState
from internal_ai.ids import now_iso
from internal_ai.services import case_metrics, cases
from internal_ai.services.permissions import PermissionDenied
from internal_ai.services.tenancy import TenantError
from internal_ai.store import TransitionError


def people(platform: Any) -> tuple[Any, Any, Any]:
    """A lead who opens and decides, a drafter and a separate reviewer."""
    lead = enroll(platform, "Lena Lead", ["program_lead"])
    drafter = enroll(platform, "Dana Drafter", ["domain_expert"])
    reviewer = enroll(platform, "Rita Review", ["domain_expert"])
    return lead, drafter, reviewer


def opened(platform: Any, lead: Any, drafter: Any, title: str = "Claim 4471") -> Any:
    return cases.open_case(
        platform,
        lead,
        kind="claim",
        client="Acme Mutual",
        title=title,
        subject_ref="ACME-4471",
        owner=drafter.id,
    )


def delivered(platform: Any, lead: Any, drafter: Any, reviewer: Any, title: str) -> Any:
    case = opened(platform, lead, drafter, title)
    cases.assign_reviewer(platform, lead, case.id, reviewer.name)
    cases.advance_case(platform, drafter, case.id, "drafted")
    cases.advance_case(platform, drafter, case.id, "in_review")
    return cases.advance_case(platform, reviewer, case.id, "delivered")


def test_a_case_walks_from_arrival_to_the_clients_decision(platform) -> None:
    lead, drafter, reviewer = people(platform)
    case = opened(platform, lead, drafter)

    assert case.state == CaseState.RECEIVED
    cases.assign_reviewer(platform, lead, case.id, reviewer.name)
    cases.advance_case(platform, drafter, case.id, "drafted")
    cases.advance_case(platform, drafter, case.id, "in_review")
    cases.advance_case(platform, reviewer, case.id, "delivered")
    final = cases.advance_case(platform, lead, case.id, "accepted", "client signed it off")

    assert final.state == CaseState.ACCEPTED
    assert final.delivered_at and final.decided_at
    events = platform.store.case_events(case.id)
    assert [event.to_state for event in events] == [
        "received",
        "drafted",
        "in_review",
        "delivered",
        "accepted",
    ]
    assert platform.store.list_audit(action="case.opened")[0].subject == case.id


def test_a_case_cannot_jump_from_arrival_to_delivery(platform) -> None:
    lead, drafter, reviewer = people(platform)
    case = opened(platform, lead, drafter)
    cases.assign_reviewer(platform, lead, case.id, reviewer.name)

    with pytest.raises(TransitionError):
        cases.advance_case(platform, lead, case.id, "accepted", "straight to the end")

    assert platform.store.get_case(case.id).state == CaseState.RECEIVED


def test_the_drafter_cannot_deliver_their_own_case(platform) -> None:
    lead, drafter, reviewer = people(platform)
    case = opened(platform, lead, drafter)
    cases.assign_reviewer(platform, lead, case.id, reviewer.name)
    cases.advance_case(platform, drafter, case.id, "drafted")
    cases.advance_case(platform, drafter, case.id, "in_review")

    with pytest.raises(TransitionError, match="drafted"):
        cases.advance_case(platform, drafter, case.id, "delivered")

    assert platform.store.get_case(case.id).state == CaseState.IN_REVIEW


def test_a_reviewer_who_is_the_drafter_is_refused_when_named(platform) -> None:
    lead, drafter, _reviewer = people(platform)
    case = opened(platform, lead, drafter)

    with pytest.raises(TransitionError):
        cases.assign_reviewer(platform, lead, case.id, drafter.name)


def test_a_delivery_needs_a_named_reviewer(platform) -> None:
    lead, drafter, _reviewer = people(platform)
    case = opened(platform, lead, drafter)
    cases.advance_case(platform, drafter, case.id, "drafted")
    cases.advance_case(platform, drafter, case.id, "in_review")

    with pytest.raises(TransitionError, match="named reviewer"):
        cases.advance_case(platform, lead, case.id, "delivered")


def test_the_clients_decision_needs_a_reason(platform) -> None:
    lead, drafter, reviewer = people(platform)
    case = delivered(platform, lead, drafter, reviewer, "Claim 4471")

    with pytest.raises(ValueError, match="note"):
        cases.advance_case(platform, lead, case.id, "rejected")


def test_a_returned_draft_counts_as_not_first_pass(platform) -> None:
    lead, drafter, reviewer = people(platform)
    case = opened(platform, lead, drafter, "Claim 4472")
    cases.assign_reviewer(platform, lead, case.id, reviewer.name)
    cases.advance_case(platform, drafter, case.id, "drafted")
    cases.advance_case(platform, drafter, case.id, "in_review")
    cases.advance_case(platform, reviewer, case.id, "drafted", "the citation was missing")
    cases.advance_case(platform, drafter, case.id, "in_review")
    cases.advance_case(platform, reviewer, case.id, "delivered")
    cases.advance_case(platform, lead, case.id, "accepted", "client signed it off")

    assert platform.store.get_case(case.id).returns == 1


def test_finance_reads_the_cost_and_not_the_content(platform) -> None:
    lead, drafter, reviewer = people(platform)
    case = delivered(platform, lead, drafter, reviewer, "Claim 4471")
    finance = enroll(platform, "Fiona Finance", ["finance"])

    rows = cases.list_cases(platform, finance)

    assert [row["id"] for row in rows] == [case.id]
    assert rows[0]["state"] == "delivered"
    assert rows[0]["title"] == ""
    assert rows[0]["subject_ref"] == ""
    assert rows[0]["dataset_versions"] == []
    detail = cases.case_detail(platform, finance, case.id)
    assert detail["case"]["title"] == ""
    assert [event["note"] for event in detail["events"]] == [""] * len(detail["events"])


def test_a_role_without_the_case_capability_is_refused(platform) -> None:
    lead, drafter, reviewer = people(platform)
    delivered(platform, lead, drafter, reviewer, "Claim 4471")
    outsider = enroll(platform, "Ivan Infra", ["infra_engineer"])

    with pytest.raises(PermissionDenied):
        cases.list_cases(platform, outsider)


def test_a_case_of_another_tenant_is_refused_not_emptied(platform) -> None:
    lead, _drafter, _reviewer = people(platform)
    stamp = now_iso()
    platform.store.create_case(
        Case(
            id="case_globex",
            kind=CaseKind.CLAIM,
            client="Globex",
            title="Globex claim",
            subject_ref="GX-1",
            tenant="globex",
            created_at=stamp,
            updated_at=stamp,
        )
    )

    with pytest.raises(TenantError):
        cases.case_detail(platform, lead, "case_globex")

    audit = platform.store.list_audit(action="case.tenant_refused")
    assert audit[0].details["case_tenant"] == "globex"
    assert audit[0].outcome == "denied"


def test_the_clock_reports_cycle_time_first_pass_and_the_queue(platform) -> None:
    lead, drafter, reviewer = people(platform)
    for index, hours in enumerate((2, 4, 6)):
        case = delivered(platform, lead, drafter, reviewer, f"Claim {index}")
        received = datetime.now(UTC) - timedelta(hours=hours)
        platform.store.conn.execute(
            "UPDATE cases SET created_at = ?, delivered_at = ? WHERE id = ?",
            (received.isoformat(timespec="seconds"), now_iso(), case.id),
        )
    in_hand = opened(platform, lead, drafter, "Claim in hand")

    numbers = case_metrics.case_metrics(platform, lead)

    assert numbers["delivered"] == 3
    assert numbers["queue"] == 1
    # Nearest-rank: the middle of 2h, 4h and 6h is 4h, and p95 of three is the top.
    assert numbers["cycle_hours"]["p50"] == 4.0
    assert numbers["cycle_hours"]["p95"] == 6.0
    assert numbers["throughput_per_day"] == round(3 / 7, 4)
    assert numbers["first_pass"] == 0
    assert platform.store.get_case(in_hand.id).state == CaseState.RECEIVED


def test_the_clock_is_refused_to_a_role_without_it(platform) -> None:
    outsider = enroll(platform, "Ivan Infra", ["infra_engineer"])

    with pytest.raises(PermissionDenied):
        case_metrics.case_metrics(platform, outsider)


def test_the_console_opens_a_case_and_shows_its_clock(tmp_path: Path) -> None:
    app = create_app(root=tmp_path, llm_kind="scripted", sync_jobs=True)
    with TestClient(app) as client:
        platform = app.state.platform
        lead = enroll(platform, "Lena Lead", ["program_lead"])
        enroll(platform, "Dana Drafter", ["domain_expert"])
        assert sign_in(client, lead.name).status_code == 303

        page = client.get("/console/cases")
        assert page.status_code == 200
        assert "Units of work" in page.text
        posted = client.post(
            "/console/cases",
            data={
                "csrf_token": csrf_from(page.text),
                "kind": "claim",
                "client": "Acme Mutual",
                "title": "Claim 4471",
                "subject_ref": "ACME-4471",
                "owner": "",
                "sla_due_at": "",
            },
            follow_redirects=False,
        )
        assert posted.status_code == 303
        location = posted.headers["location"]
        detail = client.get(location)
        assert detail.status_code == 200
        assert "Acme Mutual" in detail.text
        assert "received" in detail.text
        assert "Name the reviewer" in detail.text


def test_the_console_shows_finance_the_cost_without_the_title(tmp_path: Path) -> None:
    app = create_app(root=tmp_path, llm_kind="scripted", sync_jobs=True)
    with TestClient(app) as client:
        platform = app.state.platform
        lead = enroll(platform, "Lena Lead", ["program_lead"])
        drafter = enroll(platform, "Dana Drafter", ["domain_expert"])
        finance = enroll(platform, "Fiona Finance", ["finance"])
        cases.open_case(
            platform,
            lead,
            kind="study",
            client="Acme Mutual",
            title="Reserve study 12",
            subject_ref="ACME-RS-12",
            owner=drafter.id,
        )
        assert sign_in(client, finance.name).status_code == 303

        page = client.get("/console/cases")

        assert page.status_code == 200
        assert "Acme Mutual" in page.text
        assert "content hidden for this role" in page.text
        assert "Reserve study 12" not in page.text
