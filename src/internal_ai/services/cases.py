"""The unit of work a client bought, and the rules that keep it honest.

A task is a unit of *machine* work; a case is the thing the client paid for. The
difference is what a service firm is judged on: a case has a clock (arrival to
delivery), a second person who signed it off, and — once the next slice attaches
one — a cost. Three rules live here rather than in a page:

- a case cannot skip from arrival to delivery, because that is the shape of an
  empty answer;
- the person who drafted a case cannot deliver it, because a review the drafter
  performs is not a review;
- a case of another tenant is refused by name, never answered as empty, because
  an empty list reads as "nothing to do" when the truth is "not yours".

The tenant check runs before the role check on purpose: whether the work is
yours to see is not a question a grant can answer.
"""

from __future__ import annotations

from typing import Any

from internal_ai.domain import AuditOutcome, Case, CaseKind, CaseState
from internal_ai.ids import new_id, now_iso
from internal_ai.people import PeopleRegistry
from internal_ai.services.permissions import ACTION_ROLES, Action, allowed, require
from internal_ai.services.tenancy import (
    DEFAULT_TENANT,
    TenantError,
    normalise,
    other_tenant,
    same_tenant,
)
from internal_ai.services.tenancy import check as check_tenant
from internal_ai.store import TransitionError


def _install_tenant(platform: Any) -> str:
    return normalise(platform.settings.tenant or DEFAULT_TENANT)


def open_case(
    platform: Any,
    actor: Any,
    *,
    kind: str,
    client: str,
    title: str,
    subject_ref: str = "",
    owner: str = "",
    sla_due_at: str = "",
    tenant: str = "",
) -> Case:
    """Take a unit of work in, and start its clock.

    ``subject_ref`` is the client's own identifier for the file, never the file:
    a case points at the work, and the work stays where the client's data lives.
    """
    require(platform.audit, actor, Action.OPEN_CASE, f"case:{client}")
    chosen = CaseKind(str(kind))
    name = (client or "").strip()
    if not name:
        raise ValueError("a case needs the client it is for")
    if not (title or "").strip():
        raise ValueError("a case needs a title the reviewer can find")
    case_tenant = check_tenant(tenant or _install_tenant(platform))
    stamp = now_iso()
    case = Case(
        id=new_id("case"),
        kind=chosen,
        client=name,
        title=title.strip(),
        subject_ref=(subject_ref or "").strip(),
        tenant=case_tenant,
        owner=(owner or actor.id).strip(),
        sla_due_at=(sla_due_at or "").strip(),
        created_at=stamp,
        updated_at=stamp,
    )
    platform.store.create_case(case)
    platform.store.record_case_event(case, None, str(case.state), actor.id, actor.kind, "opened")
    platform.audit.record(
        actor=actor.id,
        actor_kind=actor.kind,
        action="case.opened",
        subject=case.id,
        details={
            "kind": str(case.kind),
            "client": case.client,
            "tenant": case.tenant,
            "owner": case.owner,
            "sla_due_at": case.sla_due_at,
        },
        tenant=case.tenant,
    )
    return case


def _load(platform: Any, actor: Any, case_id: str, tenant: str = "") -> Case:
    """The case, or the refusal that says why it is not this person's to touch."""
    case = platform.store.get_case(case_id)
    if case is None:
        raise KeyError("no such case")
    here = normalise(tenant or _install_tenant(platform))
    if not same_tenant(case.tenant, here):
        platform.audit.record(
            actor=actor.id,
            actor_kind=actor.kind,
            action="case.tenant_refused",
            subject=case_id,
            outcome=AuditOutcome.DENIED,
            details={"case_tenant": case.tenant, "asked_by_tenant": here},
            tenant=here,
        )
        raise TenantError(other_tenant("case", case.tenant))
    return case


def assign_reviewer(platform: Any, actor: Any, case_id: str, reviewer: str) -> Case:
    """Name the second person, before there is anything for them to sign.

    The reviewer must be on the roster, must hold a role that may advance a case,
    and must not be the person who drafted it. A name that cannot review is
    refused here rather than at delivery, when the work is already late.
    """
    case = _load(platform, actor, case_id)
    require(platform.audit, actor, Action.ASSIGN_CASE_REVIEWER, case_id)
    person = PeopleRegistry(platform.store).get((reviewer or "").strip())
    if person is None:
        raise ValueError("a reviewer must be a person on the roster")
    if person["id"] == case.owner:
        raise TransitionError("the person who drafted a case cannot review it")
    if not (set(person["roles"]) & ACTION_ROLES[Action.ADVANCE_CASE]):
        raise ValueError(
            "a reviewer needs compliance, domain_expert or program_lead; "
            f"{person['name']} holds none of them"
        )
    case.reviewer = person["id"]
    platform.store.update_case(case)
    platform.audit.record(
        actor=actor.id,
        actor_kind=actor.kind,
        action="case.reviewer_assigned",
        subject=case.id,
        details={"reviewer": person["id"], "owner": case.owner},
        tenant=case.tenant,
    )
    return case


def advance_case(
    platform: Any,
    actor: Any,
    case_id: str,
    target: str,
    note: str = "",
) -> Case:
    """Move a case one legal step, and refuse the steps that skip the work."""
    case = _load(platform, actor, case_id)
    require(platform.audit, actor, Action.ADVANCE_CASE, case_id)
    destination = CaseState(str(target))
    current = CaseState(case.state)
    if destination == CaseState.DELIVERED:
        if not case.reviewer:
            raise TransitionError("a case needs a named reviewer before it can be delivered")
        if case.reviewer == case.owner:
            raise TransitionError("the person who drafted a case cannot deliver it")
        if actor.id == case.owner:
            raise TransitionError("a case cannot be delivered by the person who drafted it")
    if (
        destination in (CaseState.ACCEPTED, CaseState.REJECTED, CaseState.WITHDRAWN)
        and not (note or "").strip()
    ):
        raise ValueError("this move needs a note saying why")
    case = platform.store.set_case_state(case, destination, actor.id, actor.kind, note)
    platform.audit.record(
        actor=actor.id,
        actor_kind=actor.kind,
        action="case.transitioned",
        subject=case.id,
        details={
            "from": str(current),
            "to": str(destination),
            "note": note.strip(),
            "returns": case.returns,
        },
        tenant=case.tenant,
    )
    return case


def list_cases(
    platform: Any,
    actor: Any,
    *,
    state: str = "",
    client: str = "",
    owner: str = "",
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Cases this person may see, with content redacted for a cost-only reader.

    Finance prices the work, so it reads the state, the client and the cost. It
    does not read the title, the client's reference, or the model and dataset ids,
    because none of those are needed to bill and all of them are the client's.
    """
    full = allowed(actor, Action.VIEW_CASES)
    if not full:
        require(platform.audit, actor, Action.VIEW_CASE_COSTS, "cases")
    here = _install_tenant(platform)
    rows = [
        case.to_dict(redact=not full)
        for case in platform.store.list_cases(state=state, client=client, owner=owner, limit=limit)
        if same_tenant(case.tenant, here)
    ]
    return rows


def case_detail(platform: Any, actor: Any, case_id: str) -> dict[str, Any]:
    """One case, its clock, and the moves this person could make next."""
    case = _load(platform, actor, case_id)
    full = allowed(actor, Action.VIEW_CASES)
    if not full:
        require(platform.audit, actor, Action.VIEW_CASE_COSTS, case_id)
    events = [
        {
            "from_state": event.from_state,
            "to_state": event.to_state,
            "actor": event.actor,
            "note": event.note,
            "created_at": event.created_at,
        }
        for event in platform.store.case_events(case.id)
    ]
    if not full:
        for event in events:
            event["note"] = ""
    next_states = (
        sorted(str(state) for state in platform.store.allowed_case_states(case)) if full else []
    )
    return {
        "case": case.to_dict(redact=not full),
        "events": events,
        "next_states": next_states,
    }
