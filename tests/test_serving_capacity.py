"""The middle way: one box, several users at a target speed, and what is left to sell."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from internal_ai.cli import main
from internal_ai.domain import AuditEvent, AuditOutcome
from internal_ai.ids import new_id
from internal_ai.serving.capacity import (
    SECONDS_PER_YEAR,
    capacity_plan,
    measured_rates,
)


def _event(
    platform,
    prompt_tokens: int | None,
    completion_tokens: int = 0,
    latency: float = 2000.0,
) -> None:
    details: dict[str, object] = {"latency_ms": latency, "citation_passed": True, "hits": 1}
    if prompt_tokens is not None:
        details["prompt_tokens"] = prompt_tokens
        details["completion_tokens"] = completion_tokens
    platform.store.append_audit(
        AuditEvent(
            id=new_id("aud"),
            seq=0,
            actor="ada",
            actor_kind="human",
            action="serving.request",
            subject="/v1/answer",
            outcome=AuditOutcome.SUCCESS,
            details=details,
            cost_usd=0.0,
            created_at=datetime.now(UTC).isoformat(),
        )
    )


def _rows(platform):
    return platform.store.list_audit(action="serving.request", limit=10)


def test_the_rate_is_what_the_box_actually_served(platform) -> None:
    """100 tokens in 2 seconds is 50 tokens a second, not a brochure figure."""
    _event(platform, 1000, 100)
    _event(platform, 1000, 100)
    measured = measured_rates(_rows(platform))
    assert measured.requests == 2
    assert measured.output_tokens_per_second == pytest.approx(50.0)
    assert measured.tokens_per_second == pytest.approx(550.0)
    assert measured.tokens_per_request == pytest.approx(1100.0)


def test_a_row_with_no_counts_or_no_time_is_not_measured(platform) -> None:
    _event(platform, 1000, 100)
    _event(platform, None)
    _event(platform, 1000, 100, latency=0.0)
    assert measured_rates(_rows(platform)).requests == 1


def test_no_served_row_means_no_rate_rather_than_zero(platform) -> None:
    """A zero rate would plan a machine, and a plan from no measurement is a guess."""
    with pytest.raises(ValueError, match="no measured throughput"):
        measured_rates([])
    with pytest.raises(ValueError, match="no measured throughput"):
        capacity_plan([], target_tok_s=20.0)


def test_a_target_speed_of_zero_is_refused(platform) -> None:
    _event(platform, 1000, 100)
    with pytest.raises(ValueError, match="target speed"):
        capacity_plan(_rows(platform), target_tok_s=0.0)


def test_a_sold_share_outside_the_box_is_refused(platform) -> None:
    _event(platform, 1000, 100)
    for share in (-0.1, 1.5):
        with pytest.raises(ValueError, match="between 0 and 1"):
            capacity_plan(_rows(platform), sell_share=share)


def test_a_negative_price_or_machine_cost_is_refused(platform) -> None:
    _event(platform, 1000, 100)
    with pytest.raises(ValueError, match="cannot be below zero"):
        capacity_plan(_rows(platform), price_per_million_usd=-1.0)
    with pytest.raises(ValueError, match="cannot be below zero"):
        capacity_plan(_rows(platform), box_annual_usd=-1.0)


def test_more_users_share_the_same_rate(platform) -> None:
    """One box, one stream at a time: the second user halves the first user's speed."""
    _event(platform, 1000, 100)
    plan = capacity_plan(_rows(platform), target_tok_s=20.0)
    assert plan.users_at_target == 2
    assert plan.per_user_at(1) == pytest.approx(50.0)
    assert plan.per_user_at(2) == pytest.approx(25.0)
    assert plan.per_user_at(4) == pytest.approx(12.5)
    levels = {row["users"]: row for row in plan.levels()}
    assert levels[2]["meets_target"] is True
    assert levels[4]["meets_target"] is False
    with pytest.raises(ValueError, match="more than zero"):
        plan.per_user_at(0)


def test_a_box_that_cannot_hold_one_user_claims_no_revenue(platform) -> None:
    """10 tok/s against a 20 tok/s target is no user at target, so nothing is sold."""
    _event(platform, 1000, 20)
    plan = capacity_plan(
        _rows(platform), target_tok_s=20.0, sell_share=0.5, price_per_million_usd=1.0
    )
    assert plan.users_at_target == 0
    assert plan.sold_tokens_per_year is None
    assert plan.revenue_per_year_usd is None
    assert plan.covers_machine is None
    assert any("below the 20 tok/s target" in reason for reason in plan.unknowns())


def test_the_sold_share_is_the_part_that_earns(platform) -> None:
    _event(platform, 1000, 100)
    plan = capacity_plan(
        _rows(platform),
        target_tok_s=20.0,
        sell_share=0.5,
        price_per_million_usd=1.0,
        box_annual_usd=4000.0,
    )
    expected = 550.0 * SECONDS_PER_YEAR * 0.5
    assert plan.sold_tokens_per_year == pytest.approx(expected)
    assert plan.revenue_per_year_usd == pytest.approx(expected / 1_000_000)
    assert plan.internal_share == pytest.approx(0.5)
    assert plan.covers_machine is True
    assert plan.break_even_price_per_million_usd == pytest.approx(4000.0 / (expected / 1e6))


def test_a_price_below_cost_is_reported_as_not_covering_the_machine(platform) -> None:
    _event(platform, 1000, 100)
    plan = capacity_plan(
        _rows(platform),
        sell_share=0.5,
        price_per_million_usd=0.01,
        box_annual_usd=4000.0,
    )
    assert plan.covers_machine is False


def test_a_share_nobody_sells_earns_nothing(platform) -> None:
    _event(platform, 1000, 100)
    plan = capacity_plan(_rows(platform), sell_share=0.0, price_per_million_usd=1.0)
    assert plan.sold_tokens_per_year is None
    assert plan.revenue_per_year_usd is None
    assert any("--sell-share" in reason for reason in plan.unknowns())


def test_an_override_moves_the_speed_and_keeps_the_read_write_mix(platform) -> None:
    """A run on another box may set the rate; it may not invent the tokens per request."""
    _event(platform, 1000, 100)
    plan = capacity_plan(_rows(platform), override_tok_s=100.0)
    assert plan.measured.source == "override"
    assert plan.measured.output_tokens_per_second == pytest.approx(100.0)
    assert plan.measured.tokens_per_request == pytest.approx(1100.0)
    assert plan.measured.tokens_per_second == pytest.approx(1100.0)
    with pytest.raises(ValueError, match="cannot be below zero"):
        measured_rates(_rows(platform), override_tok_s=-1.0)


def test_the_cli_prints_the_middle_way(platform, capsys) -> None:
    _event(platform, 1000, 100)
    _event(platform, 1000, 100)
    root = str(platform.settings.root)
    code = main(
        [
            "--root",
            root,
            "serve",
            "capacity",
            "--target-tok-s",
            "20",
            "--sell-share",
            "0.5",
            "--price-per-million",
            "1",
            "--box-annual-usd",
            "4000",
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert "measured 50.0 tok/s" in output
    assert "users_at_target 2" in output
    assert "4 user(s) 12.5 tok/s below target" in output
    assert "sell_share 0.5  internal_share 0.5" in output
    assert "revenue_per_year 8672.40 USD" in output
    assert "covers_machine true" in output
    assert "break_even 0.4612 USD per million" in output


def test_the_cli_names_what_a_plan_is_missing(platform, capsys) -> None:
    _event(platform, 1000, 100)
    root = str(platform.settings.root)
    assert main(["--root", root, "serve", "capacity", "--sell-share", "0.5"]) == 0
    output = capsys.readouterr().out
    assert "unknown: no price is set" in output
    assert "unknown: no machine cost" in output


def test_the_cli_refuses_a_plan_it_cannot_compute(platform, capsys) -> None:
    root = str(platform.settings.root)
    code = main(["--root", root, "serve", "capacity", "--sell-share", "2"])
    assert code == 1
    assert "between 0 and 1" in capsys.readouterr().err

    code = main(["--root", root, "serve", "capacity"])
    assert code == 1
    assert "no measured throughput" in capsys.readouterr().err
