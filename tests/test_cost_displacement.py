"""What served work would have cost elsewhere is arithmetic on recorded tokens."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import pytest

from internal_ai.cli import main
from internal_ai.domain import AuditEvent, AuditOutcome
from internal_ai.ids import new_id
from internal_ai.llm import MODEL_PRICING, AnthropicAdapter, token_cost_usd
from internal_ai.serving.cost_displacement import displaced_totals
from internal_ai.serving.report import serve_report

SONNET = "claude-sonnet-4-5-20250929"


def _event(
    platform,
    prompt_tokens: int | None,
    completion_tokens: int = 0,
    latency: float = 10.0,
    cost: float = 0.0,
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
            cost_usd=cost,
            created_at=datetime.now(UTC).isoformat(),
        )
    )


def _brief(platform, latency_ms: int = 50) -> None:
    platform.store.conn.execute(
        "INSERT INTO project_brief (id, payload, updated_at, updated_by) VALUES (?,?,?,?)",
        (
            "brief",
            json.dumps({"latency_ms": latency_ms, "timeline": "30 days"}),
            "2026-10-01T00:00:00+00:00",
            "test",
        ),
    )


def test_a_million_tokens_cost_what_the_lab_quotes() -> None:
    """The table is per token; dividing by the wrong million makes a cap 1000x loose."""
    assert token_cost_usd(SONNET, 1_000_000, 0) == pytest.approx(3.0)
    assert token_cost_usd(SONNET, 0, 1_000_000) == pytest.approx(15.0)
    assert token_cost_usd("claude-haiku-4-5-20251001", 1_000_000, 1_000_000) == pytest.approx(6.0)


def test_a_model_without_a_published_price_is_refused() -> None:
    with pytest.raises(ValueError, match="no published price"):
        token_cost_usd("some-unlisted-model", 10, 10)
    with pytest.raises(ValueError, match="no published price"):
        displaced_totals([], "some-unlisted-model")
    assert "some-unlisted-model" not in MODEL_PRICING


def test_an_unpriced_model_is_refused_before_it_can_spend(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A call nothing can price is a call no budget can see, so it never leaves."""
    calls: list[str] = []

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
            pass

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *args) -> None:  # type: ignore[no-untyped-def]
            return None

        def post(self, url: str, json: dict, headers: dict) -> None:
            calls.append(url)
            raise AssertionError("the request must not leave for an unpriced model")

    monkeypatch.setenv("INTERNAL_AI_OFFLINE", "0")
    monkeypatch.setattr(httpx, "Client", FakeClient)
    adapter = AnthropicAdapter(model="some-unlisted-model", api_key="test-key")
    with pytest.raises(ValueError, match="no published price"):
        adapter.complete("hello")
    assert calls == []


def test_displacement_prices_the_tokens_that_were_served(platform) -> None:
    _event(platform, 2500, 200)
    _event(platform, 2500, 200)
    totals = displaced_totals(platform.store.list_audit(action="serving.request", limit=10), SONNET)
    assert totals.requests == 2
    assert totals.input_tokens == 5000
    assert totals.output_tokens == 400
    assert totals.per_request_usd == pytest.approx(0.0105)
    assert totals.as_dict()["displaced_per_1000"] == pytest.approx(10.5)


def test_a_request_with_no_token_counts_is_counted_not_priced(platform) -> None:
    """A missing count priced at zero would inflate the claim in the buyer's favour."""
    _event(platform, 2500, 200)
    _event(platform, None)
    totals = displaced_totals(platform.store.list_audit(action="serving.request", limit=10), SONNET)
    assert totals.requests == 1
    assert totals.unpriced_requests == 1
    assert totals.displaced_usd == pytest.approx(0.0105)


def test_no_machine_cost_means_no_break_even(platform) -> None:
    _event(platform, 2500, 200)
    totals = displaced_totals(platform.store.list_audit(action="serving.request", limit=10), SONNET)
    assert totals.break_even_requests_per_year is None
    assert totals.as_dict()["break_even_requests_per_year"] is None


def test_break_even_is_the_volume_that_covers_the_machine(platform) -> None:
    _event(platform, 2500, 200)
    events = platform.store.list_audit(action="serving.request", limit=10)
    totals = displaced_totals(events, SONNET, box_annual_usd=3733.0)
    assert totals.break_even_requests_per_year == pytest.approx(355_524, rel=1e-3)


def test_the_report_shows_displaced_spend_beside_the_real_cost(platform) -> None:
    _brief(platform)
    _event(platform, 2500, 200)
    _event(platform, 2500, 200)
    report = serve_report(platform, comparison_model=SONNET, box_annual_usd=3733.0)
    assert report["cost_per_1000"] == 0.0
    assert report["displaced"]["displaced_per_1000"] == pytest.approx(10.5)
    assert report["displaced"]["unpriced_requests"] == 0
    assert report["displaced"]["break_even_requests_per_year"] == pytest.approx(355_524, rel=1e-3)


def test_the_cli_says_which_number_the_break_even_is_missing(platform, capsys) -> None:
    """A break-even with no volume and one with no machine cost are different answers."""
    root = str(platform.settings.root)
    assert main(["--root", root, "serve", "report", "--box-annual-usd", "3733"]) == 0
    assert "no priced serving request" in capsys.readouterr().out

    _event(platform, 2500, 200)
    assert main(["--root", root, "serve", "report"]) == 0
    assert "--box-annual-usd" in capsys.readouterr().out

    assert main(["--root", root, "serve", "report", "--box-annual-usd", "3733"]) == 0
    output = capsys.readouterr().out
    assert "break_even 355524" in output
    assert "displaced_per_1000 10.5" in output


def test_an_unlisted_comparison_model_stops_the_command(platform, capsys) -> None:
    root = str(platform.settings.root)
    code = main(["--root", root, "serve", "report", "--comparison-model", "some-unlisted-model"])
    assert code == 1
    assert "no published price for 'some-unlisted-model'" in capsys.readouterr().err


def test_the_report_does_not_charge_the_budget_for_displaced_spend(platform) -> None:
    """Displaced spend is what a buyer avoided; the platform did not spend it."""
    _brief(platform)
    _event(platform, 2500, 200)
    serve_report(platform, comparison_model=SONNET, box_annual_usd=3733.0)
    assert platform.store.spend_by("global", "global") == 0.0
    assert platform.store.list_budget_periods("default") == []
