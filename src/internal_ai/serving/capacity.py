"""What one machine buys: users at a target speed, and what is left to sell.

A box that serves the company is idle for part of the day. This module answers
the middle way from the rows the box already wrote: the tokens each answer
produced over the time it took. Nothing here assumes batching. The measured
rate is what one request got while the concurrency semaphore held the others
out, so ``users_at_target`` is the count that still sees the target speed when
the box answers them one at a time. Batching would raise that count, and this
install has not measured it, so it is not claimed.

The sellable part is a share of the box's hours, given by the operator. The
company's own work keeps the box first; the sale fills the remainder. A figure
built on any other order would describe a machine nobody deployed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from internal_ai.domain import AuditEvent

SECONDS_PER_YEAR = 365 * 24 * 60 * 60
LEVELS = (1, 2, 4, 8)


@dataclass(frozen=True, slots=True)
class Measured:
    requests: int
    output_tokens_per_second: float
    tokens_per_second: float
    tokens_per_request: float
    source: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "output_tokens_per_second": round(self.output_tokens_per_second, 3),
            "tokens_per_second": round(self.tokens_per_second, 3),
            "tokens_per_request": round(self.tokens_per_request, 1),
            "source": self.source,
        }


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def measured_rates(events: Iterable[AuditEvent], override_tok_s: float = 0.0) -> Measured:
    """The output rate and the tokens a request used, from the served rows.

    A row with no counts or no latency contributes nothing, because a rate
    invented from a missing time is a capacity claim with no machine behind it.
    ``override_tok_s`` replaces the measured speed, for a run made on a
    different box, and never replaces the token counts: the volume still comes
    from what this install actually served.
    """
    if override_tok_s < 0:
        raise ValueError("measured speed cannot be below zero tokens per second")
    output: list[float] = []
    total: list[float] = []
    per_request: list[float] = []
    for event in events:
        prompt = event.details.get("prompt_tokens")
        completion = event.details.get("completion_tokens")
        latency = event.details.get("latency_ms")
        if not isinstance(prompt, int) or not isinstance(completion, int):
            continue
        if completion <= 0 or not isinstance(latency, (int, float)) or latency <= 0:
            continue
        seconds = float(latency) / 1000
        output.append(completion / seconds)
        total.append((prompt + completion) / seconds)
        per_request.append(float(prompt + completion))
    if not output:
        raise ValueError(
            "no measured throughput: serve a request that records token counts and "
            "latency before planning capacity from it"
        )
    tokens_per_request = sum(per_request) / len(per_request)
    source = "rows"
    rate = _median(output)
    rate_total = _median(total)
    if override_tok_s > 0:
        # Keep the read/write mix the rows show and move only the speed, so the
        # override cannot smuggle in a volume this machine never produced.
        ratio = rate_total / rate if rate else 1.0
        rate = override_tok_s
        rate_total = override_tok_s * ratio
        source = "override"
    return Measured(
        requests=len(output),
        output_tokens_per_second=rate,
        tokens_per_second=rate_total,
        tokens_per_request=tokens_per_request,
        source=source,
    )


@dataclass(frozen=True, slots=True)
class CapacityPlan:
    measured: Measured
    target_tok_s: float
    sell_share: float
    box_annual_usd: float
    price_per_million_usd: float

    @property
    def users_at_target(self) -> int:
        """How many people still see the target speed on one serialising box."""
        return max(0, math.floor(self.measured.output_tokens_per_second / self.target_tok_s))

    def per_user_at(self, users: int) -> float:
        if users <= 0:
            raise ValueError("users must be more than zero")
        return self.measured.output_tokens_per_second / users

    @property
    def internal_share(self) -> float:
        return 1.0 - self.sell_share

    @property
    def sold_tokens_per_year(self) -> float | None:
        """Tokens the idle share can carry, or None when the box cannot hold one user."""
        if self.users_at_target == 0 or self.sell_share <= 0:
            return None
        return self.measured.tokens_per_second * SECONDS_PER_YEAR * self.sell_share

    @property
    def revenue_per_year_usd(self) -> float | None:
        """What the sold share earns at the operator's own price, or None without one."""
        sold = self.sold_tokens_per_year
        if sold is None or self.price_per_million_usd <= 0:
            return None
        return sold / 1_000_000 * self.price_per_million_usd

    @property
    def break_even_price_per_million_usd(self) -> float | None:
        """The price a million sold tokens needs to cover the machine, or None."""
        sold = self.sold_tokens_per_year
        if sold is None or self.box_annual_usd <= 0:
            return None
        return self.box_annual_usd / (sold / 1_000_000)

    @property
    def covers_machine(self) -> bool | None:
        revenue = self.revenue_per_year_usd
        if revenue is None or self.box_annual_usd <= 0:
            return None
        return revenue >= self.box_annual_usd

    def levels(self) -> list[dict[str, Any]]:
        """The speed each user sees as more of them share the same measured rate."""
        return [
            {
                "users": users,
                "per_user_tok_s": round(self.per_user_at(users), 3),
                "meets_target": self.per_user_at(users) >= self.target_tok_s,
            }
            for users in LEVELS
        ]

    def unknowns(self) -> list[str]:
        reasons: list[str] = []
        if self.users_at_target == 0:
            reasons.append(
                f"the box measured {self.measured.output_tokens_per_second:.1f} tok/s, "
                f"below the {self.target_tok_s:g} tok/s target for one user"
            )
        if self.sell_share <= 0:
            reasons.append("no share of the box is sold: pass --sell-share")
        if self.price_per_million_usd <= 0:
            reasons.append("no price is set: pass --price-per-million with what you charge")
        if self.box_annual_usd <= 0:
            reasons.append("no machine cost: pass --box-annual-usd for the break-even")
        return reasons

    def as_dict(self) -> dict[str, Any]:
        revenue = self.revenue_per_year_usd
        break_even = self.break_even_price_per_million_usd
        sold = self.sold_tokens_per_year
        return {
            "measured": self.measured.as_dict(),
            "target_tok_s": self.target_tok_s,
            "users_at_target": self.users_at_target,
            "levels": self.levels(),
            "sell_share": round(self.sell_share, 4),
            "internal_share": round(self.internal_share, 4),
            "sold_tokens_per_year": None if sold is None else round(sold),
            "price_per_million_usd": round(self.price_per_million_usd, 4),
            "revenue_per_year_usd": None if revenue is None else round(revenue, 2),
            "box_annual_usd": round(self.box_annual_usd, 2),
            "break_even_price_per_million_usd": (
                None if break_even is None else round(break_even, 4)
            ),
            "covers_machine": self.covers_machine,
            "unknowns": self.unknowns(),
        }


def capacity_plan(
    events: Iterable[AuditEvent],
    target_tok_s: float = 20.0,
    sell_share: float = 0.0,
    box_annual_usd: float = 0.0,
    price_per_million_usd: float = 0.0,
    override_tok_s: float = 0.0,
) -> CapacityPlan:
    """Plan the middle way, refusing a shape that would be a claim rather than a fact."""
    if target_tok_s <= 0:
        raise ValueError("the target speed must be more than zero tokens per second")
    if not 0.0 <= sell_share <= 1.0:
        raise ValueError("the sold share must be between 0 and 1")
    if box_annual_usd < 0 or price_per_million_usd < 0:
        raise ValueError("a machine cost and a price cannot be below zero")
    return CapacityPlan(
        measured=measured_rates(events, override_tok_s),
        target_tok_s=target_tok_s,
        sell_share=sell_share,
        box_annual_usd=box_annual_usd,
        price_per_million_usd=price_per_million_usd,
    )
