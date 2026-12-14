"""What the served work would have cost at a lab's published price.

The audit row already carries the tokens the model read and wrote, counted by
the tokenizer that ships beside the model. Pricing those counts against
``MODEL_PRICING`` is arithmetic on recorded facts, not a promise about what a
buyer saved: the other half of that is their own invoice, which this module
never guesses.

A request whose token counts were not recorded contributes nothing and is
counted apart. Pricing it at zero would quietly inflate a savings claim, and a
claim that cannot be checked is the one thing this platform may not ship.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from internal_ai.domain import AuditEvent
from internal_ai.llm import DEFAULT_MODEL, MODEL_PRICING, token_cost_usd


@dataclass(frozen=True, slots=True)
class Displacement:
    comparison_model: str
    requests: int
    unpriced_requests: int
    input_tokens: int
    output_tokens: int
    displaced_usd: float
    box_annual_usd: float

    @property
    def per_request_usd(self) -> float:
        return self.displaced_usd / self.requests if self.requests else 0.0

    @property
    def break_even_requests_per_year(self) -> float | None:
        """Requests a year at this price to cover the machine, or None without one.

        Volume, not a forecast: the operator compares it with the traffic they
        already pay for. Turning it into an annual saving needs their volumes,
        and inventing those would be the same lie in a friendlier font.
        """
        if self.box_annual_usd <= 0 or self.per_request_usd <= 0:
            return None
        return self.box_annual_usd / self.per_request_usd

    def as_dict(self) -> dict[str, Any]:
        return {
            "comparison_model": self.comparison_model,
            "requests": self.requests,
            "unpriced_requests": self.unpriced_requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "displaced_usd": round(self.displaced_usd, 6),
            "displaced_per_1000": round(1000 * self.per_request_usd, 6),
            "box_annual_usd": round(self.box_annual_usd, 2),
            "break_even_requests_per_year": (
                None
                if self.break_even_requests_per_year is None
                else round(self.break_even_requests_per_year)
            ),
        }


def displaced_totals(
    events: Iterable[AuditEvent],
    comparison_model: str = DEFAULT_MODEL,
    box_annual_usd: float = 0.0,
) -> Displacement:
    if comparison_model not in MODEL_PRICING:
        raise ValueError(
            f"no published price for {comparison_model!r}; add it to MODEL_PRICING "
            "before pricing work against it"
        )
    requests = 0
    unpriced = 0
    input_tokens = 0
    output_tokens = 0
    displaced = 0.0
    for event in events:
        prompt = event.details.get("prompt_tokens")
        completion = event.details.get("completion_tokens")
        if not isinstance(prompt, int) or not isinstance(completion, int):
            unpriced += 1
            continue
        requests += 1
        input_tokens += prompt
        output_tokens += completion
        displaced += token_cost_usd(comparison_model, prompt, completion)
    return Displacement(
        comparison_model=comparison_model,
        requests=requests,
        unpriced_requests=unpriced,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        displaced_usd=displaced,
        box_annual_usd=box_annual_usd,
    )
