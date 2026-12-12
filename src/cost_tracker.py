"""Session token ledger with reference-price estimates and budget guardrails."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .config import get_model_info


@dataclass
class TurnUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    model: str


class SessionCostTracker:
    def __init__(self, max_session_tokens: int = 50_000) -> None:
        self.max_session_tokens = max(1, int(max_session_tokens))
        self.turns: list[TurnUsage] = []

    @property
    def prompt_tokens(self) -> int:
        return sum(turn.prompt_tokens for turn in self.turns)

    @property
    def completion_tokens(self) -> int:
        return sum(turn.completion_tokens for turn in self.turns)

    @property
    def total_tokens(self) -> int:
        return sum(turn.total_tokens for turn in self.turns)

    @property
    def estimated_cost_usd(self) -> float:
        return sum(turn.estimated_cost_usd for turn in self.turns)

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.max_session_tokens - self.total_tokens)

    def add_usage(
        self, prompt_tokens: int, completion_tokens: int, provider: str, model: str
    ) -> TurnUsage:
        prompt = max(0, int(prompt_tokens))
        completion = max(0, int(completion_tokens))
        info: dict[str, Any] = get_model_info(provider, model)
        cost = (
            prompt * float(info["input_usd_per_million"])
            + completion * float(info["output_usd_per_million"])
        ) / 1_000_000
        turn = TurnUsage(prompt, completion, prompt + completion, cost, model)
        self.turns.append(turn)
        return turn

    def check_budget(
        self, estimated_prompt_tokens: int = 0, max_output_tokens: int = 0
    ) -> tuple[bool, str]:
        requested = max(0, int(estimated_prompt_tokens)) + max(
            0, int(max_output_tokens)
        )
        if self.total_tokens + requested > self.max_session_tokens:
            return (
                False,
                f"This request may exceed the {self.max_session_tokens:,}-token "
                f"session budget ({self.remaining_tokens:,} tokens remain).",
            )
        if self.remaining_tokens <= self.max_session_tokens * 0.1:
            return True, f"Only {self.remaining_tokens:,} session tokens remain."
        return True, f"{self.remaining_tokens:,} session tokens remain."

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "max_session_tokens": self.max_session_tokens,
            "remaining_tokens": self.remaining_tokens,
            "turns": [asdict(turn) for turn in self.turns],
        }
