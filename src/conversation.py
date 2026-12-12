"""Role-structured conversation storage, trimming, and transcript exports."""

from __future__ import annotations

import json
import math


def estimate_tokens(text: str) -> int:
    """Stable, deliberately rough estimate used only for context budgeting."""
    return math.ceil(len(text) / 3.8)


class ConversationManager:
    """Keep system instructions separate and pin them only on API requests."""

    def __init__(
        self,
        system_instruction: str = "You are a helpful assistant.",
        messages: list[dict[str, str]] | None = None,
    ) -> None:
        self.system_instruction = system_instruction.strip()
        self.messages: list[dict[str, str]] = []
        if messages:
            for message in messages:
                if message.get("role") in {"user", "assistant"}:
                    self.messages.append(
                        {"role": message["role"], "content": str(message.get("content", ""))}
                    )

    def set_system_instruction(self, instruction: str) -> None:
        self.system_instruction = instruction.strip()

    def add_user_message(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_assistant_message(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})

    def clear(self) -> None:
        self.messages.clear()

    def get_trimmed_messages(
        self,
        max_turns: int = 8,
        max_context_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        """Return system plus newest turns within both requested limits."""
        system = {"role": "system", "content": self.system_instruction}
        available = max_context_tokens
        if available is not None:
            available = max(0, available - estimate_tokens(self.system_instruction))

        turns: list[list[dict[str, str]]] = []
        pending: list[dict[str, str]] = []
        for message in self.messages:
            if message["role"] == "user":
                if pending:
                    turns.append(pending)
                pending = [message]
            elif pending:
                pending.append(message)
            else:
                turns.append([message])
        if pending:
            turns.append(pending)

        retained: list[list[dict[str, str]]] = []
        used_tokens = 0
        for turn in reversed(turns[-max(1, max_turns) :]):
            turn_tokens = sum(estimate_tokens(item["content"]) for item in turn)
            if available is not None and used_tokens + turn_tokens > available:
                continue
            retained.append(turn)
            used_tokens += turn_tokens

        result = [system]
        for turn in reversed(retained):
            result.extend(turn)
        return result

    def export_json(self) -> str:
        return json.dumps(
            {"system_instruction": self.system_instruction, "messages": self.messages},
            ensure_ascii=False,
            indent=2,
        )

    def export_markdown(self) -> str:
        rows = ["# AI Chat Studio transcript", ""]
        for message in self.messages:
            heading = "You" if message["role"] == "user" else "Assistant"
            rows.extend([f"## {heading}", "", message["content"].strip(), ""])
        return "\n".join(rows).rstrip() + "\n"
