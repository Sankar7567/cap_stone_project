"""Structured response schema and tolerant JSON parsing."""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class StructuredAssistantReply(BaseModel):
    """Response contract shared by the web app and Python client."""

    model_config = ConfigDict(extra="forbid")

    direct_answer: str = Field(description="A concise direct response to the user.")
    key_points: list[str] = Field(description="Important supporting points.")
    confidence: Literal["high", "medium", "low"]
    follow_up_question: str = Field(description="A useful next question, or an empty string.")


def parse_structured_reply(raw_text: str) -> StructuredAssistantReply:
    """Parse JSON, removing an optional surrounding markdown code fence."""
    text = raw_text.strip()
    fence = chr(96) * 3
    pattern = re.escape(fence) + r"(?:json)?\s*(.*?)\s*" + re.escape(fence)
    fenced = re.fullmatch(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Response was not valid JSON: {exc.msg}") from exc
    try:
        return StructuredAssistantReply.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Response did not match the required schema: {exc}") from exc
