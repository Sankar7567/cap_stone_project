"""Unified Groq, Gemini, and offline mock chat client."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable

from .config import MODEL_CATALOG, get_api_key
from .schemas import StructuredAssistantReply, parse_structured_reply

STRUCTURED_INSTRUCTION = (
    "Return only a JSON object with exactly these fields: direct_answer (string), "
    "key_points (array of strings), confidence (high, medium, or low), and "
    "follow_up_question (string). Do not wrap it in markdown."
)


class LLMServiceError(RuntimeError):
    """A safe, user-facing error raised by the model service."""


@dataclass
class LLMResponse:
    content: str
    structured_data: StructuredAssistantReply | None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: int
    model: str
    provider: str
    rate_limit_info: dict[str, str] = field(default_factory=dict)


def _read_status(exc: Exception) -> int | None:
    for value in (getattr(exc, "status_code", None), getattr(exc, "code", None)):
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            pass
    response = getattr(exc, "response", None)
    for value in (
        getattr(response, "status_code", None),
        getattr(response, "status", None),
    ):
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            pass
    return None


def _read_headers(exc: Exception) -> dict[str, str]:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or getattr(exc, "headers", None)
    if not headers:
        return {}
    try:
        return {str(key).lower(): str(value) for key, value in headers.items()}
    except Exception:
        return {}


def _usage_value(usage: Any, *names: str) -> int:
    for name in names:
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        if value is not None:
            try:
                return max(0, int(value))
            except (TypeError, ValueError):
                pass
    return 0


class UnifiedLLMClient:
    """Generate responses through one of the supported API or mock providers."""

    def __init__(
        self,
        provider: str = "mock",
        api_key: str | None = None,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
        random_fn: Callable[[], float] = random.random,
    ) -> None:
        if provider not in {"groq", "gemini", "mock"}:
            raise ValueError("provider must be groq, gemini, or mock")
        self.provider = provider
        self.api_key = api_key
        self.max_retries = max(0, int(max_retries))
        self.sleep_fn = sleep_fn
        self.random_fn = random_fn

    def generate(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.4,
        top_p: float = 1.0,
        max_tokens: int = 512,
        structured_mode: bool = False,
    ) -> LLMResponse:
        provider = self.provider
        key = get_api_key(provider, self.api_key)
        if provider != "mock" and not key:
            # Without a key, the CLI remains usable as an offline demonstration.
            provider = "mock"
            model = next(iter(MODEL_CATALOG["mock"]))
        if model is None:
            model = next(iter(MODEL_CATALOG[provider]))
        if provider == "mock":
            return self._mock_response(messages, model, structured_mode)
        if provider == "groq":
            return self._with_retries(
                lambda: self._generate_groq(
                    messages, model, key, temperature, top_p, max_tokens, structured_mode
                ),
                model,
                provider,
            )
        return self._with_retries(
            lambda: self._generate_gemini(
                messages, model, key, temperature, top_p, max_tokens, structured_mode
            ),
            model,
            provider,
        )

    def _with_retries(
        self, call: Callable[[], LLMResponse], model: str, provider: str
    ) -> LLMResponse:
        for attempt in range(self.max_retries + 1):
            try:
                return call()
            except Exception as exc:
                status = _read_status(exc)
                message = str(exc).lower()
                transient = status in {408, 429, 500, 502, 503, 504} or any(
                    marker in message
                    for marker in (
                        "timeout",
                        "timed out",
                        "connection reset",
                        "temporarily unavailable",
                    )
                )
                if status in {401, 403}:
                    raise LLMServiceError(
                        f"{provider.title()} rejected the API key. Check the key and try again."
                    ) from exc
                if not transient:
                    raise LLMServiceError(
                        f"{provider.title()} request failed: {exc}"
                    ) from exc
                if attempt >= self.max_retries:
                    raise LLMServiceError(
                        f"{provider.title()} is temporarily unavailable after "
                        f"{attempt + 1} attempts. Please try again shortly."
                    ) from exc
                headers = _read_headers(exc)
                retry_after = headers.get("retry-after")
                if retry_after:
                    try:
                        delay = max(0.0, float(retry_after))
                    except ValueError:
                        try:
                            retry_at = parsedate_to_datetime(retry_after)
                            if retry_at.tzinfo is None:
                                retry_at = retry_at.replace(tzinfo=timezone.utc)
                            delay = max(
                                0.0,
                                (retry_at - datetime.now(timezone.utc)).total_seconds(),
                            )
                        except (TypeError, ValueError, OverflowError):
                            delay = float(2**attempt)
                else:
                    delay = float(2**attempt)
                    delay += self.random_fn() * 0.25
                self.sleep_fn(delay)
        raise LLMServiceError(f"Unable to contact {provider} for model {model}.")

    @staticmethod
    def _generate_groq(
        messages: list[dict[str, str]],
        model: str,
        api_key: str | None,
        temperature: float,
        top_p: float,
        max_tokens: int,
        structured_mode: bool,
    ) -> LLMResponse:
        try:
            from groq import Groq
        except ImportError as exc:
            raise LLMServiceError("Install the groq package to use Groq.") from exc

        request_messages = [dict(message) for message in messages]
        if structured_mode:
            if request_messages and request_messages[0].get("role") == "system":
                request_messages[0]["content"] += "\n\n" + STRUCTURED_INSTRUCTION
            else:
                request_messages.insert(
                    0, {"role": "system", "content": STRUCTURED_INSTRUCTION}
                )
        start = time.perf_counter()
        request = {
            "model": model,
            "messages": request_messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_completion_tokens": max_tokens,
            "response_format": {"type": "json_object"}
            if structured_mode
            else {"type": "text"},
        }
        endpoint = Groq(api_key=api_key).chat.completions
        raw_endpoint = getattr(endpoint, "with_raw_response", None)
        raw_response = None
        if raw_endpoint is not None:
            raw_response = raw_endpoint.create(**request)
            response = raw_response.parse()
        else:
            response = endpoint.create(**request)
        latency = round((time.perf_counter() - start) * 1000)
        content = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        prompt = _usage_value(usage, "prompt_tokens")
        completion = _usage_value(usage, "completion_tokens")
        headers = getattr(raw_response, "headers", None) or {}
        if not headers:
            sdk_response = getattr(response, "_response", None) or getattr(
                response, "response", None
            )
            headers = getattr(sdk_response, "headers", None) or {}
        rate_info = {
            str(key).lower(): str(value)
            for key, value in getattr(headers, "items", lambda: [])()
            if str(key).lower().startswith("x-ratelimit-")
        }
        structured = parse_structured_reply(content) if structured_mode else None
        return LLMResponse(
            content=content,
            structured_data=structured,
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            latency_ms=latency,
            model=model,
            provider="groq",
            rate_limit_info=rate_info,
        )

    @staticmethod
    def _generate_gemini(
        messages: list[dict[str, str]],
        model: str,
        api_key: str | None,
        temperature: float,
        top_p: float,
        max_tokens: int,
        structured_mode: bool,
    ) -> LLMResponse:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise LLMServiceError("Install google-genai to use Gemini.") from exc

        system_instruction = ""
        contents: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            if role == "system":
                system_instruction = message.get("content", "")
            elif role in {"user", "assistant"}:
                contents.append(
                    {
                        "role": "user" if role == "user" else "model",
                        "parts": [message.get("content", "")],
                    }
                )
        if structured_mode:
            system_instruction = (
                system_instruction + "\n\n" + STRUCTURED_INSTRUCTION
            ).strip()
        config_args: dict[str, Any] = {
            "temperature": temperature,
            "top_p": top_p,
            "max_output_tokens": max_tokens,
        }
        if system_instruction:
            config_args["system_instruction"] = system_instruction
        if structured_mode:
            config_args["response_mime_type"] = "application/json"
            config_args["response_schema"] = StructuredAssistantReply
        start = time.perf_counter()
        response = genai.Client(api_key=api_key).models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(**config_args),
        )
        latency = round((time.perf_counter() - start) * 1000)
        content = response.text or ""
        usage = getattr(response, "usage_metadata", None)
        prompt = _usage_value(usage, "prompt_token_count", "prompt_tokens")
        completion = _usage_value(
            usage, "candidates_token_count", "completion_tokens"
        )
        structured = parse_structured_reply(content) if structured_mode else None
        return LLMResponse(
            content=content,
            structured_data=structured,
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            latency_ms=latency,
            model=model,
            provider="gemini",
        )

    @staticmethod
    def _mock_response(
        messages: list[dict[str, str]], model: str, structured_mode: bool
    ) -> LLMResponse:
        prompt = sum(
            max(1, (len(message.get("content", "")) + 3) // 4)
            for message in messages
        )
        question = next(
            (
                item.get("content", "")
                for item in reversed(messages)
                if item.get("role") == "user"
            ),
            "your request",
        )
        if structured_mode:
            data = StructuredAssistantReply(
                direct_answer=f"Offline demo response for: {question[:180]}",
                key_points=[
                    "This response was generated by the built-in mock provider.",
                    "Add a Groq or Gemini key to use a live model.",
                ],
                confidence="medium",
                follow_up_question="Would you like to try this with a live API key?",
            )
            content = data.model_dump_json()
        else:
            data = None
            content = (
                f"**Offline demo mode**\n\nI received: “{question[:240]}”\n\n"
                "This reply comes from the built-in mock provider. Choose Groq or Gemini "
                "and add an API key to get a live model response."
            )
        completion = max(1, (len(content) + 3) // 4)
        return LLMResponse(
            content=content,
            structured_data=data,
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            latency_ms=4,
            model=model,
            provider="mock",
        )
