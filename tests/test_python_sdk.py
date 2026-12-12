from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.config import load_environment
from src.conversation import ConversationManager
from src.cost_tracker import SessionCostTracker
from src.llm_client import LLMResponse, LLMServiceError, UnifiedLLMClient
from src.schemas import parse_structured_reply


class ConfigTests(unittest.TestCase):
    def test_loads_values_from_dotenv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text("GROQ_API_KEY=test-key-from-file\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                load_environment(env_file)
                self.assertEqual(os.environ["GROQ_API_KEY"], "test-key-from-file")


class ConversationTests(unittest.TestCase):
    def test_pins_active_system_and_keeps_turn_roles(self) -> None:
        conversation = ConversationManager("A concise tutor.")
        conversation.add_user_message("Explain a list.")
        conversation.add_assistant_message("A list stores ordered values.")
        conversation.set_system_instruction("Answer as a Python coach.")
        messages = conversation.get_trimmed_messages(max_turns=8)
        self.assertEqual(messages[0], {"role": "system", "content": "Answer as a Python coach."})
        self.assertEqual([item["role"] for item in messages[1:]], ["user", "assistant"])
        self.assertEqual(len(conversation.messages), 2)

    def test_sliding_window_retains_newest_turn_pairs(self) -> None:
        conversation = ConversationManager("System")
        for index in range(5):
            conversation.add_user_message(f"question {index}")
            conversation.add_assistant_message(f"answer {index}")
        trimmed = conversation.get_trimmed_messages(max_turns=2)
        self.assertEqual(
            [item["content"] for item in trimmed[1:]],
            ["question 3", "answer 3", "question 4", "answer 4"],
        )

    def test_context_budget_keeps_newest_complete_turns(self) -> None:
        conversation = ConversationManager("system")
        conversation.add_user_message("x" * 80)
        conversation.add_assistant_message("y" * 80)
        conversation.add_user_message("new")
        conversation.add_assistant_message("ok")
        trimmed = conversation.get_trimmed_messages(max_turns=4, max_context_tokens=4)
        self.assertEqual(trimmed[0]["role"], "system")
        self.assertEqual([item["content"] for item in trimmed[1:]], ["new", "ok"])


class StructuredReplyTests(unittest.TestCase):
    def test_parses_plain_and_fenced_json(self) -> None:
        payload = {
            "direct_answer": "Use a list.",
            "key_points": ["Ordered", "Mutable"],
            "confidence": "high",
            "follow_up_question": "Want an example?",
        }
        fence = chr(96) * 3
        for raw in (
            json.dumps(payload),
            fence + "json\n" + json.dumps(payload) + "\n" + fence,
        ):
            parsed = parse_structured_reply(raw)
            self.assertEqual(parsed.direct_answer, "Use a list.")
            self.assertEqual(parsed.confidence, "high")

    def test_rejects_missing_fields(self) -> None:
        with self.assertRaises(ValueError):
            parse_structured_reply('{"direct_answer":"incomplete"}')


class RetryTests(unittest.TestCase):
    def test_429_retries_and_honors_retry_after(self) -> None:
        class Response:
            headers = {"Retry-After": "3"}

        class RateLimitError(Exception):
            status_code = 429
            response = Response()

        sleeps: list[float] = []
        calls = {"count": 0}
        response = LLMResponse(
            content="done",
            structured_data=None,
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            latency_ms=5,
            model="openai/gpt-oss-20b",
            provider="groq",
        )

        def operation() -> LLMResponse:
            calls["count"] += 1
            if calls["count"] == 1:
                raise RateLimitError("too many requests")
            return response

        client = UnifiedLLMClient(
            provider="groq",
            api_key="test-key",
            sleep_fn=sleeps.append,
            random_fn=lambda: 0.0,
        )
        self.assertIs(client._with_retries(operation, response.model, "groq"), response)
        self.assertEqual(calls["count"], 2)
        self.assertEqual(sleeps, [3.0])

    def test_authentication_error_does_not_retry(self) -> None:
        class AuthError(Exception):
            status_code = 401

        client = UnifiedLLMClient(provider="groq", api_key="bad-key")
        with self.assertRaisesRegex(LLMServiceError, "rejected the API key"):
            client._with_retries(lambda: (_ for _ in ()).throw(AuthError()), "model", "groq")


class CostAndMockTests(unittest.TestCase):
    def test_session_budget_and_reference_cost(self) -> None:
        tracker = SessionCostTracker(max_session_tokens=100)
        turn = tracker.add_usage(40, 20, "groq", "openai/gpt-oss-20b")
        self.assertEqual(turn.total_tokens, 60)
        self.assertGreater(turn.estimated_cost_usd, 0)
        allowed, _ = tracker.check_budget(20, 20)
        self.assertTrue(allowed)
        allowed, warning = tracker.check_budget(21, 20)
        self.assertFalse(allowed)
        self.assertIn("exceed", warning)

    def test_mock_end_to_end_structured_turn(self) -> None:
        conversation = ConversationManager("You are helpful.")
        conversation.add_user_message("Explain API keys.")
        client = UnifiedLLMClient(provider="mock")
        result = client.generate(
            conversation.get_trimmed_messages(),
            model="mock-chat",
            structured_mode=True,
        )
        self.assertEqual(result.provider, "mock")
        self.assertIsNotNone(result.structured_data)
        self.assertIn("API keys", result.structured_data.direct_answer)
        conversation.add_assistant_message(result.content)
        self.assertEqual(conversation.messages[-1]["role"], "assistant")


if __name__ == "__main__":
    unittest.main()
