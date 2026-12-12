from __future__ import annotations

import json
import importlib.util
import math
import unittest
from unittest.mock import Mock, patch

from src.agent import AgentOrchestrator
from src.llm_client import LLMResponse, UnifiedLLMClient
from src.prompts import CopilotResponse, parse_copilot_response
from src.rag_engine import RAGEngine, chunk_text
from src.tools import build_tools


class RAGTests(unittest.TestCase):
    def test_chunking_splits_and_overlaps_text(self) -> None:
        text = ("retrieval grounded context. " * 100).strip()
        chunks = chunk_text(text, max_chars=160, overlap=30)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(chunk) <= 161 for chunk in chunks))
        self.assertTrue(any(chunks[index][-15:] in chunks[index + 1] for index in range(len(chunks) - 1)))

    def test_hash_vectors_are_l2_normalized_and_search_returns_sources(self) -> None:
        engine = RAGEngine(use_embeddings=False)
        engine.add_text("RAG retrieval uses relevant context and source citations.", "rag-notes")
        engine.add_text("Binary search halves a sorted interval.", "algorithms")
        self.assertEqual(engine.chunk_count, 2)
        for vector in engine.vectors:
            self.assertAlmostEqual(math.sqrt(sum(value * value for value in vector)), 1.0, places=6)
        result = engine.search("RAG retrieval context", top_k=1)
        self.assertEqual(result[0].source, "rag-notes")
        self.assertEqual(result[0].label, "[Source 1]")

    @unittest.skipUnless(importlib.util.find_spec("faiss") and importlib.util.find_spec("numpy"), "FAISS is an optional local dependency")
    def test_faiss_inner_product_index_retrieves_normalized_vectors(self) -> None:
        engine = RAGEngine(use_embeddings=False)
        engine.add_text("RAG retrieval uses grounded context and citations.", "rag")
        engine.add_text("Binary search works on sorted arrays.", "algorithms")
        self.assertIsNotNone(engine._index)
        self.assertIn("+faiss", engine.embedding_backend)
        self.assertEqual(engine.search("RAG context", top_k=1)[0].source, "rag")


class ToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tools = build_tools(RAGEngine(use_embeddings=False))

    def test_tool_schemas_are_generated_from_signatures(self) -> None:
        schemas = {item["name"]: item for item in self.tools.schemas()}
        self.assertIn("inspect_github_repo", schemas)
        self.assertEqual(schemas["search_knowledge_base"]["parameters"]["required"], ["query"])
        self.assertEqual(schemas["evaluate_ats_resume"]["parameters"]["properties"]["target_role"]["type"], "string")

    @patch("src.tools.urlopen")
    def test_github_tool_returns_metadata_and_readme(self, mocked_urlopen: Mock) -> None:
        metadata = {
            "full_name": "sample/project",
            "description": "A sample project",
            "stargazers_count": 12,
            "forks_count": 3,
            "language": "Python",
            "updated_at": "2026-01-01T00:00:00Z",
            "html_url": "https://github.com/sample/project",
        }
        first = Mock()
        first.__enter__ = Mock(return_value=first)
        first.__exit__ = Mock(return_value=False)
        first.read.return_value = json.dumps(metadata).encode()
        second = Mock()
        second.__enter__ = Mock(return_value=second)
        second.__exit__ = Mock(return_value=False)
        second.read.return_value = b"# Project design\nA small RAG assistant."
        mocked_urlopen.side_effect = [first, second]
        result = self.tools.call("inspect_github_repo", owner="sample", repo="project")
        self.assertEqual(result["stars"], 12)
        self.assertIn("RAG assistant", result["readme_excerpt"])

    def test_ats_review_matches_keywords_and_suggests_impact(self) -> None:
        result = self.tools.call(
            "evaluate_ats_resume",
            resume_text="- Built a Python RAG chatbot\n- Helped users find documents",
            target_role="Python RAG machine learning intern",
        )
        self.assertGreater(result["score"], 0)
        self.assertIn("python", result["matched_keywords"])
        self.assertTrue(result["rewrites"])
        self.assertIn("verified impact metric", result["rewrites"][0]["suggestion"])

    def test_python_ast_tool_flags_binary_search_boundary(self) -> None:
        source = """
def binary_search(values, target):
    left, right = 0, len(values) - 1
    while left <= right:
        mid = (left + right) // 2
        if values[mid] == target:
            return mid
        if values[mid] < target:
            left = mid
        else:
            right = mid - 1
    return -1
"""
        result = self.tools.call("analyze_code_complexity", source=source)
        self.assertIn("O(log n)", result["time_complexity"])
        self.assertEqual(result["max_loop_nesting"], 1)
        self.assertTrue(any("mid + 1" in bug for bug in result["boundary_bugs"]))


class PromptAndAgentTests(unittest.TestCase):
    def test_structured_response_uses_pydantic_schema(self) -> None:
        raw = json.dumps(
            {
                "direct_answer": "Use retrieved context.",
                "key_findings": ["The passage is relevant."],
                "citations": ["[Source 1]"],
                "confidence": "high",
                "next_action": "Review the source.",
            }
        )
        result = parse_copilot_response(raw)
        self.assertIsInstance(result, CopilotResponse)
        self.assertEqual(result.confidence, "high")
        with self.assertRaises(ValueError):
            parse_copilot_response('{"direct_answer":"missing fields"}')

    def test_five_stage_agent_runs_grounded_structured_demo(self) -> None:
        rag = RAGEngine(use_embeddings=False)
        rag.add_text(
            "RAG retrieves relevant document chunks, adds those passages to a prompt, "
            "and cites evidence to help reduce unsupported answers.",
            "rag-notes.md",
        )
        agent = AgentOrchestrator(backend="demo", rag=rag, load_samples=False)
        result = agent.run("How does RAG retrieve grounded context?", structured_mode=True)
        self.assertEqual([step["stage"] for step in result.agent_trace], [
            "UNDERSTAND_GOAL",
            "RAG_RETRIEVAL",
            "TOOL_EXECUTION",
            "OBSERVE_AND_VERIFY",
            "SYNTHESIZE_RESPONSE",
        ])
        self.assertEqual(result.structured_data["citations"], ["[Source 1]"])
        self.assertIn("[Source 1]", result.answer)

    def test_demo_abstains_without_evidence(self) -> None:
        agent = AgentOrchestrator(backend="demo", rag=RAGEngine(use_embeddings=False), load_samples=False)
        result = agent.run("What happened in a private meeting yesterday?", structured_mode=True)
        self.assertIn("could not find enough", result.answer.lower())
        self.assertEqual(result.structured_data["confidence"], "low")
        self.assertEqual(result.structured_data["citations"], [])

    def test_provider_retry_uses_exponential_backoff(self) -> None:
        client = UnifiedLLMClient(provider="groq", api_key="test", max_retries=3, random_fn=lambda: 0)
        waits: list[float] = []
        client.sleep_fn = waits.append
        calls = {"value": 0}
        result = LLMResponse(
            content="ok",
            structured_data=None,
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            latency_ms=1,
            model="openai/gpt-oss-20b",
            provider="groq",
        )

        class TemporaryError(Exception):
            status_code = 503

        def operation() -> LLMResponse:
            calls["value"] += 1
            if calls["value"] < 3:
                raise TemporaryError("temporarily unavailable")
            return result

        self.assertIs(client._with_retries(operation, result.model, "groq"), result)
        self.assertEqual(waits, [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
