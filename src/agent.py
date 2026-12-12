"""Five-stage Nexus ReAct-style orchestrator for the Python SDK and CLI."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import get_model_info
from .llm_client import UnifiedLLMClient
from .prompts import CopilotResponse, PromptBuilder, parse_copilot_response
from .rag_engine import RAGEngine, RetrievedChunk
from .tools import ToolRegistry, build_tools


STAGES = (
    "UNDERSTAND_GOAL",
    "RAG_RETRIEVAL",
    "TOOL_EXECUTION",
    "OBSERVE_AND_VERIFY",
    "SYNTHESIZE_RESPONSE",
)


@dataclass
class TraceStep:
    step: int
    stage: str
    tool: str
    input_summary: str
    output_summary: str
    duration_ms: int


@dataclass
class AgentResult:
    answer: str
    structured_data: dict[str, Any] | None
    agent_trace: list[dict[str, Any]]
    retrieved_chunks: list[dict[str, Any]]
    tool_results: dict[str, Any]
    usage: dict[str, Any]
    latency_ms: int
    provider_used: str
    model_used: str


def _repo_from_query(query: str) -> tuple[str, str] | None:
    match = re.search(r"github\.com/([\w.-]+)/([\w.-]+)", query, re.I)
    if match is None and re.search(r"github|repository|\brepo\b", query, re.I):
        match = re.search(r"\b([\w.-]+)/([\w.-]+)\b", query)
    return (match.group(1), match.group(2).removesuffix(".git")) if match else None


class AgentOrchestrator:
    """Run retrieval, selected tools, grounding checks, and response synthesis."""

    def __init__(
        self,
        backend: str = "demo",
        client: UnifiedLLMClient | None = None,
        rag: RAGEngine | None = None,
        tools: ToolRegistry | None = None,
        load_samples: bool = True,
    ) -> None:
        if backend not in {"demo", "groq", "gemini"}:
            raise ValueError("backend must be demo, groq, or gemini")
        self.backend = backend
        self.client = client or UnifiedLLMClient(provider="mock" if backend == "demo" else backend)
        self.rag = rag or RAGEngine(use_embeddings=False)
        if load_samples and self.rag.chunk_count == 0:
            corpus = Path(__file__).resolve().parents[1] / "sample_knowledge"
            for path in sorted(corpus.glob("*")):
                if path.is_file():
                    self.rag.add_file(path)
        self.tools = tools or build_tools(self.rag)
        self.last_result: AgentResult | None = None

    def ingest_file(self, path: str | Path) -> int:
        return self.rag.add_file(path)

    def _trace(
        self,
        stage: str,
        tool: str,
        input_summary: str,
        output_summary: str,
        duration_ms: int,
    ) -> TraceStep:
        return TraceStep(len(self._trace_steps) + 1, stage, tool, input_summary, output_summary, duration_ms)

    @staticmethod
    def _demo_answer(query: str, chunks: list[RetrievedChunk], observations: dict[str, Any]) -> str:
        if "github" in observations:
            repo = observations["github"]
            readme = re.sub(r"[#*`\[\]]", "", repo.get("readme_excerpt", ""))
            summary = " ".join(readme.split())[:480]
            return (
                f"Repository snapshot for {repo.get('name')}: {repo.get('description') or 'No description'} "
                f"The primary language is {repo.get('language') or 'not specified'}, with "
                f"{repo.get('stars', 0)} stars and {repo.get('forks', 0)} forks. "
                + (f"README context: {summary}" if summary else "The README was not available for this request.")
                + "\n\nThis summary uses live public GitHub metadata and README text."
            )
        if "ats" in observations:
            result = observations["ats"]
            rewrites = "\n".join("- " + item["suggestion"] for item in result["rewrites"])
            return (
                f"Resume keyword coverage: {result['score']}%. Matched: "
                f"{', '.join(result['matched_keywords']) or 'none detected'}. "
                f"Consider adding these terms when they accurately describe your experience: "
                f"{', '.join(result['missing_keywords'][:10]) or 'no gaps detected'}.\n\n"
                f"Suggested bullets:\n{rewrites or 'Add bullet points to your resume to receive rewrite suggestions.'}\n\n"
                f"{result['note']}"
            )
        if "code" in observations:
            result = observations["code"]
            bugs = "\n".join("- " + item for item in result.get("boundary_bugs", [])) or "No common boundary issue was detected."
            return (
                f"Static Python review: estimated time complexity is {result['time_complexity']}; "
                f"space complexity is {result['space_complexity']}. Detected {result['loop_count']} "
                f"loop(s) and maximum nesting depth {result['max_loop_nesting']}.\n\n"
                f"Boundary review:\n{bugs}\n\n"
                "This is static analysis; confirm the assumptions and run the code against edge cases."
            )
        if chunks:
            evidence = "\n\n".join(f"{chunk.label} ({chunk.source}, similarity {chunk.score:.3f}): {chunk.text}" for chunk in chunks[:2])
            return f"Here is the most relevant context from the indexed knowledge base:\n\n{evidence}\n\nSimilarity ranks useful passages but does not prove they answer the question."
        return (
            f"I could not find enough indexed evidence to answer “{query[:160]}” confidently. "
            "Add a relevant document with /ingest <path>, then ask again."
        )

    def run(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
        custom_instructions: str = "",
        structured_mode: bool = False,
        max_steps: int = 5,
    ) -> AgentResult:
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        max_steps = max(1, min(5, int(max_steps)))
        trace: list[TraceStep] = []
        self._trace_steps = trace
        overall_start = time.perf_counter()

        started = time.perf_counter()
        trace.append(self._trace(STAGES[0], "", query[:180], f"Loaded {self.rag.chunk_count} knowledge chunks; backend={self.backend}.", round((time.perf_counter() - started) * 1000)))

        started = time.perf_counter()
        retrieved = self.rag.search(query, top_k=3)
        trace.append(self._trace(STAGES[1], "search_knowledge_base", query[:180], f"Retrieved {len(retrieved)} ranked passage(s).", round((time.perf_counter() - started) * 1000)))

        observations: dict[str, Any] = {}
        tool_names: list[str] = []
        tool_start = time.perf_counter()
        repo = _repo_from_query(query)
        wants_code = bool(re.search(r"complexity|big[- ]?o|analy[sz]e.*(?:code|python)|binary search|boundary bug|```python|\bdef\s+\w+\s*\(", query, re.I))
        wants_ats = bool(re.search(r"resume|ats|career bullet|job application", query, re.I))
        if repo and re.search(r"github|repository|\brepo\b", query, re.I) and len(tool_names) < max_steps:
            try:
                observations["github"] = self.tools.call("inspect_github_repo", owner=repo[0], repo=repo[1])
                tool_names.append("inspect_github_repo")
            except Exception as exc:
                observations["github_error"] = str(exc)
        if wants_ats and len(tool_names) < max_steps:
            corpus = "\n".join(
                chunk.text
                for chunk in self.rag.chunks
                if chunk.source not in {
                    "ats_resume_playbook.txt",
                    "genai_architecture_guide.md",
                    "algorithms_and_complexity.md",
                }
            )
            target = "Generative AI Intern LLM RAG Python machine learning"
            target_match = re.search(r"\bfor\s+(?:a\s+)?([^:.\n]+?)(?:\s+role\b)?(?:\s+and\b|[:.!?\n]|$)", query, re.I)
            if target_match:
                target = target_match.group(1)
            supplied_resume = re.search(r":\s*([\s\S]+)$", query)
            resume_text = (supplied_resume.group(1) if supplied_resume else "") + "\n" + corpus
            observations["ats"] = self.tools.call("evaluate_ats_resume", resume_text=resume_text, target_role=target)
            tool_names.append("evaluate_ats_resume")
        if wants_code and len(tool_names) < max_steps:
            code_match = re.search(r"```(?:python)?\s*([\s\S]*?)```", query, re.I)
            source = code_match.group(1) if code_match else query
            observations["code"] = self.tools.call("analyze_code_complexity", source=source)
            tool_names.append("analyze_code_complexity")
        tool_ms = round((time.perf_counter() - tool_start) * 1000)
        trace.append(self._trace(STAGES[2], ", ".join(tool_names) or "No specialist tool selected", query[:180], json.dumps(observations, ensure_ascii=False)[:500] or "No specialist tool matched.", tool_ms))

        started = time.perf_counter()
        grounded = [chunk for chunk in retrieved if chunk.score > 0.10]
        evidence = bool(grounded or observations.get("github") or observations.get("ats") or observations.get("code"))
        context = "\n\n".join(f"{chunk.label} · {chunk.source}\n{chunk.text}" for chunk in retrieved)
        observations_text = json.dumps(observations, ensure_ascii=False, default=str)
        trace.append(self._trace(STAGES[3], "grounding_check", f"{len(grounded)} passages; {len(tool_names)} tool(s)", "Evidence available for synthesis." if evidence else "Insufficient evidence; response will abstain.", round((time.perf_counter() - started) * 1000)))

        started = time.perf_counter()
        prompt = PromptBuilder.system_message(custom_instructions, context, observations_text, structured_mode)
        provider_used = "demo" if self.backend == "demo" else self.backend
        model_used = "nexus-demo" if self.backend == "demo" else ""
        prompt_tokens = 0
        completion_tokens = 0
        model_latency = 0
        structured_data: dict[str, Any] | None = None
        if self.backend == "demo":
            answer = self._demo_answer(query, grounded, observations)
            prompt_tokens = max(1, len(prompt + query) // 4)
            completion_tokens = max(1, len(answer) // 4)
        elif not evidence:
            answer = "I could not find enough evidence in the indexed documents or tool results to answer confidently. Ingest a relevant document or provide more context, then ask again."
            prompt_tokens = max(1, len(prompt + query) // 4)
            completion_tokens = max(1, len(answer) // 4)
        else:
            messages = [{"role": "system", "content": prompt}]
            messages.extend((history or [])[-8:])
            messages.append({"role": "user", "content": query})
            response = self.client.generate(messages, structured_mode=False)
            answer = response.content
            model_used = response.model
            provider_used = response.provider
            prompt_tokens = response.prompt_tokens
            completion_tokens = response.completion_tokens
            model_latency = response.latency_ms
            if structured_mode:
                try:
                    parsed = parse_copilot_response(answer)
                except ValueError:
                    parsed = CopilotResponse(
                        direct_answer=answer,
                        key_findings=[chunk.text[:200] for chunk in grounded[:3]],
                        citations=[chunk.label for chunk in grounded],
                        confidence="medium" if evidence else "low",
                        next_action="Review the evidence or add a relevant document.",
                    )
                structured_data = parsed.model_dump()
                answer = parsed.direct_answer
        if structured_mode and structured_data is None:
            structured_data = CopilotResponse(
                direct_answer=answer,
                key_findings=[chunk.text[:220] for chunk in grounded[:3]],
                citations=[chunk.label for chunk in grounded],
                confidence="medium" if evidence else "low",
                next_action="Review the cited sources and add context if needed." if evidence else "Ingest a relevant document and ask again.",
            ).model_dump()
        if not answer:
            answer = "I could not produce a grounded answer. Add a document or narrow the request."
        trace.append(self._trace(STAGES[4], "demo_grounded_synthesis" if self.backend == "demo" else "llm_synthesis", f"{provider_used}/{model_used}", answer[:360], max(model_latency, round((time.perf_counter() - started) * 1000))))
        cost_provider = provider_used if provider_used in {"groq", "gemini", "mock"} else "mock"
        cost_model = model_used if cost_provider != "mock" else "mock-chat"
        price = get_model_info(cost_provider, cost_model)
        estimated_cost = (
            prompt_tokens * float(price["input_usd_per_million"])
            + completion_tokens * float(price["output_usd_per_million"])
        ) / 1_000_000
        result = AgentResult(
            answer=answer,
            structured_data=structured_data,
            agent_trace=[asdict(item) for item in trace],
            retrieved_chunks=[{**asdict(chunk), "score": round(chunk.score, 4)} for chunk in retrieved],
            tool_results=observations,
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens, "estimated_cost_usd": estimated_cost},
            latency_ms=round((time.perf_counter() - overall_start) * 1000),
            provider_used=provider_used,
            model_used=model_used,
        )
        self.last_result = result
        return result
