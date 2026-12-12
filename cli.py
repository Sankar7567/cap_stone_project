"""Interactive terminal interface for the Nexus GenAI Copilot."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

from src.agent import AgentOrchestrator
from src.config import MODEL_CATALOG
from src.cost_tracker import SessionCostTracker
from src.llm_client import LLMServiceError, UnifiedLLMClient
from src.rag_engine import RAGEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nexus GenAI Copilot · Python SDK and CLI")
    parser.add_argument("--backend", choices=("demo", "groq", "gemini"), default="demo")
    parser.add_argument("--demo-once", action="store_true", help="Run one zero-key sample request, then exit.")
    parser.add_argument("--json", action="store_true", help="Start with structured response mode enabled.")
    parser.add_argument("--no-samples", action="store_true", help="Start with an empty local knowledge base.")
    parser.add_argument("--embeddings", action="store_true", help="Try Sentence Transformers and FAISS before using the hash fallback.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    provider = "mock" if args.backend == "demo" else args.backend
    client = UnifiedLLMClient(provider=provider)
    rag = RAGEngine(use_embeddings=args.embeddings)
    agent = AgentOrchestrator(
        backend=args.backend,
        client=client,
        rag=rag,
        load_samples=not args.no_samples,
    )
    tracker = SessionCostTracker(max_session_tokens=50_000)
    history: list[dict[str, str]] = []
    structured = args.json
    last_trace: list[dict[str, object]] = []
    print("\nNexus GenAI Copilot · Python CLI")
    print(f"Backend: {args.backend} · Indexed chunks: {agent.rag.chunk_count}")
    print("Commands: /ingest <path>, /trace, /json, /tools, /clear, /exit, /help\n")

    if args.demo_once:
        query = "What does the GenAI architecture guide say about retrieval context, orchestration, and credentials?"
        run_query(agent, tracker, history, query, structured, last_trace)
        return

    while True:
        try:
            value = input("You  > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return
        if not value:
            continue
        if value.startswith("/"):
            try:
                parts = shlex.split(value)
            except ValueError as exc:
                print(f"Could not parse command: {exc}\n")
                continue
            command = parts[0].lower()
            if command in {"/exit", "/quit"}:
                print("Goodbye.")
                return
            if command == "/help":
                print("Commands: /ingest <path>, /trace, /json, /tools, /clear, /exit, /help\n")
            elif command == "/ingest":
                if len(parts) < 2:
                    print("Usage: /ingest <path>\n")
                    continue
                path = Path(parts[1]).expanduser()
                try:
                    count = agent.ingest_file(path)
                    print(f"Indexed {count} chunk(s) from {path.name}. Total: {agent.rag.chunk_count}.\n")
                except (OSError, UnicodeError) as exc:
                    print(f"Could not ingest file: {exc}\n")
            elif command == "/trace":
                if not last_trace:
                    print("No run trace yet. Ask a question first.\n")
                else:
                    for step in last_trace:
                        print(f"{step['step']}. {step['stage']} · {step['tool'] or '—'} · {step['duration_ms']} ms")
                        print(f"   {step['output_summary']}\n")
            elif command == "/json":
                structured = not structured
                print(f"Structured response mode: {'ON' if structured else 'OFF'}\n")
            elif command == "/tools":
                for tool in agent.tools.schemas():
                    print(f"- {tool['name']}: {tool['description']}")
                print()
            elif command == "/clear":
                history.clear()
                tracker.turns.clear()
                last_trace = []
                print("Conversation and token ledger cleared. Indexed documents remain available.\n")
            else:
                print(f"Unknown command {command!r}. Use /help.\n")
            continue
        run_query(agent, tracker, history, value, structured, last_trace)


def run_query(
    agent: AgentOrchestrator,
    tracker: SessionCostTracker,
    history: list[dict[str, str]],
    query: str,
    structured: bool,
    last_trace: list[dict[str, object]],
) -> None:
    allowed, status = tracker.check_budget(estimated_prompt_tokens=max(1, len(query) // 4), max_output_tokens=900)
    if not allowed:
        print(f"Budget: {status} Use /clear to reset the ledger.\n")
        return
    try:
        result = agent.run(query, history=history, structured_mode=structured)
    except (LLMServiceError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}\n")
        return
    last_trace[:] = result.agent_trace
    history.extend([{"role": "user", "content": query}, {"role": "assistant", "content": result.answer}])
    tracker.add_usage(result.usage["prompt_tokens"], result.usage["completion_tokens"], result.provider_used if result.provider_used in {"groq", "gemini", "mock"} else "mock", result.model_used or "mock-chat")
    print("\nNexus:")
    if result.structured_data:
        print(json.dumps(result.structured_data, indent=2, ensure_ascii=False))
    else:
        print(result.answer)
    print(f"\n[{result.provider_used}/{result.model_used} · {result.latency_ms} ms · {result.usage['total_tokens']} tokens]")
    print(f"Budget: {status}\n")


if __name__ == "__main__":
    main()
