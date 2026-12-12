"""Interactive terminal chat client for AI Chat Studio."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

from src.config import MODEL_CATALOG
from src.conversation import ConversationManager, estimate_tokens
from src.cost_tracker import SessionCostTracker
from src.llm_client import LLMServiceError, UnifiedLLMClient

DEFAULT_SYSTEM = (
    "You are a helpful, clear assistant. Give accurate answers and explain "
    "your reasoning when useful."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Chat Studio terminal chat")
    parser.add_argument(
        "--provider",
        choices=("groq", "gemini", "mock"),
        default="mock",
        help="LLM provider. With no API key, Groq/Gemini fall back to mock mode.",
    )
    parser.add_argument("--model", help="Model ID from the provider catalog.")
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--history-window", type=int, default=8)
    parser.add_argument("--json", action="store_true", help="Start in structured JSON mode.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    provider = args.provider
    default_model = next(iter(MODEL_CATALOG[provider]))
    model = args.model or default_model
    if model not in MODEL_CATALOG[provider]:
        available = ", ".join(MODEL_CATALOG[provider])
        raise SystemExit(f"Unknown {provider} model {model!r}. Available: {available}")

    conversation = ConversationManager(DEFAULT_SYSTEM)
    tracker = SessionCostTracker(max_session_tokens=50_000)
    client = UnifiedLLMClient(provider=provider)
    structured_mode = args.json

    print("\nAI Chat Studio — Python CLI")
    print(f"Provider: {provider} · Model: {model}")
    print("Commands: /system [instruction], /json, /stats, /export [path], /clear, /help, /quit")
    if provider != "mock":
        print("Without a matching API key in .env, replies use the offline mock provider.")
    print()

    while True:
        try:
            user_input = input("You  > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return
        if not user_input:
            continue

        if user_input.startswith("/"):
            command = user_input.split(maxsplit=1)[0].lower()
            if command == "/json":
                structured_mode = not structured_mode
                print(f"Structured JSON mode: {'ON' if structured_mode else 'OFF'}\n")
                continue
            if not handle_command(user_input, conversation, tracker):
                return
            continue

        prompt_messages = conversation.get_trimmed_messages(
            max_turns=args.history_window
        )
        estimated_prompt = sum(
            estimate_tokens(item["content"]) for item in prompt_messages
        ) + estimate_tokens(user_input)
        allowed, budget_message = tracker.check_budget(
            estimated_prompt_tokens=estimated_prompt,
            max_output_tokens=args.max_tokens,
        )
        if not allowed:
            print(f"Budget: {budget_message} Use /clear to start a new session.\n")
            continue

        conversation.add_user_message(user_input)
        request_messages = conversation.get_trimmed_messages(
            max_turns=args.history_window
        )
        try:
            response = client.generate(
                request_messages,
                model=model,
                temperature=max(0.0, min(1.2, args.temperature)),
                top_p=max(0.1, min(1.0, args.top_p)),
                max_tokens=max(128, min(2048, args.max_tokens)),
                structured_mode=structured_mode,
            )
        except LLMServiceError as exc:
            print(f"Error: {exc}\n")
            continue
        conversation.add_assistant_message(response.content)
        tracker.add_usage(
            response.prompt_tokens,
            response.completion_tokens,
            response.provider,
            response.model,
        )
        print("\nAssistant:")
        if response.structured_data:
            print(json.dumps(response.structured_data.model_dump(), indent=2))
        else:
            print(response.content)
        print(
            f"\n[{response.provider}/{response.model} · {response.latency_ms} ms · "
            f"{response.prompt_tokens} in / {response.completion_tokens} out]"
        )
        print(f"Budget: {budget_message}\n")


def handle_command(
    command_line: str,
    conversation: ConversationManager,
    tracker: SessionCostTracker,
) -> bool:
    leading = command_line.strip()
    head, _, tail = leading.partition(" ")
    if head.lower() == "/system":
        value = tail.strip()
        if value:
            conversation.set_system_instruction(value)
            print("System instructions updated for the next request.\n")
        else:
            print("Current system instructions:")
            print(conversation.system_instruction + "\n")
        return True
    try:
        parts = shlex.split(command_line)
    except ValueError as exc:
        print(f"Could not parse command: {exc}")
        return True
    command = parts[0].lower()

    if command in {"/quit", "/exit"}:
        print("Goodbye.")
        return False
    if command == "/help":
        print("Commands: /system [instruction], /json, /stats, /export [path], /clear, /help, /quit\n")
    elif command == "/stats":
        cost_display = "$" + f"{tracker.estimated_cost_usd:.6f}"
        print(
            f"Prompt tokens: {tracker.prompt_tokens:,}\n"
            f"Completion tokens: {tracker.completion_tokens:,}\n"
            f"Total tokens: {tracker.total_tokens:,}\n"
            f"Estimated reference cost: {cost_display}\n"
            f"Remaining session budget: {tracker.remaining_tokens:,}\n"
        )
    elif command == "/export":
        path = Path(parts[1]) if len(parts) > 1 else Path("ai-chat-studio-transcript.md")
        path.write_text(conversation.export_markdown(), encoding="utf-8")
        print(f"Transcript exported to {path.resolve()}\n")
    elif command == "/clear":
        conversation.clear()
        tracker.turns.clear()
        print("Conversation and session token ledger cleared.\n")
    else:
        print(f"Unknown command {command!r}. Use /help to see the command list.\n")
    return True


if __name__ == "__main__":
    main()
