"""Typed specialist tools for retrieval, GitHub, ATS review, and Python analysis."""

from __future__ import annotations

import ast
import inspect
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .rag_engine import RAGEngine


@dataclass
class RegisteredTool:
    name: str
    description: str
    function: Callable[..., Any]
    schema: dict[str, Any]


def _json_type(annotation: Any) -> str:
    return {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}.get(annotation, "string")


class ToolRegistry:
    """Registry with a compact JSON schema for each callable tool."""

    def __init__(self) -> None:
        self.tools: dict[str, RegisteredTool] = {}

    def register(self, name: str, description: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(function: Callable[..., Any]) -> Callable[..., Any]:
            hints = get_type_hints(function)
            signature = inspect.signature(function)
            properties = {
                parameter: {"type": _json_type(hints.get(parameter, str))}
                for parameter in signature.parameters
            }
            required = [
                parameter
                for parameter, value in signature.parameters.items()
                if value.default is inspect.Parameter.empty
            ]
            schema = {
                "name": name,
                "description": description,
                "parameters": {"type": "object", "properties": properties, "required": required},
            }
            self.tools[name] = RegisteredTool(name, description, function, schema)
            return function

        return decorator

    def call(self, name: str, **arguments: Any) -> Any:
        if name not in self.tools:
            raise KeyError(f"Unknown tool: {name}")
        return self.tools[name].function(**arguments)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema for tool in self.tools.values()]

    def names(self) -> list[str]:
        return list(self.tools)


def build_tools(rag: RAGEngine | None = None, github_timeout: float = 6.0) -> ToolRegistry:
    registry = ToolRegistry()

    @registry.register("search_knowledge_base", "Retrieve relevant passages from the indexed study and user documents.")
    def search_knowledge_base(query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if rag is None:
            return []
        return [chunk.__dict__ for chunk in rag.search(query, top_k=top_k)]

    @registry.register("inspect_github_repo", "Read public GitHub repository metadata and README context.")
    def inspect_github_repo(owner: str, repo: str) -> dict[str, Any]:
        url = f"https://api.github.com/repos/{owner}/{repo}"
        request = Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "Nexus-GenAI-Copilot"})
        try:
            with urlopen(request, timeout=github_timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"GitHub repository lookup failed: {exc}") from exc
        readme = ""
        readme_url = f"https://api.github.com/repos/{owner}/{repo}/readme"
        readme_req = Request(readme_url, headers={"Accept": "application/vnd.github.raw+json", "User-Agent": "Nexus-GenAI-Copilot"})
        try:
            with urlopen(readme_req, timeout=github_timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
                if raw.lstrip().startswith("{"):
                    payload = json.loads(raw)
                    import base64

                    readme = base64.b64decode(payload.get("content", "")).decode("utf-8", errors="replace")
                else:
                    readme = raw
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
            readme = ""
        return {
            "name": data.get("full_name"),
            "description": data.get("description"),
            "stars": data.get("stargazers_count", 0),
            "forks": data.get("forks_count", 0),
            "language": data.get("language"),
            "updated": data.get("updated_at"),
            "url": data.get("html_url"),
            "readme_excerpt": readme[:5000],
        }

    @registry.register("evaluate_ats_resume", "Compare resume terms with a role and propose accurate action-technology-impact bullets.")
    def evaluate_ats_resume(resume_text: str, target_role: str) -> dict[str, Any]:
        role_words = list(dict.fromkeys(word.lower() for word in re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{2,}", target_role)))[:30]
        lower = resume_text.lower()
        matched = [word for word in role_words if word in lower]
        missing = [word for word in role_words if word not in lower]
        bullets = [line.strip(" -•\t") for line in resume_text.splitlines() if line.strip().startswith(("-", "•"))][:6]
        rewrites = []
        for bullet in bullets:
            has_verb = bool(re.match(r"(?i)^(built|created|developed|designed|implemented|improved|automated|optimized|led|analyzed)\b", bullet))
            suggestion = bullet if has_verb else f"Developed {bullet[:1].lower() + bullet[1:]}"
            if not re.search(r"\b\d+(?:\.\d+)?%?\b", suggestion):
                suggestion += " — add a verified impact metric if available"
            rewrites.append({"original": bullet, "suggestion": suggestion})
        return {
            "score": round(100 * len(matched) / len(role_words)) if role_words else 0,
            "matched_keywords": matched,
            "missing_keywords": missing,
            "rewrites": rewrites,
            "note": "This keyword coverage is an editing aid, not an ATS or hiring prediction.",
        }

    @registry.register("analyze_code_complexity", "Statically inspect Python loop nesting, recursion, containers, and boundary risks.")
    def analyze_code_complexity(source: str) -> dict[str, Any]:
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            return {"error": f"Python syntax error on line {exc.lineno}: {exc.msg}"}

        class ComplexityVisitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.depth = 0
                self.max_depth = 0
                self.loop_count = 0
                self.function_names: set[str] = set()
                self.calls: set[str] = set()
                self.containers: set[str] = set()

            def visit_For(self, node: ast.For) -> None:
                self._visit_loop(node)

            def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
                self._visit_loop(node)

            def visit_While(self, node: ast.While) -> None:
                self._visit_loop(node)

            def _visit_loop(self, node: ast.AST) -> None:
                self.depth += 1
                self.loop_count += 1
                self.max_depth = max(self.max_depth, self.depth)
                for child in ast.iter_child_nodes(node):
                    self.visit(child)
                self.depth -= 1

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self.function_names.add(node.name)
                self.generic_visit(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self.function_names.add(node.name)
                self.generic_visit(node)

            def visit_Call(self, node: ast.Call) -> None:
                if isinstance(node.func, ast.Name):
                    self.calls.add(node.func.id)
                self.generic_visit(node)

            def visit_List(self, node: ast.List) -> None:
                self.containers.add("list")
                self.generic_visit(node)

            def visit_Dict(self, node: ast.Dict) -> None:
                self.containers.add("dict")
                self.generic_visit(node)

            def visit_Set(self, node: ast.Set) -> None:
                self.containers.add("set")
                self.generic_visit(node)

            def visit_Tuple(self, node: ast.Tuple) -> None:
                self.containers.add("tuple")
                self.generic_visit(node)

        visitor = ComplexityVisitor()
        visitor.visit(tree)
        recursive = sorted(visitor.function_names & visitor.calls)
        source_lower = source.lower()
        if recursive:
            time = "O(log n)" if re.search(r"//\s*2|/\s*2", source) else "O(2^n) worst-case recursion (inspect recurrence)"
        elif re.search(r"while\s+left\s*<=?\s*right", source_lower) and re.search(r"mid\s*=\s*\([^\n]+\)\s*//\s*2", source_lower):
            time = "O(log n) when each iteration halves the search interval"
        elif visitor.max_depth >= 2:
            time = f"O(n^{visitor.max_depth}) in the worst case from nested loops"
        elif re.search(r"sorted\s*\(|\.sort\s*\(", source):
            time = "O(n log n), dominated by sorting"
        elif visitor.max_depth == 1:
            time = "O(n) per full loop pass"
        elif re.search(r"while\s+\w+\s*(?:<=?|>=?)\s*\w+", source):
            time = "O(log n) if the loop shrinks the search interval; verify the invariant"
        else:
            time = "O(1) to O(n), depending on called operations"
        bugs: list[str] = []
        if re.search(r"left\s*=\s*mid\s*(?:\n|$)", source) and "binary" in source_lower:
            bugs.append("Binary search may not make progress: update the inclusive lower bound to mid + 1.")
        if re.search(r"\b(?:mid|index|i)\s*=\s*len\([^)]*\)", source):
            bugs.append("Check sequence bounds: Python indexing ends at len(sequence) - 1.")
        if "while left < right" in source_lower and "right = mid" in source_lower and "left = mid + 1" not in source_lower:
            bugs.append("Check the interval invariant and endpoint updates to avoid an infinite loop or skipped item.")
        if re.search(r"\[[^\]]+\]", source) and re.search(r"range\(\s*len\([^)]*\)\s*\+\s*1", source):
            bugs.append("Loop may access one position beyond the end of a sequence.")
        return {
            "time_complexity": time,
            "space_complexity": "O(recursion depth)" if recursive else ("O(n) auxiliary containers" if visitor.containers else "O(1) auxiliary space"),
            "loop_count": visitor.loop_count,
            "max_loop_nesting": visitor.max_depth,
            "recursive_functions": recursive,
            "data_structures": sorted(visitor.containers),
            "boundary_bugs": bugs,
            "method": "Python AST static analysis; complexity depends on input and data structure assumptions.",
        }

    return registry
