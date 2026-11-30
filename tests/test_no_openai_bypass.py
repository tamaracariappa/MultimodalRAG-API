"""No bypass (PLAN.md Slice 2): only app/rag/openai_client.py imports openai, and every public
AIClient method (and _call) requires a keyword-only UsageContext."""

import ast
import inspect
from pathlib import Path

from app.rag.openai_client import AIClient

ROOT = Path(__file__).resolve().parents[1]


def imports_openai(path: Path) -> bool:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module or ""]
        else:
            continue
        if any(name == "openai" or name.startswith("openai.") for name in names):
            return True
    return False


def test_only_the_client_module_imports_openai():
    sources = [path for folder in ("app", "evals") for path in (ROOT / folder).rglob("*.py")]
    importers = {path.relative_to(ROOT).as_posix() for path in sources if imports_openai(path)}
    assert importers == {"app/rag/openai_client.py"}


def test_every_ai_call_requires_a_keyword_only_ctx():
    methods = {
        name: method
        for name, method in inspect.getmembers(AIClient, inspect.isfunction)
        if not name.startswith("_") or name == "_call"
    }
    assert set(methods) == {
        "embed",
        "summarize_figure",
        "ocr_page",
        "grade_parents",
        "rewrite_query",
        "generate_answer",
        "_call",
    }
    for name, method in methods.items():
        ctx = inspect.signature(method).parameters["ctx"]
        assert ctx.kind is inspect.Parameter.KEYWORD_ONLY, name
        assert ctx.default is inspect.Parameter.empty, name
