"""Cold-start import isolation regressions (P0/P1)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_core_session_import_does_not_load_rag_stack() -> None:
    """Importing core.session must not pull LangGraph, langchain_ollama, or
    transformers onto the first-paint path; graph_builder stays lazy."""
    code = """
import sys
sys.path.insert(0, "src")
import core.session
for prefix in ("langgraph", "langchain_ollama", "transformers"):
    loaded = [m for m in sys.modules if m == prefix or m.startswith(prefix + ".")]
    assert not loaded, loaded
from core import graph_builder
assert hasattr(graph_builder, "build_graph")
"""
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


def test_main_module_level_does_not_load_transformers() -> None:
    source = (_PROJECT_ROOT / "src" / "main.py").read_text(encoding="utf-8")
    module_level = source.split("def main() -> None:", 1)[0]
    assert "silence_transformers_auto_docstring" not in module_level


def test_huggingface_loader_silences_before_transformers_import() -> None:
    """The silencer must be a sequential statement in the SAME block before
    the HF import.

    The old textual index check passed when the silencer sat in an earlier
    dead branch anywhere in the file — position in text, not position on
    the execution path. AST block-order pins the real contract (f870859).
    """
    import ast

    source = (_PROJECT_ROOT / "src" / "core" / "model_loader.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)

    def _is_silencer(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "silence_transformers_auto_docstring"
        )

    def _is_hf_import(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.ImportFrom)
            and node.module == "langchain_huggingface"
            and any(alias.name == "HuggingFaceEmbeddings" for alias in node.names)
        )

    found = False
    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            block = getattr(node, field, None)
            if not isinstance(block, list):
                continue
            stmts = [s for s in block if isinstance(s, ast.stmt)]
            hf_idx = next((i for i, s in enumerate(stmts) if _is_hf_import(s)), None)
            if hf_idx is None:
                continue
            found = True
            silencer_idx = next(
                (i for i, s in enumerate(stmts) if _is_silencer(s)), None
            )
            assert silencer_idx is not None, (
                "silence_transformers_auto_docstring() must be a sequential "
                "statement in the same block before the langchain_huggingface "
                "import (not a dead branch earlier in the file)"
            )
            assert silencer_idx < hf_idx, (
                "silence_transformers_auto_docstring() must run before the "
                "langchain_huggingface import in the same block"
            )
    assert found, "langchain_huggingface import site not found in model_loader.py"


def test_sidebar_import_does_not_load_model_loader() -> None:
    """Importing sidebar (P2) must not pull core.model_loader onto first paint."""
    code = """
import sys
sys.path.insert(0, "src")
import ui.components.sidebar
assert "core.model_loader" not in sys.modules
"""
    result = _run_python(code)
    assert result.returncode == 0, result.stderr
