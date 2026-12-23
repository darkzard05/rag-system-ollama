"""App entry points must allow the torch and faiss-cpu OpenMP runtimes to coexist.

faiss-cpu ships ``libomp140`` (LLVM OpenMP) and torch ships ``libiomp5md``
(Intel OpenMP). When both runtimes initialize in one process the second one
aborts with ``OMP: Error #15``. Measured: after a fresh build (torch is
imported by chunking batch-size detection, ``_warmup_faiss_import``, and the
heavy-import warmup in main), the first faiss ``Index.search`` killed the
Streamlit/FastAPI process (exit 3, 2/2 repros; forced-torch server died 1.39s
after the first query submit). CI already sets ``KMP_DUPLICATE_LIB_OK=TRUE``
for test/bench runs (``.github/workflows/ci.yml``,
``scripts/maintenance/ci_parity.py``; decisions.tsv 2026-11-26). Both app
entry points must set the same guard BEFORE their first heavy import, or a
fresh build followed by the first query takes the whole server down.
"""

from __future__ import annotations

import ast
import pathlib
import textwrap

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"
_ENTRY_POINTS = [
    _SRC_ROOT / "main.py",
    _SRC_ROOT / "api" / "api_server.py",
]
# Modules whose import (directly or transitively) can initialize an OpenMP
# runtime or pull in the app's model stack. The guard must precede all of
# them. Light stdlib and warning-filter imports may precede it.
_HEAVY_ROOTS = {
    "streamlit",
    "fastapi",
    "torch",
    "faiss",
    "onnxruntime",
    "flashrank",
    "common",
    "core",
    "api",
    "security",
    "services",
    "cache",
    "infra",
}


def _root_name(node: ast.Import | ast.ImportFrom) -> str | None:
    if isinstance(node, ast.Import):
        return node.names[0].name.split(".")[0] if node.names else None
    if node.module is None:
        return None
    return node.module.split(".")[0]


def _is_guard_call(node: ast.AST) -> bool:
    """``os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")``."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if not (isinstance(func, ast.Attribute) and func.attr == "setdefault"):
        return False
    if not (isinstance(func.value, ast.Attribute) and func.value.attr == "environ"):
        return False
    return (
        len(node.args) == 2
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "KMP_DUPLICATE_LIB_OK"
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "TRUE"
    )


def _guard_violations(source: str) -> list[str]:
    """Return one message per entry-point hazard: heavy import before the guard."""
    tree = ast.parse(source)
    guard_line: int | None = None
    heavy_line: int | None = None
    heavy_name: str | None = None
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            root = _root_name(node)
            if root in _HEAVY_ROOTS and heavy_line is None:
                heavy_line, heavy_name = node.lineno, root
        for sub in ast.walk(node):
            if guard_line is None and _is_guard_call(sub):
                guard_line = sub.lineno
    problems: list[str] = []
    if guard_line is None:
        problems.append("no KMP_DUPLICATE_LIB_OK guard found")
    elif heavy_line is not None and heavy_line < guard_line:
        problems.append(
            f"heavy import '{heavy_name}' at line {heavy_line} "
            f"precedes the guard at line {guard_line}"
        )
    return problems


def test_entry_points_guard_omp_before_heavy_imports() -> None:
    problems: list[str] = []
    for path in _ENTRY_POINTS:
        rel = path.relative_to(_SRC_ROOT)
        for problem in _guard_violations(path.read_text(encoding="utf-8")):
            problems.append(f"{rel}: {problem}")
    assert not problems, (
        "Entry points must set os.environ.setdefault('KMP_DUPLICATE_LIB_OK', "
        "'TRUE') before importing streamlit/fastapi/torch/faiss or any "
        "project package — the dual OpenMP runtimes abort the process with "
        f"OMP Error #15 on the first faiss search after torch init ({problems})"
    )


def test_gate_rejects_the_pre_fix_shapes() -> None:
    """The pre-fix shapes must fail the detector: no guard at all, and a
    guard placed after the heavy imports it is meant to protect."""
    unguarded = textwrap.dedent(
        """
        import streamlit as st
        from common.config import DEFAULT_OLLAMA_MODEL
        """
    )
    guard_too_late = textwrap.dedent(
        """
        import os
        import faiss
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        from core.rag_core import RAGSystem
        """
    )
    assert _guard_violations(unguarded)
    assert _guard_violations(guard_too_late)


def test_guard_before_heavy_imports_passes() -> None:
    guarded = textwrap.dedent(
        """
        import os

        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

        import faiss
        from core.rag_core import RAGSystem
        """
    )
    assert _guard_violations(guarded) == []
