"""Keep heavy UI/model stacks off the measured cold-import path.

The same cold-start regression was fixed at three separate sites:

- ``9cef84d``: ``core._loaders`` imported ``langchain_ollama`` at module load,
  so the settings-dialog rerun paid ~2.9s before the model selector rendered;
  the Ollama embedding subclass was built lazily on first access instead.
- ``1d39d47``: ``core._loaders`` still imported ``langchain_core.embeddings``
  at module load (~0.6s through runnables); the payload-capped wrapper was
  moved into a lazy builder.
- ``549a5e1``: ``ModelPool.check_vram_pressure`` imported ``torch`` (~4.8s)
  on every models-pool miss before any allocator existed; it now checks
  ``"torch" in sys.modules`` before importing and falls through to the
  torch-free host-RAM path when torch is absent.

The measured import probe lives in ``test_initial_render_perf.py``; this gate
rejects any new top-level heavy import in the cold-path modules and any torch
import in ``check_vram_pressure`` that bypasses the sys.modules guard. It
proof-flags the real pre-fix revisions ``9cef84d^``, ``1d39d47^``, and
``549a5e1^`` and runs locally and in CI through ``pytest tests/unit``.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _ROOT / "src"
_COLD_PATH_MODULES = (
    "core/_loaders.py",
    "core/resource_manager.py",
    "core/model_identity.py",
    "common/config.py",
)
_HEAVY_ROOTS = {
    "torch",
    "transformers",
    "sentence_transformers",
    "langchain_ollama",
    "langchain_core",
    "flashrank",
    "fitz",
    "pymupdf",
    "faiss",
    "streamlit",
    "ollama",
    "onnxruntime",
}


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def _is_type_checking_test(test: ast.AST) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _collect_runtime_imports(stmts: list[ast.stmt]) -> list[tuple[int, str]]:
    """Imports executed at module import time (skip TYPE_CHECKING and defs)."""
    found: list[tuple[int, str]] = []
    for stmt in stmts:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                found.append((stmt.lineno, alias.name))
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.module:
                found.append((stmt.lineno, stmt.module))
        elif isinstance(stmt, ast.If):
            if _is_type_checking_test(stmt.test):
                found.extend(_collect_runtime_imports(stmt.orelse))
            else:
                found.extend(_collect_runtime_imports(stmt.body))
                found.extend(_collect_runtime_imports(stmt.orelse))
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            found.extend(_collect_runtime_imports(stmt.body))
            for handler in stmt.handlers:
                found.extend(_collect_runtime_imports(handler.body))
            found.extend(_collect_runtime_imports(stmt.orelse))
            found.extend(_collect_runtime_imports(stmt.finalbody))
        elif isinstance(stmt, (ast.With, ast.AsyncWith, ast.ClassDef)):
            found.extend(_collect_runtime_imports(stmt.body))
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            found.extend(_collect_runtime_imports(stmt.body))
            found.extend(_collect_runtime_imports(stmt.orelse))
    return found


def _cold_import_violations(source: str) -> list[str]:
    tree = ast.parse(source)
    problems: list[str] = []
    for lineno, module in _collect_runtime_imports(tree.body):
        root = module.split(".")[0]
        if root in _HEAVY_ROOTS:
            problems.append(
                f"line {lineno}: top-level runtime import of heavy module "
                f"{module!r}; move it inside the lazy builder/loader that needs it"
            )
    return problems


def _parents(fn: ast.AST) -> dict[ast.AST, ast.AST]:
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(fn):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def _is_torch_modules_guard(test: ast.AST) -> bool:
    for node in ast.walk(test):
        if not isinstance(node, ast.Compare):
            continue
        if not any(isinstance(op, ast.In) for op in node.ops):
            continue
        if not (isinstance(node.left, ast.Constant) and node.left.value == "torch"):
            continue
        for comp in node.comparators:
            if (
                isinstance(comp, ast.Attribute)
                and comp.attr == "modules"
                and isinstance(comp.value, ast.Name)
                and comp.value.id == "sys"
            ):
                return True
    return False


def _torch_guard_violations(source: str) -> list[str]:
    """Reject an unconditional torch import in ``check_vram_pressure``."""
    tree = ast.parse(source)
    cls = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name == "ModelPool"
        ),
        None,
    )
    if cls is None:
        return ["ModelPool missing"]
    fn = next(
        (
            node
            for node in cls.body
            if isinstance(node, ast.AsyncFunctionDef)
            and node.name == "check_vram_pressure"
        ),
        None,
    )
    if fn is None:
        return ["ModelPool.check_vram_pressure missing"]

    parents = _parents(fn)
    problems: list[str] = []
    for node in ast.walk(fn):
        imported: str | None = None
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch" or alias.name.startswith("torch."):
                    imported = alias.name
                    break
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and (node.module == "torch" or node.module.startswith("torch."))
        ):
            imported = node.module
        if imported is None:
            continue
        cur = parents.get(node)
        guarded = False
        while cur is not None and cur is not fn:
            if isinstance(cur, ast.If) and _is_torch_modules_guard(cur.test):
                guarded = True
                break
            cur = parents.get(cur)
        if not guarded:
            problems.append(
                f"line {node.lineno}: imports {imported!r} without the "
                '"torch" in sys.modules guard (cold torch import)'
            )
    return problems


def test_cold_path_modules_have_no_top_level_heavy_imports() -> None:
    problems: list[str] = []
    for rel in _COLD_PATH_MODULES:
        source = (_SRC_ROOT / rel).read_text(encoding="utf-8")
        for problem in _cold_import_violations(source):
            problems.append(f"src/{rel}: {problem}")
    assert not problems, (
        "Cold-path modules must keep heavy UI/model stacks lazy "
        f"(test_initial_render_perf.py measures the probe path): {problems}"
    )


def test_check_vram_pressure_guards_torch_behind_sys_modules() -> None:
    source = (_SRC_ROOT / "core" / "resource_manager.py").read_text(encoding="utf-8")
    problems = _torch_guard_violations(source)
    assert not problems, (
        "ModelPool.check_vram_pressure must not cold-import torch; guard the "
        f"CUDA branch with '\"torch\" in sys.modules': {problems}"
    )


def test_gate_rejects_real_pre_fix_heavy_imports() -> None:
    old_ollama = _git_show("9cef84d^:src/core/_loaders.py")
    assert any(
        "langchain_ollama" in problem for problem in _cold_import_violations(old_ollama)
    ), "expected 9cef84d^ top-level langchain_ollama import to be rejected"

    old_langchain = _git_show("1d39d47^:src/core/_loaders.py")
    assert any(
        "langchain_core" in problem
        for problem in _cold_import_violations(old_langchain)
    ), "expected 1d39d47^ top-level langchain_core import to be rejected"

    old_resource = _git_show("549a5e1^:src/core/resource_manager.py")
    assert any(
        "torch" in problem for problem in _torch_guard_violations(old_resource)
    ), "expected 549a5e1^ unguarded torch import to be rejected"
