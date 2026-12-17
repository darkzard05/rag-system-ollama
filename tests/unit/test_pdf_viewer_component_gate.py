"""Keep PDF component import/registration behind its lifecycle owner."""

from __future__ import annotations

import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_VIEWER = _ROOT / "src" / "ui" / "components" / "viewer.py"
_MAIN = _ROOT / "src" / "main.py"
_COMPONENT = "streamlit_pdf_viewer"
_ALLOWED_IMPORT_OWNERS = {
    "_warm_pdf_viewer_component",
    "_load_pdf_viewer_component",
}


class _ComponentLifecycleVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.stack: list[str] = []
        self.import_owners: set[str] = set()
        self.module_delete_owners: set[str] = set()

    def _visit_function(self, node: ast.AST, name: str) -> None:
        self.stack.append(name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node, node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node, node.name)

    @property
    def owner(self) -> str:
        return self.stack[-1] if self.stack else "<module>"

    def visit_Import(self, node: ast.Import) -> None:
        if any(alias.name == _COMPONENT for alias in node.names):
            self.import_owners.add(self.owner)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module == _COMPONENT:
            self.import_owners.add(self.owner)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "__import__"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == _COMPONENT
        ):
            self.import_owners.add(self.owner)
        self.generic_visit(node)

    def visit_Delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Attribute)
                and isinstance(target.value.value, ast.Name)
                and target.value.value.id == "sys"
                and target.value.attr == "modules"
            ):
                self.module_delete_owners.add(self.owner)
        self.generic_visit(node)


def _lifecycle_owners(source: str) -> tuple[set[str], set[str]]:
    visitor = _ComponentLifecycleVisitor()
    visitor.visit(ast.parse(source))
    return visitor.import_owners, visitor.module_delete_owners


def _top_function(source: str, name: str) -> ast.FunctionDef:
    return next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def test_component_import_and_cache_deletion_have_single_owners() -> None:
    import_owners, delete_owners = _lifecycle_owners(
        _VIEWER.read_text(encoding="utf-8")
    )
    assert import_owners <= _ALLOWED_IMPORT_OWNERS, (
        "Import streamlit_pdf_viewer only through its warmup/accessor lifecycle: "
        f"{sorted(import_owners)}"
    )
    assert "_load_pdf_viewer_component" in import_owners
    assert delete_owners <= {"_warm_pdf_viewer_component"}, (
        "Only the warmup owner may evict poisoned component modules: "
        f"{sorted(delete_owners)}"
    )


def test_render_uses_the_shared_component_accessor() -> None:
    fn = _top_function(_VIEWER.read_text(encoding="utf-8"), "render_pdf_viewer")
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_load_pdf_viewer_component"
        for node in ast.walk(fn)
    ), "render_pdf_viewer must use _load_pdf_viewer_component, not a direct import"


def test_gate_rejects_the_real_pre_fix_direct_render_import() -> None:
    old_source = """\
def render_pdf_viewer(pdf_path, current_page, file_hash):
    try:
        from streamlit_pdf_viewer import pdf_viewer
        pdf_viewer(input=pdf_path)
    except Exception:
        pass
"""
    import_owners, _ = _lifecycle_owners(old_source)
    assert not import_owners <= _ALLOWED_IMPORT_OWNERS
    fn = _top_function(old_source, "render_pdf_viewer")
    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_load_pdf_viewer_component"
        for node in ast.walk(fn)
    )


def _background_component_preimports(fn: ast.FunctionDef) -> list[ast.AST]:
    parent = {
        child: node for node in ast.walk(fn) for child in ast.iter_child_nodes(node)
    }
    offending: list[ast.AST] = [
        node
        for node in ast.walk(fn)
        if (
            isinstance(node, ast.Import)
            and any(alias.name == _COMPONENT for alias in node.names)
        )
        or (isinstance(node, ast.ImportFrom) and node.module == _COMPONENT)
    ]
    offending.extend(
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Constant)
        and node.value == _COMPONENT
        and not (isinstance(parent.get(node), ast.Expr) and parent[node].value is node)
    )
    return offending


def test_background_heavy_import_cannot_preimport_the_component() -> None:
    fn = _top_function(_MAIN.read_text(encoding="utf-8"), "_warm_heavy_imports")
    offending = _background_component_preimports(fn)
    assert not offending, (
        "Background import caches an unregistered component and causes viewer 404; "
        "leave registration to the script-thread warmup"
    )


def test_background_gate_rejects_the_old_preimport_loop() -> None:
    old_source = '''\
def _warm_heavy_imports():
    """Warm heavy imports without repeating the old component 404."""
    for mod_name in ("pymupdf", "streamlit_pdf_viewer"):
        __import__(mod_name)
'''
    fn = _top_function(old_source, "_warm_heavy_imports")
    assert _background_component_preimports(fn)
