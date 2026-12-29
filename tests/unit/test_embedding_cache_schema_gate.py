"""Gate: the embedding cache entry schema has exactly one owner.

``common.embedding_cache`` owns the ``emb:{model}:{xxh64}`` key scheme,
the whitespace normalization feeding it, and the ``{"vector": ...,
"cache_version": ...}`` payload. Two modules share the on-disk namespace
(semantic chunker + chonkie passthrough), so a hand-copied schema drifts
silently: the P1 fix (``f9792a8``) had to repair a lookup/store
normalization split inside the chunker, and three days later ``8d43a9a``
created the chonkie mirror by hand-copying the schema with no parity
check at all.

Detectors (AST, per file, over ``src/``, ``tests/``, and non-archive
``scripts/``):

1. A hand-written ``emb:`` key derivation outside the owner — f-string
   (JoinedStr), ``+`` concatenation, ``.format(...)`` call, or ``%``
   formatting, including local template names bound to an ``emb:``
   literal (``PREFIX = "emb:"; PREFIX + ...``). Static literal cache keys
   used as test inputs (``"emb:mock:abc"``) are not derivations.
2. A ``def`` of ``embedding_cache_key`` / ``normalize_embedding_text`` /
   ``embedding_cache_payload`` outside the owner — a second "owner".
3. A payload dict literal carrying a ``"cache_version"`` key outside the
   owner, in ``src/`` and non-archive ``scripts/`` only — tests
   legitimately construct literal expected payloads/readers' fixtures,
   while production/tool code must call ``embedding_cache_payload``.

Allowlist: ``tests/unit/test_embedding_cache_schema.py::_pre_fix_key`` is
a verbatim historical reproduction of the pre-P1 key shape (it exists to
prove the lookup/store drift); it is a test fixture, not a production
schema copy, and its entry is rot-checked.

Proof: the detectors flag the real ``8d43a9a`` sources (chonkie mirror and
chunker copies, including the payload literals) and reconstructed
new-copy shapes; the owner's own source is the non-vacuity control.
"""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_OWNER_REL = "src/common/embedding_cache.py"
_SCHEMA_FUNCS = frozenset(
    {"embedding_cache_key", "normalize_embedding_text", "embedding_cache_payload"}
)
_OWNER_HINT = (
    "use common.embedding_cache.embedding_cache_key / "
    "normalize_embedding_text / embedding_cache_payload (single owner)"
)
_ALLOWED_HISTORICAL_KEY_REPROS: dict[tuple[str, str], str] = {
    (
        "tests/unit/test_embedding_cache_schema.py",
        "_pre_fix_key",
    ): "verbatim pre-P1 key-shape reproduction proving the lookup/store drift; test fixture only",
}


def _iter_assignments(node: ast.AST):
    if isinstance(node, ast.Assign):
        yield node.targets, node.value
    elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
        yield [node.target], node.value


def _is_emb_prefix_literal(expr: ast.AST) -> bool:
    return (
        isinstance(expr, ast.Constant)
        and isinstance(expr.value, str)
        and expr.value.startswith("emb:")
    )


def _is_emb_prefix_expr(expr: ast.AST, names: set[str]) -> bool:
    if _is_emb_prefix_literal(expr):
        return True
    return isinstance(expr, ast.Name) and expr.id in names


def _emb_template_names(tree: ast.AST) -> set[str]:
    """Local names bound to an ``emb:`` literal prefix (fixpoint)."""
    names: set[str] = set()
    for _ in range(8):
        changed = False
        for node in ast.walk(tree):
            for targets, value in _iter_assignments(node):
                if not (
                    _is_emb_prefix_literal(value)
                    or (isinstance(value, ast.Name) and value.id in names)
                ):
                    continue
                for target in targets:
                    if isinstance(target, ast.Name) and target.id not in names:
                        names.add(target.id)
                        changed = True
        if not changed:
            break
    return names


def _flatten_add(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _flatten_add(node.left) + _flatten_add(node.right)
    return [node]


def _references_emb_name(expr: ast.AST, names: set[str]) -> bool:
    return any(isinstance(sub, ast.Name) and sub.id in names for sub in ast.walk(expr))


def _is_payload_dict_literal(node: ast.Dict) -> bool:
    return any(
        isinstance(key, ast.Constant) and key.value == "cache_version"
        for key in node.keys
    )


def _schema_violations_by_function(
    source: str, *, check_payload: bool = True
) -> list[tuple[str, str]]:
    """Return ``(enclosing_function, problem)`` per schema-copy shape."""
    tree = ast.parse(source)
    names = _emb_template_names(tree)
    problems: list[tuple[str, str]] = []

    def visit(node: ast.AST, func: str) -> None:
        for child in ast.iter_child_nodes(node):
            child_func = func
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                child_func = child.name
                if child.name in _SCHEMA_FUNCS:
                    problems.append(
                        (
                            child_func,
                            f"second definition of {child.name}() at line "
                            f"{child.lineno} — {_OWNER_HINT}",
                        )
                    )
            if isinstance(child, ast.JoinedStr):
                has_prefix = any(_is_emb_prefix_literal(part) for part in child.values)
                has_prefix_name = any(
                    isinstance(part, ast.FormattedValue)
                    and _references_emb_name(part.value, names)
                    for part in child.values
                )
                if has_prefix or has_prefix_name:
                    problems.append(
                        (
                            child_func,
                            f"hand-written emb: key f-string at line "
                            f"{child.lineno} — {_OWNER_HINT}",
                        )
                    )
            elif isinstance(child, ast.BinOp) and isinstance(child.op, ast.Add):
                operands = _flatten_add(child)
                if any(_is_emb_prefix_expr(op, names) for op in operands):
                    problems.append(
                        (
                            child_func,
                            f"hand-written emb: key concatenation at line "
                            f"{child.lineno} — {_OWNER_HINT}",
                        )
                    )
            elif isinstance(child, ast.BinOp) and isinstance(child.op, ast.Mod):
                if _is_emb_prefix_expr(child.left, names):
                    problems.append(
                        (
                            child_func,
                            f"hand-written emb: key %-format at line "
                            f"{child.lineno} — {_OWNER_HINT}",
                        )
                    )
            elif (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute)
                and child.func.attr == "format"
                and _is_emb_prefix_expr(child.func.value, names)
            ):
                problems.append(
                    (
                        child_func,
                        f"hand-written emb: key .format() at line "
                        f"{child.lineno} — {_OWNER_HINT}",
                    )
                )
            elif (
                check_payload
                and isinstance(child, ast.Dict)
                and _is_payload_dict_literal(child)
            ):
                problems.append(
                    (
                        child_func,
                        f"hand-written embedding cache payload dict at line "
                        f"{child.lineno} — use embedding_cache_payload()",
                    )
                )
            visit(child, child_func)

    visit(tree, "<module>")
    return problems


def _schema_violations(source: str, *, check_payload: bool = True) -> list[str]:
    """Return one description per schema-copy shape found in ``source``."""
    return [
        problem
        for _func, problem in _schema_violations_by_function(
            source, check_payload=check_payload
        )
    ]


def _read_utf8(path: Path) -> str | None:
    """Read a source file, or None when it is not UTF-8 (the text-hygiene
    gate's domain — this gate only parses what it can read)."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def _iter_scanned_files() -> list[Path]:
    files: list[Path] = []
    for directory in ("src", "tests"):
        files.extend(sorted((_ROOT / directory).rglob("*.py")))
    scripts = _ROOT / "scripts"
    if scripts.is_dir():
        files.extend(
            path
            for path in sorted(scripts.rglob("*.py"))
            if "archive" not in path.relative_to(scripts).parts
        )
    return files


def test_schema_has_a_single_owner_across_the_tree() -> None:
    """No hand-written emb: key, no second schema-func def, and no
    production payload literal outside common.embedding_cache."""
    failures: list[str] = []
    for path in _iter_scanned_files():
        rel = path.relative_to(_ROOT).as_posix()
        if rel == _OWNER_REL:
            continue
        source = _read_utf8(path)
        if source is None:
            continue
        check_payload = rel.startswith(("src/", "scripts/"))
        for func, problem in _schema_violations_by_function(
            source, check_payload=check_payload
        ):
            if (rel, func) in _ALLOWED_HISTORICAL_KEY_REPROS:
                continue
            failures.append(f"{rel}::{func}: {problem}")
    assert not failures, "embedding cache schema copies found:\n" + "\n".join(failures)


def test_historical_reproduction_allowlist_is_not_stale() -> None:
    """The allowlisted test fixture must still contain the pinned shape."""
    stale: list[str] = []
    for rel, func in _ALLOWED_HISTORICAL_KEY_REPROS:
        path = _ROOT / rel
        if not path.is_file():
            stale.append(f"{rel}::{func} (file missing)")
            continue
        funcs = {
            f
            for f, _problem in _schema_violations_by_function(
                path.read_text(encoding="utf-8")
            )
        }
        if func not in funcs:
            stale.append(f"{rel}::{func} (no matching shape anymore)")
    assert not stale, "stale allowlist entries — remove them:\n" + "\n".join(stale)


def test_detector_fires_on_the_owner_own_source() -> None:
    """Non-vacuity control: the owner legitimately contains the very
    shapes detector 1 and 2 flag, so the detectors cannot be broken-off."""
    owner_source = (_ROOT / _OWNER_REL).read_text(encoding="utf-8")
    violations = _schema_violations(owner_source)
    assert len(violations) >= 5, (
        f"detector went vacuous: owner source yields only {violations}"
    )


def _git_show(rev: str, path: str) -> str:
    return subprocess.check_output(
        ["git", "show", f"{rev}:{path}"], cwd=_ROOT, text=True, encoding="utf-8"
    )


def test_gate_rejects_the_real_mirrored_copies() -> None:
    """8d43a9a created the chonkie mirror by hand-copying the chunker
    schema; the detector must flag every copy at that revision."""
    old_chonkie = _git_show("8d43a9a", "src/core/chonkie_adapter.py")
    old_chunker = _git_show("8d43a9a", "src/core/semantic_chunker.py")
    assert len(_schema_violations(old_chonkie)) >= 2
    assert len(_schema_violations(old_chunker)) >= 5
    # Payload literals are part of the drift and must be caught separately.
    assert any("payload dict" in p for p in _schema_violations(old_chonkie))
    assert any("payload dict" in p for p in _schema_violations(old_chunker))


def test_gate_rejects_a_reconstructed_new_copy() -> None:
    """The next-agent shape: a new module re-deriving the key by hand."""
    reconstructed = """
import xxhash


def embedding_cache_key(model: str, text: str) -> str:
    norm = " ".join(text.split())
    return f"emb:{model}:{xxhash.xxh64(norm.encode()).hexdigest()}"
"""
    assert len(_schema_violations(reconstructed)) >= 2


def test_gate_rejects_concat_format_percent_and_payload_copies() -> None:
    """Concatenation, .format, % formatting, template aliases, and payload
    dict literals are the same hand-copied schema as the f-string shape."""
    shapes = {
        "concat": 'def f(model, digest):\n    return "emb:" + model + ":" + digest\n',
        "format": 'def f(model, digest):\n    return "emb:{}:{}".format(model, digest)\n',
        "percent": 'def f(model, digest):\n    return "emb:%s:%s" % (model, digest)\n',
        "template name concat": (
            'PREFIX = "emb:"\n\n\n'
            "def f(model, digest):\n    return PREFIX + model + digest\n"
        ),
        "template name format": (
            "def f(model, digest):\n"
            '    template = "emb:{}:{}"\n'
            "    return template.format(model, digest)\n"
        ),
        "payload dict": (
            'def f(vector):\n    return {"vector": vector, "cache_version": "1.0"}\n'
        ),
    }
    for name, source in shapes.items():
        assert _schema_violations(source), name


def test_gate_spares_literal_test_keys_and_reader_accesses() -> None:
    """Static cache-key literals, key reads, and dead branches stay clean."""
    clean = {
        "static literal key": 'def f(cm):\n    return cm.get("emb:mock:abc")\n',
        "key read": 'def f(entry):\n    return entry["cache_version"]\n',
        "payload check disabled for tests": (
            'def f(vector):\n    return {"vector": vector, "cache_version": "1.0"}\n'
        ),
        "unrelated concat": (
            'def f(model):\n    return "model: " + model + " loaded"\n'
        ),
        "comment only": (
            "def f(model, digest):\n"
            '    # "emb:" + model + digest is the old shape\n'
            "    return digest\n"
        ),
    }
    for name, source in clean.items():
        check_payload = name != "payload check disabled for tests"
        assert _schema_violations(source, check_payload=check_payload) == [], name
