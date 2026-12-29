"""Never derive a durable identity from ``id()``.

``id(obj)`` is an address that CPython reuses after the object dies. Three
fixes chased identities built from it: the chunker's embedding-cache namespace
(``e76571d``), the embedder retriever-pool key (``8adf53d``), and the
reuse-proof replacement for both (``0b70191``). A recycled address made a new
embedder inherit a dead one's pool/cache entries. A fourth fix (``ac0d152``)
stopped using ``id(future)`` as the prewarm callback registry key, but a later
change (``5f79319``/``5909fb7``) re-introduced ``id(fut)`` inside a tuple key
— the same class of bug.

Every nameless identity now comes from ``common.identity
.stable_instance_identity`` (monotonic token + weakref check). This gate fails
any string form that embeds ``id()`` (f-string, ``%`` formatting,
``str.format``, ``str()``/``repr()`` — including ``builtins.id`` and
``from builtins import id`` aliases) and an ``id()`` used as a dict-display
key, both of which store a recycled address as a durable key. It also fails an
``id()`` call nested directly inside a collection literal (list/tuple/set/dict
display) stored as a composite registry key, and an ``id()`` value written
into a persistent registry (module-level dict of any name, or an attribute
store such as ``self._reg[key]``) through a subscript store — the
``_PREWARM_TURN_FUTURE[(sid, msg_id)] = id(future)`` regression shape. The
string-conversion detector also catches the real
``chat_references._doc_sig_id`` fallback (``str(id(d))`` feeding a module-level
cache key). Within a single call, local subscript reads/stores and
comprehensions keyed by ``id()`` are deliberately not flagged: the objects are
alive for the whole call, so the address cannot be recycled mid-use
(chunking's ``by_parent[id(pd)]`` family).
"""

from __future__ import annotations

import ast
import pathlib
import re
import subprocess
import textwrap
import weakref

import common.identity as identity_mod
from common.identity import stable_instance_identity

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"
_HELPER = pathlib.Path("common") / "identity.py"


def _git_show_text(rev: str, path: str) -> str:
    return subprocess.check_output(
        ["git", "show", f"{rev}:{path}"],
        cwd=_SRC_ROOT.parent,
        text=True,
        encoding="utf-8",
    )


class _Embedder:
    """Minimal weakref-able object with an instance dict (like an embedder)."""


class _StampOnlyEmbedder:
    """Non-weakref-able but stamp-able object."""

    __slots__ = ("_stable_instance_identity",)


class _UnpinnableEmbedder:
    """Object from which the identity helper can pin neither ref nor stamp."""

    __slots__ = ()


def _id_call_names(tree: ast.AST) -> tuple[set[str], set[str]]:
    """Bare names bound to builtin ``id`` and root aliases of ``builtins``."""
    bare = {"id"}
    roots = {"builtins"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "builtins":
                    roots.add(alias.asname or "builtins")
        elif isinstance(node, ast.ImportFrom) and node.module == "builtins":
            for alias in node.names:
                if alias.name == "id":
                    bare.add(alias.asname or "id")
    return bare, roots


def _calls_builtin_id(
    node: ast.AST, bare: set[str] | None = None, roots: set[str] | None = None
) -> bool:
    bare = bare or {"id"}
    roots = roots or {"builtins"}
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        func = child.func
        if isinstance(func, ast.Name) and func.id in bare:
            return True
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "id"
            and isinstance(func.value, ast.Name)
            and func.value.id in roots
        ):
            return True
    return False


def _id_as_key_violations(source: str) -> list[str]:
    """Return one message per ``id()`` used as a dict key in a dict display.

    ``{id(obj): ...}`` explicitly builds a mapping keyed by a recycled address.
    Dict comprehensions and subscript reads/writes within a single call
    (objects guaranteed alive) are not flagged here — they are not durable
    identity keys.
    """
    tree = ast.parse(source)
    bare, roots = _id_call_names(tree)
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key in node.keys:
                if key is not None and _calls_builtin_id(key, bare, roots):
                    problems.append(f"line {node.lineno}: id() as dict key")
    return problems


def _id_in_collection_literal(source: str) -> list[str]:
    """Return one message per ``id()`` call nested directly in a collection literal.

    ``(..., id(fut), ...)``, ``[id(obj), ...]``, ``{id(obj), ...}`` or
    ``{k: id(v), ...}`` stores a recycled address as part of a durable composite
    key (for example an element of a registry set/dict). CPython address reuse
    then lets a new object inherit the dead one's registration. Use the object
    itself (compared by identity) or ``common.identity.stable_instance_identity``
    instead of formatting ``id()``.
    """
    tree = ast.parse(source)
    bare, roots = _id_call_names(tree)
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
            elts: list[ast.AST | None] = []
            if isinstance(node, ast.Dict):
                elts = list(node.keys) + list(node.values)
            else:
                elts = list(node.elts)
            for elt in elts:
                if elt is not None and _calls_builtin_id(elt, bare, roots):
                    problems.append(
                        f"line {node.lineno}: id() inside collection literal"
                    )
                    break
    return problems


def _module_level_names(tree: ast.Module) -> set[str]:
    """Names assigned at module scope (including conditional blocks)."""
    names: set[str] = set()

    def visit(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    for sub in ast.walk(target):
                        if isinstance(sub, ast.Name):
                            names.add(sub.id)
            elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)) and isinstance(
                stmt.target, ast.Name
            ):
                names.add(stmt.target.id)
            for field in ("body", "orelse", "finalbody"):
                inner = getattr(stmt, field, None)
                if isinstance(inner, list):
                    visit([s for s in inner if isinstance(s, ast.stmt)])
            for handler in getattr(stmt, "handlers", None) or []:
                visit(handler.body)

    visit(tree.body)
    return names


def _id_registry_store_violations(source: str) -> list[str]:
    """Return one message per ``id()`` stored into a persistent registry.

    ``REGISTRY[key] = id(obj)`` writes a recycled address into a mapping
    that outlives the object (the ``_PREWARM_TURN_FUTURE`` regression).
    Persistent targets are flagged regardless of naming: module-level dicts
    (lowercase included) and attribute stores such as ``self._reg[key]``.
    Within-a-call stores such as chunking's
    ``base_meta['_overflow_parent'] = id(d)`` target a local name and are read
    back while the objects are alive, so they are not durable identity.
    """
    tree = ast.parse(source)
    bare, roots = _id_call_names(tree)
    module_names = _module_level_names(tree)
    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not _calls_builtin_id(node.value, bare, roots):
            continue
        for target in node.targets:
            for sub in ast.walk(target):
                if not isinstance(sub, ast.Subscript):
                    continue
                owner = sub.value
                persistent = isinstance(owner, ast.Attribute) or (
                    isinstance(owner, ast.Name)
                    and (
                        owner.id in module_names
                        or re.fullmatch(r"[A-Z_][A-Z0-9_]*", owner.id)
                    )
                )
                if persistent:
                    label = ast.unparse(owner)
                    problems.append(
                        f"line {node.lineno}: id() stored into registry {label}"
                    )
                    break
    return problems


def _id_string_format_violations(source: str) -> list[str]:
    """Return one message per string form that embeds ``id()``.

    Covers f-strings (``f"{id(x)}"``), ``%`` formatting (``"%s" % id(x)``),
    ``"...".format(id(x))`` and explicit string conversion
    (``str(id(x))`` / ``repr(id(x))`` / ``format(id(x))``). Every one of these
    embeds a recycled address into a durable string key; the real
    ``chat_references._doc_sig_id`` fallback used ``str(id(d))`` as a
    module-level reference-rows cache-key component.
    """
    tree = ast.parse(source)
    bare, roots = _id_call_names(tree)
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr) and any(
            isinstance(value, ast.FormattedValue)
            and _calls_builtin_id(value.value, bare, roots)
            for value in node.values
        ):
            problems.append(f"line {node.lineno}: id()-derived f-string")
        elif (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Mod)
            and (
                _calls_builtin_id(node.left, bare, roots)
                or _calls_builtin_id(node.right, bare, roots)
            )
        ):
            problems.append(f"line {node.lineno}: id()-derived % formatting")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "format"
            and (
                _calls_builtin_id(node.func.value, bare, roots)
                or any(
                    _calls_builtin_id(arg, bare, roots)
                    for arg in [*node.args, *(kw.value for kw in node.keywords)]
                )
            )
        ):
            problems.append(f"line {node.lineno}: id()-derived str.format")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"str", "repr", "format"}
            and any(_calls_builtin_id(arg, bare, roots) for arg in node.args)
        ):
            problems.append(f"line {node.lineno}: id()-derived {node.func.id}() string")
    return problems


def _id_identity_violations(source: str) -> list[str]:
    """Return one message per ``id()`` used as a durable identity.

    Catches f-strings, ``%`` format, ``str.format`` and ``str()``/``repr()``
    that embed ``id()`` (``builtins.id``/aliases included) as well as ``id()``
    used as a dict key, element of a collection literal (list/tuple/set/dict
    display), or value stored into a persistent (module-level or attribute)
    registry through a subscript store — all of which store a recycled
    address. Within-a-call local subscript reads/stores and comprehensions are
    excluded on purpose: the objects are alive for the whole call.
    """
    problems: list[str] = []
    problems.extend(_id_string_format_violations(source))
    problems.extend(_id_as_key_violations(source))
    problems.extend(_id_in_collection_literal(source))
    problems.extend(_id_registry_store_violations(source))
    return problems


def test_no_src_identity_is_derived_from_id() -> None:
    """No source file derives a durable identity from ``id()``.

    Catches f-strings, dict keys, and subscript indexes built from ``id()``.
    """
    problems: list[str] = []
    for path in _SRC_ROOT.rglob("*.py"):
        rel = path.relative_to(_SRC_ROOT)
        if rel == _HELPER:
            continue
        for problem in _id_identity_violations(path.read_text(encoding="utf-8")):
            problems.append(f"{rel}: {problem}")
    assert not problems, (
        "Use common.identity.stable_instance_identity(obj) instead of "
        f"deriving an identity from id(); id() is recycled: {problems}"
    )


def test_production_sites_use_stable_identity() -> None:
    """Previously offending sites no longer key on ``id()``."""
    reference = (_SRC_ROOT / "ui" / "components" / "reference_plan.py").read_text(
        encoding="utf-8"
    )
    pipeline = (_SRC_ROOT / "core" / "pipeline_builder.py").read_text(encoding="utf-8")
    assert not _id_as_key_violations(reference)
    assert not _id_as_key_violations(pipeline)
    assert "stable_instance_identity(vector_store)" in pipeline


def test_nameless_sites_use_the_shared_identity() -> None:
    pipeline = (_SRC_ROOT / "core" / "pipeline_builder.py").read_text(encoding="utf-8")
    chunker = (_SRC_ROOT / "core" / "semantic_chunker.py").read_text(encoding="utf-8")
    assert "stable_instance_identity(embedder)" in pipeline
    assert "stable_instance_identity(self)" in chunker


def test_same_object_gets_a_stable_identity() -> None:
    obj = _Embedder()
    assert stable_instance_identity(obj) == stable_instance_identity(obj)


def test_distinct_objects_get_distinct_identities() -> None:
    assert stable_instance_identity(_Embedder()) != stable_instance_identity(
        _Embedder()
    )


def test_recycled_address_gets_a_new_identity() -> None:
    """A registry entry pointing at a different object is not reused."""
    first = _Embedder()
    first_identity = stable_instance_identity(first)
    second = _Embedder()
    # Simulate the address of ``second`` still carrying ``first``'s entry.
    identity_mod._IDENTITIES[id(second)] = (
        first_identity,
        weakref.ref(first),
    )
    assert stable_instance_identity(second) != first_identity


def test_stamp_only_object_does_not_inherit_a_refless_entry() -> None:
    """A non-weakref stamp is proof of identity; a bare ``id`` entry is not."""
    obj = _StampOnlyEmbedder()
    stale_oid = id(obj)
    identity_mod._IDENTITIES[stale_oid] = ("instance-999", None)
    try:
        fresh = stable_instance_identity(obj)
        assert fresh != "instance-999"
        assert stable_instance_identity(obj) == fresh
    finally:
        identity_mod._IDENTITIES.pop(stale_oid, None)


def test_unpinnable_nameless_object_is_pinned_and_stable() -> None:
    """Without weakref/stamp, pinning the object prevents address reuse."""
    obj = _UnpinnableEmbedder()
    identity = stable_instance_identity(obj)
    assert stable_instance_identity(obj) == identity
    assert identity_mod._UNPINNABLE[id(obj)] is obj


def test_gate_rejects_the_pre_fix_implementations() -> None:
    old_pipeline = textwrap.dedent(
        """
        return f"instance-{id(embedder)}"
        """
    )
    old_chunker = 'self.model_name = f"instance-{id(self)}"'
    old_dict_key = "pool = {id(store): store}"
    # Regression form: id(fut) stored inside a tuple used as a set-element key.
    old_prewarm_tuple = textwrap.dedent(
        """
        key = (docs_signature, plan_hash, sid, msg_id, id(fut))
        _PREWARM_CALLBACK_ATTACHED.add(key)
        """
    )
    # Regression form: id(future) stamped into a module-level registry by a
    # subscript store — the shape the display-only gate let through.
    old_turn_future_store = "_PREWARM_TURN_FUTURE[(sid, msg_id)] = id(future)"
    assert _id_identity_violations(old_pipeline)
    assert _id_identity_violations(old_chunker)
    assert _id_identity_violations(old_dict_key)
    assert _id_identity_violations(old_prewarm_tuple)
    assert _id_identity_violations(old_turn_future_store)


def test_gate_rejects_bypass_shapes_around_the_name_literal() -> None:
    """Equivalent shapes an agent could write around the ``id`` literal."""
    shapes = {
        "builtins attribute": 'key = f"k-{builtins.id(obj)}"',
        "builtins import alias": (
            'from builtins import id as oid\nkey = f"k-{oid(obj)}"'
        ),
        "percent formatting": 'key = "k-%s" % id(obj)',
        "str.format": 'key = "k-{}".format(id(obj))',
        "str conversion": "key = str(id(obj))",
        "repr conversion": "key = repr(id(obj))",
        "lowercase module registry": (
            "registry = {}\n\ndef remember(obj):\n    registry[obj] = id(obj)"
        ),
        "attribute registry": (
            "class Reg:\n    def add(self, obj):\n        self._reg[obj] = id(obj)"
        ),
    }
    for label, source in shapes.items():
        assert _id_identity_violations(source), label


def test_gate_flags_the_real_str_id_cache_key_source() -> None:
    """The live ``chat_references._doc_sig_id`` shape (``str(id(d))``) is a
    module-level reference-rows cache key and was hidden by the f-string-only
    detector; the widened detector must flag the pre-fix source."""
    source = _git_show_text("c46bc5d", "src/ui/components/chat_references.py")
    problems = _id_identity_violations(source)
    assert any("str()" in problem for problem in problems), problems
    # The fixed source stays clean.
    fixed = _SRC_ROOT / "ui/components/chat_references.py"
    assert not _id_identity_violations(fixed.read_text(encoding="utf-8"))


def test_within_call_id_uses_stay_allowed() -> None:
    """Single-call id() subscript stores/reads and comprehensions are not durable.

    These are the chunking/hydration shapes that must keep passing the scan
    (``test_no_src_identity_is_derived_from_id``), so the registry-store rule
    may not widen onto them.
    """
    allowed = [
        "base_meta['_overflow_parent'] = id(d)",
        "bucket = by_parent.pop(id(d), [])",
        "seen = {id(x) for x in xs}",
        "blocks = {id(d): _render(d) for d in docs}",
        "normal_pairs.get(id(_pd), [])",
    ]
    for source in allowed:
        wrapped = f"def _use():\n    {source}\n"
        assert not _id_identity_violations(wrapped), (
            f"flagged a within-call use: {source}"
        )
