"""Keep cache/pool keys bound to the full identity of what they hold.

The same incomplete-key mistake recurred at four boundaries, each fixed where
it was noticed instead of at a shared derivation:

- the in-memory retriever pool keyed by ``file_hash`` alone served the
  previous embedder's vectors after an embedding-model swap (``44605ab``);
- query-cache reads/writes re-read the mutable session ``file_hash``, so a
  concurrent upload swapped the namespace mid-query (``5f456e2``);
- the payload-capped HF embedder wrapper exposed no model identity, so every
  HF model collapsed into one ``unknown`` vector-cache bucket (``751bad9``);
- the semantic fallback reranker was an unkeyed singleton that kept the first
  embedder forever (``f0aae60``, same commit as the document-copy fix).

Each boundary now has one shared derivation: ``retriever_pool_key`` /
``_embedder_identity`` for the pool, ``_config_file_hash`` for the query
cache, delegate ``model``/``model_name`` properties for embedder wrappers,
and an embedder-identity check for the fallback singleton. This gate fails
any call site that bypasses those derivations with a bare ``file_hash`` or a
session re-read.

All checks are AST checks over live code: comments, dead branches, module-wide
decoy tokens, and renamed aliases cannot satisfy or bypass them.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import textwrap

from core.resource_manager import ResourceCoordinator

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _ROOT / "src"
_POOL_METHODS = {"get", "pin", "unpin", "put", "remove"}
_SURFACED_METHODS = {"get_retrievers", "register_retrievers", "unpin_retrievers"}
_PINNED_HASH_FUNCTIONS = {
    "core/graph/_retrieval.py": "preprocess",
    "core/graph/_generate.py": "generate",
}

_FuncNode = ast.FunctionDef | ast.AsyncFunctionDef


def _walk_live(node: ast.AST, *, skip_nested: bool = True) -> list[ast.AST]:
    """Walk ``node`` skipping constant-false branches and nested functions."""
    result: list[ast.AST] = []

    def visit(current: ast.AST) -> None:
        if (
            current is not node
            and skip_nested
            and isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        ):
            return
        if isinstance(current, ast.If) and _is_dead_test(current.test):
            for child in current.orelse:
                visit(child)
            return
        if isinstance(current, ast.While) and _is_dead_test(current.test):
            for child in current.orelse:
                visit(child)
            return
        result.append(current)
        for child in ast.iter_child_nodes(current):
            visit(child)

    visit(node)
    return result


def _is_dead_test(test: ast.expr) -> bool:
    return isinstance(test, ast.Constant) and not test.value


def _function_nodes(source: str, name: str) -> list[_FuncNode]:
    tree = ast.parse(textwrap.dedent(source))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    ]


def _function_node(source: str, name: str) -> _FuncNode | None:
    nodes = _function_nodes(source, name)
    return nodes[0] if nodes else None


def _call_attr(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _own_scope_nodes(scope: ast.AST) -> list[ast.AST]:
    """Live nodes of ``scope`` (nested defs/classes/dead branches excluded)."""
    nodes: list[ast.AST] = []

    def visit(current: ast.AST) -> None:
        if current is not scope and isinstance(
            current,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda),
        ):
            return
        if isinstance(current, ast.If) and _is_dead_test(current.test):
            for child in current.orelse:
                visit(child)
            return
        if isinstance(current, ast.While) and _is_dead_test(current.test):
            for child in current.orelse:
                visit(child)
            return
        if current is not scope:
            nodes.append(current)
        for child in ast.iter_child_nodes(current):
            visit(child)

    visit(scope)
    return nodes


def _iter_scopes(tree: ast.Module):
    yield tree
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def _iter_assignments(node: ast.AST):
    if isinstance(node, ast.Assign):
        yield node.targets, node.value
    elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
        yield [node.target], node.value


def _is_bare_hash_expr(expr: ast.AST, tainted: set[str]) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id == "file_hash" or expr.id in tainted
    if isinstance(expr, ast.Attribute):
        return expr.attr == "file_hash"
    if isinstance(expr, ast.IfExp):
        return _is_bare_hash_expr(expr.body, tainted) or _is_bare_hash_expr(
            expr.orelse, tainted
        )
    return False


def _is_pool_ref(expr: ast.AST, pool_aliases: set[str]) -> bool:
    if isinstance(expr, ast.Attribute) and expr.attr == "retrievers":
        return True
    return isinstance(expr, ast.Name) and expr.id in pool_aliases


def _getattr_method(
    expr: ast.AST, methods: set[str], *, pool_only: set[str] | None
) -> str | None:
    """Resolve ``expr`` to a method name reference (attribute or ``getattr``)."""
    if isinstance(expr, ast.Attribute) and expr.attr in methods:
        if pool_only is None or _is_pool_ref(expr.value, pool_only):
            return expr.attr
        return None
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "getattr"
        and len(expr.args) >= 2
        and isinstance(expr.args[1], ast.Constant)
        and isinstance(expr.args[1].value, str)
        and expr.args[1].value in methods
    ):
        if pool_only is not None and not _is_pool_ref(expr.args[0], pool_only):
            return None
        return expr.args[1].value
    return None


def _scope_aliases(
    nodes: list[ast.AST],
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Fixpoint of bare-hash names, pool aliases, and method aliases."""
    tainted: set[str] = set()
    pool_aliases: set[str] = set()
    pool_methods: set[str] = set()
    surfaced_methods: set[str] = set()
    for _ in range(8):
        changed = False
        for node in nodes:
            for targets, value in _iter_assignments(node):
                names = [
                    target.id for target in targets if isinstance(target, ast.Name)
                ]
                if not names:
                    continue
                if _is_bare_hash_expr(value, tainted):
                    for name in names:
                        if name not in tainted:
                            tainted.add(name)
                            changed = True
                if _is_pool_ref(value, pool_aliases):
                    for name in names:
                        if name not in pool_aliases:
                            pool_aliases.add(name)
                            changed = True
                if _getattr_method(value, _POOL_METHODS, pool_only=pool_aliases):
                    for name in names:
                        if name not in pool_methods:
                            pool_methods.add(name)
                            changed = True
                if _getattr_method(value, _SURFACED_METHODS, pool_only=None):
                    for name in names:
                        if name not in surfaced_methods:
                            surfaced_methods.add(name)
                            changed = True
        if not changed:
            break
    return tainted, pool_aliases, pool_methods, surfaced_methods


def _call_is_pool_method(
    call: ast.Call, pool_aliases: set[str], pool_methods: set[str]
) -> bool:
    if isinstance(call.func, ast.Name) and call.func.id in pool_methods:
        return True
    return _getattr_method(call.func, _POOL_METHODS, pool_only=pool_aliases) is not None


def _call_is_surfaced(call: ast.Call, surfaced_methods: set[str]) -> bool:
    if isinstance(call.func, ast.Name) and call.func.id in surfaced_methods:
        return True
    return _getattr_method(call.func, _SURFACED_METHODS, pool_only=None) is not None


def _bare_pool_key_violations(source: str) -> list[str]:
    """Pool accesses keyed by a bare ``file_hash`` skip the embedder half."""
    tree = ast.parse(textwrap.dedent(source))
    problems: list[str] = []
    for scope in _iter_scopes(tree):
        nodes = _own_scope_nodes(scope)
        tainted, pool_aliases, pool_methods, surfaced_methods = _scope_aliases(nodes)
        for node in nodes:
            if isinstance(node, ast.Subscript) and _is_pool_ref(
                node.value, pool_aliases
            ):
                if _is_bare_hash_expr(node.slice, tainted):
                    problems.append(
                        f"line {getattr(node, 'lineno', '?')}: bare pool key"
                    )
                continue
            if not isinstance(node, ast.Call):
                continue
            if _call_is_pool_method(node, pool_aliases, pool_methods):
                bare = any(
                    _is_bare_hash_expr(arg, tainted) for arg in node.args
                ) or any(
                    _is_bare_hash_expr(keyword.value, tainted)
                    for keyword in node.keywords
                )
                if bare:
                    problems.append(
                        f"line {getattr(node, 'lineno', '?')}: bare pool key"
                    )
                continue
            if (
                _call_attr(node) == "get_or_build"
                and len(node.args) >= 2
                and _is_pool_ref(node.args[0], pool_aliases)
                and _is_bare_hash_expr(node.args[1], tainted)
            ):
                problems.append(f"line {getattr(node, 'lineno', '?')}: bare pool key")
                continue
            if _call_is_surfaced(node, surfaced_methods) and not any(
                keyword.arg == "embedder_key" for keyword in node.keywords
            ):
                problems.append(
                    f"line {getattr(node, 'lineno', '?')}: surfaced call "
                    "without embedder_key"
                )
    return problems


def _has_call_with_arg(
    expr: ast.AST, name: str, arg_text: str | None = None, *, first: bool = True
) -> bool:
    for node in ast.walk(expr):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        matched = (isinstance(func, ast.Name) and func.id == name) or (
            isinstance(func, ast.Attribute) and func.attr == name
        )
        if not matched:
            continue
        if arg_text is None:
            return True
        args = node.args
        if not args:
            continue
        candidate = args[0] if first else args[-1]
        if ast.unparse(candidate) == arg_text:
            return True
    return False


def _has_session_file_hash_get(expr: ast.AST) -> bool:
    for node in ast.walk(expr):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "get"):
            continue
        if not (isinstance(func.value, ast.Name) and func.value.id == "SessionManager"):
            continue
        if node.args and (
            isinstance(node.args[0], ast.Constant) and node.args[0].value == "file_hash"
        ):
            return True
    return False


def _pinned_hash_assignment(value: ast.AST) -> bool:
    if not isinstance(value, ast.BoolOp) or not isinstance(value.op, ast.Or):
        return False
    values = value.values
    if len(values) < 2:
        return False
    pinned = _has_call_with_arg(values[0], "_config_file_hash", "config")
    session = any(_has_session_file_hash_get(part) for part in values[1:])
    return bool(pinned and session)


def _scope_uses_pinned_hash_first(scope: ast.AST) -> bool:
    for node in _walk_live(scope):
        for targets, value in _iter_assignments(node):
            if not any(
                isinstance(target, ast.Name) and target.id == "file_hash"
                for target in targets
            ):
                continue
            if _pinned_hash_assignment(value):
                return True
    return False


def _uses_pinned_hash_first(source: str, function_name: str | None = None) -> bool:
    """Query-cache namespace derives ``file_hash`` pinned-first, in AST."""
    tree = ast.parse(textwrap.dedent(source))
    if function_name is not None:
        return any(
            _scope_uses_pinned_hash_first(node)
            for node in _function_nodes(source, function_name)
        )
    if _scope_uses_pinned_hash_first(tree):
        return True
    return any(
        _scope_uses_pinned_hash_first(node)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    )


def _class_nodes(source: str, name: str) -> list[ast.ClassDef]:
    return [
        node
        for node in ast.walk(ast.parse(textwrap.dedent(source)))
        if isinstance(node, ast.ClassDef) and node.name == name
    ]


def _method_node(cls: ast.ClassDef, name: str) -> _FuncNode | None:
    for child in cls.body:
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            child.name == name
        ):
            return child
    return None


def _method_delegates_identity(method: _FuncNode) -> bool:
    """The property returns a live delegate/model_identity expression."""
    for node in _walk_live(method):
        if not isinstance(node, ast.Return) or node.value is None:
            continue
        for sub in ast.walk(node.value):
            if isinstance(sub, ast.Call):
                func = sub.func
                name = (
                    func.id
                    if isinstance(func, ast.Name)
                    else func.attr
                    if isinstance(func, ast.Attribute)
                    else ""
                )
                if (
                    name == "model_identity"
                    and sub.args
                    and ast.unparse(sub.args[0]) in {"self._delegate", "self.delegate"}
                ):
                    return True
            if (
                isinstance(sub, ast.Attribute)
                and sub.attr in {"model", "model_name"}
                and ast.unparse(sub.value) in {"self._delegate", "self.delegate"}
            ):
                return True
    return False


def _wrapper_delegates_identity(source: str) -> bool:
    for cls in _class_nodes(source, "_PayloadCappedEmbeddings"):
        model = _method_node(cls, "model")
        model_name = _method_node(cls, "model_name")
        if model is None or model_name is None:
            continue
        if _method_delegates_identity(model) and _method_delegates_identity(model_name):
            return True
    return False


def _test_has_positive_identity_compare(test: ast.expr) -> bool:
    """A live test compares ``current.embedder is embedder`` positively."""

    def walk(expr: ast.AST, negated: bool) -> bool:
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            return walk(expr.operand, not negated)
        if isinstance(expr, ast.BoolOp):
            return any(walk(value, negated) for value in expr.values)
        if (
            isinstance(expr, ast.Compare)
            and not negated
            and len(expr.ops) == 1
            and isinstance(expr.ops[0], ast.Is)
        ):
            sides = {
                ast.unparse(expr.left),
                ast.unparse(expr.comparators[0]),
            }
            return sides == {"current.embedder", "embedder"}
        return False

    return walk(test, False)


def _body_returns_current(body: list[ast.stmt]) -> bool:
    for stmt in body:
        for node in _walk_live(stmt):
            if (
                isinstance(node, ast.Return)
                and isinstance(node.value, ast.Name)
                and node.value.id == "current"
            ):
                return True
    return False


def _fallback_keyed_by_embedder(source: str) -> bool:
    func = _function_node(source, "_get_semantic_fallback_reranker")
    if func is None:
        return False
    guards = 0
    for node in _walk_live(func):
        if (
            isinstance(node, ast.If)
            and _test_has_positive_identity_compare(node.test)
            and _body_returns_current(node.body)
        ):
            guards += 1
    if guards < 2:
        return False
    construct = any(
        isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "_semantic_fallback_reranker"
            for target in node.targets
        )
        and isinstance(node.value, ast.Call)
        and _call_attr(node.value) == "AsyncSemanticReranker"
        and any(ast.unparse(arg) == "embedder" for arg in node.value.args)
        for node in _walk_live(func)
    )
    return construct


def _pool_surface_violations(source: str) -> list[str]:
    problems: list[str] = []
    for name in ("get_retrievers", "register_retrievers", "unpin_retrievers"):
        nodes = _function_nodes(source, name)
        if not nodes:
            problems.append(f"{name}: missing")
            continue
        for node in nodes:
            ok = any(
                isinstance(sub, ast.Call)
                and _call_attr(sub) == "retriever_pool_key"
                and len(sub.args) >= 2
                and ast.unparse(sub.args[0]) == "file_hash"
                and ast.unparse(sub.args[1]) == "embedder_key"
                for sub in _walk_live(node)
            )
            if not ok:
                problems.append(
                    f"{name} must derive its pool key via "
                    "retriever_pool_key(file_hash, embedder_key) (44605ab)"
                )
    return problems


def _prepare_and_build_identity_violations(source: str) -> list[str]:
    problems: list[str] = []
    for name in ("prepare_query_config_or_build", "_build_impl"):
        nodes = _function_nodes(source, name)
        if not nodes:
            problems.append(f"{name}: missing")
            continue
        for node in nodes:
            ok = any(
                isinstance(sub, ast.Call)
                and _call_attr(sub) == "_embedder_identity"
                and sub.args
                and ast.unparse(sub.args[0]) == "embedder"
                for sub in _walk_live(node)
            )
            if not ok:
                problems.append(
                    f"{name} must call _embedder_identity(embedder) (44605ab)"
                )
    for node in _function_nodes(source, "prepare_query_config_or_build"):
        ok = any(
            isinstance(sub, ast.Call)
            and _call_attr(sub) == "retriever_pool_key"
            and len(sub.args) >= 2
            and ast.unparse(sub.args[0]) == "file_hash"
            and ast.unparse(sub.args[1]) == "embedder_key"
            for sub in _walk_live(node)
        )
        if not ok:
            problems.append(
                "prepare_query_config_or_build must derive the pool key via "
                "retriever_pool_key(file_hash, embedder_key) (44605ab)"
            )
    return problems


def test_no_pool_access_uses_a_bare_file_hash_key() -> None:
    problems: list[str] = []
    for path in _SRC_ROOT.rglob("*.py"):
        rel = path.relative_to(_SRC_ROOT.parent)
        for problem in _bare_pool_key_violations(path.read_text(encoding="utf-8")):
            problems.append(f"{rel}: {problem}")
    assert not problems, (
        "Key retriever-pool access by retriever_pool_key(file_hash, "
        f"embedder_key) via the coordinator surfaced methods: {problems}"
    )


def test_retriever_pool_key_distinguishes_embedders() -> None:
    key = ResourceCoordinator.retriever_pool_key
    assert key("hash", "model-a") != key("hash", "model-b")
    assert key("hash", "model-a") != key("other", "model-a")
    assert key("hash") == "hash"


def test_pool_surfaces_share_the_pool_key_derivation() -> None:
    source = (_SRC_ROOT / "core/resource_manager.py").read_text(encoding="utf-8")
    problems = _pool_surface_violations(source)
    assert not problems, (
        "Pool surfaced methods must derive their key via retriever_pool_key: "
        f"{problems} (44605ab)"
    )


def test_prepare_and_build_share_one_embedder_identity() -> None:
    source = (_SRC_ROOT / "core/pipeline_builder.py").read_text(encoding="utf-8")
    problems = _prepare_and_build_identity_violations(source)
    assert not problems, (
        f"Pool lookup and registration must share one identity: {problems}"
    )


def test_query_cache_paths_prefer_the_pinned_config_hash() -> None:
    for rel, function_name in _PINNED_HASH_FUNCTIONS.items():
        source = (_SRC_ROOT / rel).read_text(encoding="utf-8")
        assert _uses_pinned_hash_first(source, function_name), (
            f"{rel}:{function_name} must read _config_file_hash(config) before "
            "the mutable session file_hash for query-cache keys (5f456e2)"
        )


def test_embedder_wrappers_delegate_model_identity() -> None:
    source = (_SRC_ROOT / "core/_loaders.py").read_text(encoding="utf-8")
    assert _wrapper_delegates_identity(source), (
        "_PayloadCappedEmbeddings must delegate model/model_name to its "
        "delegate, or distinct HF models share one cache bucket (751bad9)"
    )


def test_fallback_reranker_singleton_is_keyed_by_embedder() -> None:
    source = (_SRC_ROOT / "core/async_reranker.py").read_text(encoding="utf-8")
    assert _fallback_keyed_by_embedder(source), (
        "_get_semantic_fallback_reranker must rebuild when the embedder "
        "identity changes (f0aae60)"
    )


def test_gate_rejects_the_pre_fix_implementations() -> None:
    """Each reconstructed past mistake must fail its matching check."""
    # Pre-44605ab pool access and surfaced call without the embedder key.
    old_pool = textwrap.dedent(
        """
        built = coordinator.retrievers.get(file_hash)
        result = await coordinator.get_retrievers(file_hash, None)
        """
    )
    assert len(_bare_pool_key_violations(old_pool)) == 2
    # Pre-5f456e2 query-cache namespace: session re-read only, no pinned hash.
    old_cache = 'file_hash = SessionManager.get("file_hash", session_id=sid)'
    assert not _uses_pinned_hash_first(old_cache)
    # Pre-751bad9 wrapper: delegate stored, identity never delegated.
    old_wrapper = textwrap.dedent(
        """
        class _PayloadCappedEmbeddings(Embeddings):
            def __init__(self, delegate):
                self._delegate = delegate
        """
    )
    assert not _wrapper_delegates_identity(old_wrapper)
    # Pre-f0aae60 fallback singleton: built once, embedder never rechecked.
    old_fallback = textwrap.dedent(
        """
        async def _get_semantic_fallback_reranker():
            global _semantic_fallback_reranker
            if _semantic_fallback_reranker is None:
                embedder = await ModelManager.get_embedder()
                _semantic_fallback_reranker = AsyncSemanticReranker(embedder)
            return _semantic_fallback_reranker
        """
    )
    assert not _fallback_keyed_by_embedder(old_fallback)


def test_gate_rejects_alias_dead_code_and_comment_bypasses() -> None:
    """Aliases, comments, dead branches, and decoy functions cannot bypass."""
    alias_pool = textwrap.dedent(
        """
        def use(coordinator, file_hash):
            pool = coordinator.retrievers
            getter = pool.get
            getter(file_hash)
        """
    )
    assert _bare_pool_key_violations(alias_pool), "pool alias method reference bypassed"

    tainted_pool = textwrap.dedent(
        """
        def use(coordinator, file_hash):
            key = file_hash
            coordinator.retrievers.pin(key)
        """
    )
    assert _bare_pool_key_violations(tainted_pool), "bare hash local alias bypassed"

    getattr_pool = textwrap.dedent(
        """
        def use(coordinator, file_hash):
            getattr(coordinator.retrievers, "remove")(file_hash)
        """
    )
    assert _bare_pool_key_violations(getattr_pool), "getattr pool method bypassed"

    subscript_pool = textwrap.dedent(
        """
        def use(coordinator, file_hash):
            return coordinator.retrievers[file_hash]
        """
    )
    assert _bare_pool_key_violations(subscript_pool), "pool subscript bypassed"

    alias_surfaced = textwrap.dedent(
        """
        def use(coordinator, file_hash):
            getter = coordinator.get_retrievers
            return getter(file_hash, None)
        """
    )
    assert _bare_pool_key_violations(alias_surfaced), "surfaced method alias bypassed"

    getattr_surfaced = textwrap.dedent(
        """
        def use(coordinator, file_hash):
            return getattr(coordinator, "register_retrievers")(file_hash, v, b)
        """
    )
    assert _bare_pool_key_violations(getattr_surfaced), "getattr surfaced bypassed"

    clean_pool = textwrap.dedent(
        """
        def use(coordinator, file_hash, embedder_key):
            key = coordinator.retriever_pool_key(file_hash, embedder_key)
            coordinator.retrievers.get(key)
            coordinator.get_retrievers(file_hash, None, embedder_key=embedder_key)
        """
    )
    assert _bare_pool_key_violations(clean_pool) == [], "clean call flagged"

    dead_branch_pool = textwrap.dedent(
        """
        def use(coordinator, file_hash):
            if False:
                coordinator.retrievers.get(file_hash)
        """
    )
    assert _bare_pool_key_violations(dead_branch_pool) == [], "dead branch flagged"

    decoy_pinned = textwrap.dedent(
        """
        def other(config, sid):
            file_hash = _config_file_hash(config) or SessionManager.get(
                "file_hash", session_id=sid
            )
            return file_hash

        def preprocess(config, sid):
            file_hash = SessionManager.get("file_hash", session_id=sid)
            return file_hash
        """
    )
    assert not _uses_pinned_hash_first(decoy_pinned, "preprocess"), (
        "decoy function satisfied pinned-first check"
    )

    commented_pinned = textwrap.dedent(
        """
        def preprocess(config, sid):
            # file_hash = _config_file_hash(config) or SessionManager.get("file_hash", session_id=sid)
            file_hash = SessionManager.get("file_hash", session_id=sid)
            return file_hash
        """
    )
    assert not _uses_pinned_hash_first(commented_pinned, "preprocess"), (
        "comment satisfied pinned-first check"
    )

    dead_pinned = textwrap.dedent(
        """
        def preprocess(config, sid):
            if False:
                file_hash = _config_file_hash(config) or SessionManager.get(
                    "file_hash", session_id=sid
                )
            file_hash = SessionManager.get("file_hash", session_id=sid)
            return file_hash
        """
    )
    assert not _uses_pinned_hash_first(dead_pinned, "preprocess"), (
        "dead branch satisfied pinned-first check"
    )

    inverted_pinned = textwrap.dedent(
        """
        def preprocess(config, sid):
            file_hash = SessionManager.get("file_hash", session_id=sid) or _config_file_hash(config)
            return file_hash
        """
    )
    assert not _uses_pinned_hash_first(inverted_pinned, "preprocess"), (
        "session-first precedence passed"
    )

    decoy_wrapper = textwrap.dedent(
        """
        class _PayloadCappedEmbeddings(Embeddings):
            def model(self):
                # return model_identity(self._delegate)
                return None
            def model_name(self):
                return None
        """
    )
    assert not _wrapper_delegates_identity(decoy_wrapper), (
        "comment satisfied wrapper delegation"
    )

    dead_wrapper = textwrap.dedent(
        """
        class _PayloadCappedEmbeddings(Embeddings):
            def model(self):
                if False:
                    return model_identity(self._delegate)
                return None
            def model_name(self):
                return model_identity(self._delegate)
        """
    )
    assert not _wrapper_delegates_identity(dead_wrapper), (
        "dead branch satisfied wrapper delegation"
    )

    value_wrapper = textwrap.dedent(
        """
        class _PayloadCappedEmbeddings(Embeddings):
            @property
            def model(self):
                return model_identity(self._delegate) or None
            @property
            def model_name(self):
                return self._delegate.model_name
        """
    )
    assert _wrapper_delegates_identity(value_wrapper), "clean wrapper flagged"

    commented_fallback = textwrap.dedent(
        """
        async def _get_semantic_fallback_reranker():
            global _semantic_fallback_reranker
            embedder = await ModelManager.get_embedder()
            current = _semantic_fallback_reranker
            # if current is not None and current.embedder is embedder:
            #     return current
            _semantic_fallback_reranker = AsyncSemanticReranker(embedder)
            return _semantic_fallback_reranker
        """
    )
    assert not _fallback_keyed_by_embedder(commented_fallback), (
        "comment satisfied fallback embedder key"
    )

    non_returning_fallback = textwrap.dedent(
        """
        async def _get_semantic_fallback_reranker():
            global _semantic_fallback_reranker
            embedder = await ModelManager.get_embedder()
            current = _semantic_fallback_reranker
            if current is not None and current.embedder is embedder:
                logger.info("reuse")
            if current is not None and current.embedder is embedder:
                logger.info("reuse again")
            _semantic_fallback_reranker = AsyncSemanticReranker(embedder)
            return _semantic_fallback_reranker
        """
    )
    assert not _fallback_keyed_by_embedder(non_returning_fallback), (
        "non-returning identity test accepted"
    )

    commented_surface = textwrap.dedent(
        """
        class Coordinator:
            async def get_retrievers(self, file_hash, build_fn, embedder_key=None):
                # key = self.retriever_pool_key(file_hash, embedder_key)
                return None
        """
    )
    assert _pool_surface_violations(commented_surface), (
        "comment satisfied pool surface key"
    )

    count_bypass_identity = textwrap.dedent(
        """
        def prepare_query_config_or_build(embedder):
            _embedder_identity(embedder)
            _embedder_identity(embedder)

        def _build_impl(embedder):
            pass
        """
    )
    assert _prepare_and_build_identity_violations(count_bypass_identity), (
        "two calls in one function bypassed prepare/build identity check"
    )


def test_gate_rejects_real_pre_fix_commit_snapshots() -> None:
    """Prove each check fails on the real pre-fix history snapshot."""

    def show(spec: str) -> str:
        return subprocess.check_output(
            ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
        )

    pre_pool = show("44605ab^:src/core/resource_manager.py")
    assert _bare_pool_key_violations(pre_pool), (
        "pre-44605ab resource_manager passed pool key check"
    )
    assert _pool_surface_violations(pre_pool), (
        "pre-44605ab resource_manager passed pool surface check"
    )

    for rel, function_name in _PINNED_HASH_FUNCTIONS.items():
        pre_cache = show(f"5f456e2^:src/{rel}")
        assert not _uses_pinned_hash_first(pre_cache, function_name), (
            f"pre-5f456e2 {rel}:{function_name} passed pinned-first check"
        )

    pre_wrapper = show("751bad9^:src/core/_loaders.py")
    assert not _wrapper_delegates_identity(pre_wrapper), (
        "pre-751bad9 wrapper passed delegation check"
    )

    pre_fallback = show("f0aae60^:src/core/async_reranker.py")
    assert not _fallback_keyed_by_embedder(pre_fallback), (
        "pre-f0aae60 fallback singleton passed embedder key check"
    )
