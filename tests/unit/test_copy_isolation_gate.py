"""Keep stored/shared objects copy-isolated at every exit boundary.

The same aliasing mistake recurred wherever state left its owner: build-state
accessors returned the live SSoT object (``966b4c2``), ``get_messages``
shallow-copied the list but aliased each message dict (``a38063b``), and the
rerankers tagged pool-shared caller Documents in place (``f0aae60``, also
``7c7d7d4``/``ac54fba`` for session/pool copies). Each fix copied at the one
exit that was noticed; the next accessor or tagging site reintroduced the
leak because nothing pinned the copy contract structurally.

This gate pins the contract per exit via AST (not substring tokens, which
comments or ``if False`` branches satisfied): SessionManager accessors return
``_copy_value``/``copy.copy``/per-dict copies with no live return of stored
state, and every rerank entry point copies documents via ``_copy_document``
before any metadata write (``doc.metadata[...] = ...``, ``del``/augmented
metadata targets, ``doc.metadata.update(...)``/``setdefault``/``pop``/
``clear``, and ``setattr(doc, "metadata", ...)``) or delegates to
``_rank_and_tag``.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import textwrap

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _ROOT / "src"
_MANAGER = "core/session/manager.py"
_RERANKER = "core/async_reranker.py"
_AUTH = "security/auth_system.py"

_FuncNode = ast.FunctionDef | ast.AsyncFunctionDef


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def _function_nodes(source: str, name: str) -> list[_FuncNode]:
    """Return every function/method node named ``name`` in ``source``."""
    return [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    ]


def _function_or_none(source: str, name: str) -> _FuncNode | None:
    nodes = _function_nodes(source, name)
    return nodes[0] if nodes else None


def _class_methods(source: str, class_name: str, method_name: str) -> list[_FuncNode]:
    """Return methods named ``method_name`` defined directly on ``class_name``."""
    methods: list[_FuncNode] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for child in node.body:
                if (
                    isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and child.name == method_name
                ):
                    methods.append(child)
    return methods


def _is_dead_test(test: ast.expr) -> bool:
    return isinstance(test, ast.Constant) and not test.value


def _walk_live(node: ast.AST) -> list[ast.AST]:
    """Walk ``node`` while skipping constant-false ``if``/``while`` branches.

    Comments never parse into AST nodes; skipping literal ``if False:`` /
    ``while 0:`` bodies closes the other dead-code loophole where a copy call
    placed in a branch that never executes would satisfy a token check.
    """
    result: list[ast.AST] = []

    def visit(current: ast.AST) -> None:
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


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _normalized_unparse(node: ast.AST) -> str:
    return _normalize(ast.unparse(node))


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _is_copy_expr(expr: ast.AST | None) -> bool:
    if not isinstance(expr, ast.Call):
        return False
    return _call_name(expr) in {
        "_copy_value",
        "_copy_value_for_write",
        "_copy_document",
        "dict",
        "list",
        "copy",
        "deepcopy",
    }


def _is_empty_container(expr: ast.AST) -> bool:
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return not expr.elts
    if isinstance(expr, ast.Dict):
        return not expr.keys
    return False


def _is_isolated_value(expr: ast.AST | None, allowed_bare: frozenset[str]) -> bool:
    if expr is None:
        return True
    if isinstance(expr, ast.Constant) and expr.value is None:
        return True
    if _is_empty_container(expr):
        return True
    if _is_copy_expr(expr):
        return True
    if isinstance(expr, ast.IfExp):
        return _is_isolated_value(expr.body, allowed_bare) and _is_isolated_value(
            expr.orelse, allowed_bare
        )
    return isinstance(expr, ast.Name) and expr.id in allowed_bare


def _value_has_copy(expr: ast.AST | None) -> bool:
    if expr is None:
        return False
    if _is_copy_expr(expr):
        return True
    if isinstance(expr, ast.ListComp) and _is_copy_expr(expr.elt):
        return True
    if isinstance(expr, ast.IfExp):
        return _value_has_copy(expr.body) or _value_has_copy(expr.orelse)
    return False


def _returns_are_isolated(
    func: ast.AST,
    allowed_bare: frozenset[str] = frozenset(),
    *,
    require_copy: bool = True,
) -> bool:
    """Every live return is a copy, ``None``/empty, or an allowed local.

    ``require_copy`` demands at least one return value actually copies.
    """
    returns = [n for n in _walk_live(func) if isinstance(n, ast.Return)]
    if not returns:
        return False
    found_copy = False
    for ret in returns:
        value = ret.value
        if not _is_isolated_value(value, allowed_bare):
            return False
        if _value_has_copy(value):
            found_copy = True
    return found_copy or not require_copy


def _live_call_fragments(func: ast.AST) -> list[str]:
    return [_normalized_unparse(n) for n in _walk_live(func) if isinstance(n, ast.Call)]


def _has_live_call_ending(func: ast.AST, fragment: str) -> bool:
    frag = _normalize(fragment)
    return any(text.endswith(frag) for text in _live_call_fragments(func))


def _has_live_call_name(func: ast.AST, name: str) -> bool:
    return any(
        isinstance(n, ast.Call) and _call_name(n) == name for n in _walk_live(func)
    )


def _has_live_statement(func: ast.AST, fragment: str) -> bool:
    frag = _normalize(fragment)
    return any(
        _normalized_unparse(n) == frag
        for n in _walk_live(func)
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return))
    )


def _live_call_lines(func: ast.AST, fragment: str) -> list[int]:
    frag = _normalize(fragment)
    return sorted(
        n.lineno
        for n in _walk_live(func)
        if isinstance(n, ast.Call) and _normalized_unparse(n).endswith(frag)
    )


def _subscript_store_lines(
    func: ast.AST, root_name: str, value_name: str | None = None
) -> list[int]:
    lines: list[int] = []
    for n in _walk_live(func):
        if isinstance(n, ast.Assign):
            targets = n.targets
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign)):
            targets = [n.target]
        else:
            continue
        for target in targets:
            if not (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and target.value.id == root_name
            ):
                continue
            if value_name is None or (
                isinstance(n.value, ast.Name) and n.value.id == value_name
            ):
                lines.append(n.lineno)
    return sorted(lines)


def _subscript_store_values(func: ast.AST, root_name: str) -> list[ast.AST]:
    values: list[ast.AST] = []
    for n in _walk_live(func):
        if isinstance(n, ast.Assign):
            targets = n.targets
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign)):
            targets = [n.target]
        else:
            continue
        if n.value is None:
            continue
        for target in targets:
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and target.value.id == root_name
            ):
                values.append(n.value)
    return values


def _has_per_item_copy_loop(func: ast.AST) -> bool:
    """A live ``for <item> in messages`` loop copies each dict and appends it."""
    for node in _walk_live(func):
        if not isinstance(node, ast.For):
            continue
        if not (isinstance(node.iter, ast.Name) and node.iter.id == "messages"):
            continue
        if not isinstance(node.target, ast.Name):
            continue
        item_var = node.target.id
        body_nodes: list[ast.AST] = []
        for stmt in node.body:
            body_nodes.extend(_walk_live(stmt))
        copies_item = any(
            isinstance(call, ast.Call)
            and _call_name(call) in {"dict", "copy", "_copy_value"}
            and call.args
            and isinstance(call.args[0], ast.Name)
            and call.args[0].id == item_var
            for call in body_nodes
        )
        appends_copy = any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "append"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "copied"
            for call in body_nodes
        )
        if copies_item and appends_copy:
            return True
    return False


def _has_return_named(func: ast.AST, name: str) -> bool:
    return any(
        isinstance(n, ast.Return)
        and isinstance(n.value, ast.Name)
        and n.value.id == name
        for n in _walk_live(func)
    )


def _doc_pool_returns_copied_entries(func: ast.AST) -> bool:
    """Every live return is an empty list or a list comp of per-entry copies."""
    returns = [n for n in _walk_live(func) if isinstance(n, ast.Return)]
    if not returns:
        return False
    found_copy = False
    for ret in returns:
        value = ret.value
        if value is None or _is_empty_container(value):
            continue
        if isinstance(value, ast.ListComp) and _is_copy_expr(value.elt):
            found_copy = True
            continue
        if isinstance(value, ast.Name) and value.id in {"pool", "entries"}:
            # Returning a caller/local name is only safe when the earlier
            # comprehension built per-entry copies; still require that path.
            continue
        return False
    return found_copy


_METADATA_MUTATION_METHODS = frozenset(
    {"update", "setdefault", "pop", "clear", "popitem"}
)


def _is_metadata_container(expr: ast.AST) -> bool:
    return isinstance(expr, ast.Attribute) and expr.attr == "metadata"


def _is_metadata_target(node: ast.AST) -> bool:
    if _is_metadata_container(node):
        return True
    if isinstance(node, ast.Subscript):
        return _is_metadata_container(node.value)
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_is_metadata_target(elt) for elt in node.elts)
    return False


def _is_metadata_mutation_call(node: ast.Call) -> bool:
    call_func = node.func
    attr_mutation = (
        isinstance(call_func, ast.Attribute)
        and call_func.attr in _METADATA_MUTATION_METHODS
    )
    direct_metadata = attr_mutation and _is_metadata_container(call_func.value)
    vars_metadata = (
        attr_mutation
        and isinstance(call_func.value, ast.Call)
        and isinstance(call_func.value.func, ast.Name)
        and call_func.value.func.id == "vars"
    )
    setattr_metadata = (
        isinstance(call_func, ast.Name)
        and call_func.id == "setattr"
        and len(node.args) >= 3
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "metadata"
    )
    return bool(direct_metadata or vars_metadata or setattr_metadata)


def _metadata_write_lines(func: ast.AST) -> list[int]:
    """Line numbers of every live metadata mutation form in ``func``."""
    lines: list[int] = []
    for node in _walk_live(func):
        if isinstance(node, ast.Assign):
            if any(_is_metadata_target(t) for t in node.targets):
                lines.append(node.lineno)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            if _is_metadata_target(node.target):
                lines.append(node.lineno)
        elif isinstance(node, ast.Delete):
            if any(_is_metadata_target(t) for t in node.targets):
                lines.append(node.lineno)
        elif isinstance(node, ast.Call) and _is_metadata_mutation_call(node):
            lines.append(node.lineno)
    return sorted(set(lines))


def _copy_document_lines(func: ast.AST) -> list[int]:
    return sorted(
        n.lineno
        for n in _walk_live(func)
        if isinstance(n, ast.Call) and _call_name(n) == "_copy_document"
    )


def _copies_before_tagging_node(func: ast.AST) -> bool:
    """Live ``_copy_document`` must precede every live metadata mutation."""
    write_lines = _metadata_write_lines(func)
    copy_lines = _copy_document_lines(func)
    if not copy_lines:
        return False
    if not write_lines:
        return True
    return min(copy_lines) < min(write_lines)


def _copies_before_tagging(segment: str) -> bool:
    """String entry point (a function definition or extracted segment)."""
    tree = ast.parse(textwrap.dedent(segment))
    return _copies_before_tagging_node(tree)


def _accessor_copy_problems(source: str) -> list[str]:
    """Problems with SessionManager read-accessor copy contracts."""
    problems: list[str] = []
    simple = {
        "get": ("_copy_value(state[key])", frozenset({"default"})),
        "get_build_state": ("copy.copy(build)", frozenset()),
        "init_build_state": ("copy.copy(build)", frozenset()),
        "update_build_state": ("copy.copy(build)", frozenset()),
        "finalize_build_state": ("copy.copy(stored)", frozenset()),
    }
    for name, (required_call, allowed_bare) in simple.items():
        node = _function_or_none(source, name)
        if node is None:
            problems.append(f"SessionManager.{name} missing")
            continue
        if not _has_live_call_ending(node, required_call):
            problems.append(
                f"SessionManager.{name} lacks live {required_call} copy call"
            )
        if not _returns_are_isolated(node, allowed_bare=allowed_bare):
            problems.append(f"SessionManager.{name} returns stored state")
    msgs = _function_or_none(source, "get_messages")
    if msgs is None:
        problems.append("SessionManager.get_messages missing")
    else:
        if not _returns_are_isolated(
            msgs,
            allowed_bare=frozenset({"messages", "copied"}),
            require_copy=False,
        ):
            problems.append("SessionManager.get_messages returns stored state")
        if not _has_per_item_copy_loop(msgs):
            problems.append("SessionManager.get_messages lacks per-dict copy loop")
        if not _has_return_named(msgs, "copied"):
            problems.append("SessionManager.get_messages does not return copied list")
    pool = _function_or_none(source, "get_doc_pool")
    if pool is None:
        problems.append("SessionManager.get_doc_pool missing")
    elif not _doc_pool_returns_copied_entries(pool):
        problems.append("SessionManager.get_doc_pool returns live entries")
    return problems


def _rerank_copy_problems(source: str) -> list[str]:
    """Problems with reranker input-copy / metadata-tagging contracts."""
    problems: list[str] = []
    tagger_nodes = _function_nodes(source, "_rank_and_tag")
    if not tagger_nodes:
        problems.append("_rank_and_tag missing")
    for node in tagger_nodes:
        if not _copies_before_tagging_node(node):
            problems.append("_rank_and_tag tags caller Documents in place (f0aae60)")
    for node in _function_nodes(source, "rerank"):
        if not (
            _copies_before_tagging_node(node)
            or _has_live_call_name(node, "_rank_and_tag")
        ):
            problems.append(
                "a rerank entry point tags caller Documents without copying or "
                "delegating to _rank_and_tag (f0aae60)"
            )
    semantic = _class_methods(source, "AsyncSemanticReranker", "rerank")
    if not semantic:
        problems.append("AsyncSemanticReranker.rerank missing")
    for node in semantic:
        if not _copies_before_tagging_node(node):
            problems.append(
                "AsyncSemanticReranker.rerank must _copy_document inputs before "
                "tagging (f0aae60)"
            )
    return problems


def _session_write_problems(source: str) -> list[str]:
    """Problems with SessionManager write paths copying caller containers."""
    problems: list[str] = []
    set_node = _function_or_none(source, "set")
    if set_node is None:
        problems.append("SessionManager.set missing")
    else:
        copy_lines = _live_call_lines(set_node, "_copy_value_for_write(v)")
        store_lines = _subscript_store_lines(set_node, "state", "v")
        if not copy_lines or not store_lines or min(copy_lines) >= min(store_lines):
            problems.append(
                "SessionManager.set stores caller containers uncopied (5b9e9f1)"
            )
    doc_node = _function_or_none(source, "add_doc_to_pool")
    if doc_node is None:
        problems.append("SessionManager.add_doc_to_pool missing")
    else:
        copy_lines = _live_call_lines(doc_node, "_copy_value_for_write(entry)")
        store_lines = _subscript_store_lines(doc_node, "pool", "stored")
        if not copy_lines or not store_lines or min(copy_lines) >= min(store_lines):
            problems.append("add_doc_to_pool stores entry uncopied")
        if not _has_live_statement(doc_node, "return dict(stored)"):
            problems.append("add_doc_to_pool returns live stored dict")
    msg_node = _function_or_none(source, "add_message")
    if msg_node is None:
        problems.append("SessionManager.add_message missing")
    else:
        for token in (
            "kwargs[key] = [dict(v) if type(v) is dict else v for v in value]",
            "kwargs[key] = dict(value)",
        ):
            if not _has_live_statement(msg_node, token):
                problems.append(f"add_message lacks live copy store: {token}")
    return problems


def _auth_copy_problems(source: str) -> list[str]:
    node = _function_or_none(source, "get_session")
    if node is None:
        return ["AuthenticationManager.get_session missing"]
    problems: list[str] = []
    if not _has_live_call_ending(node, "copy.copy(session)"):
        problems.append("get_session lacks live copy.copy(session) call")
    if not _returns_are_isolated(node):
        problems.append("get_session returns live session")
    return problems


def _emb_cache_copy_problems(source: str) -> list[str]:
    problems: list[str] = []
    get_node = _function_or_none(source, "_get_cached_emb")
    if get_node is None:
        problems.append("_get_cached_emb missing")
    else:
        if not _has_live_call_ending(get_node, "list(_doc_emb_cache[h])"):
            problems.append("_get_cached_emb lacks live list(_doc_emb_cache[h]) copy")
        if not _returns_are_isolated(get_node):
            problems.append("_get_cached_emb returns cached list alias")
    set_node = _function_or_none(source, "_set_cached_emb")
    if set_node is None:
        problems.append("_set_cached_emb missing")
    else:
        if not _has_live_statement(set_node, "_doc_emb_cache[h] = list(vec)"):
            problems.append("_set_cached_emb lacks live list(vec) store")
        values = _subscript_store_values(set_node, "_doc_emb_cache")
        if not values or not all(_is_copy_expr(v) for v in values):
            problems.append("_set_cached_emb stores caller vector alias")
    return problems


def test_session_accessors_return_copies_not_stored_state() -> None:
    """Reads leave the owner as copies (966b4c2/a38063b contracts, AST-checked)."""
    source = (_SRC_ROOT / _MANAGER).read_text(encoding="utf-8")
    assert _accessor_copy_problems(source) == []


def test_rerank_entry_points_copy_documents_before_tagging() -> None:
    """Every rerank path copies inputs before tagging (f0aae60, AST-checked)."""
    source = (_SRC_ROOT / _RERANKER).read_text(encoding="utf-8")
    assert _rerank_copy_problems(source) == []


def test_gate_rejects_the_pre_fix_exits() -> None:
    """Each reconstructed past leak must fail its matching check."""
    old_messages = textwrap.dedent(
        """
        def get_messages(cls, session_id=None):
            return cls.get("messages", [], session_id=session_id)
        """
    )
    msgs_node = _function_or_none(old_messages, "get_messages")
    assert msgs_node is not None
    assert not _has_per_item_copy_loop(msgs_node)

    old_init = textwrap.dedent(
        """
        def init_build_state(cls, file_name, file_hash=""):
            build = initial_build_state(file_name, file_hash)
            st["build_state"] = build
            return build
        """
    )
    init_node = _function_or_none(old_init, "init_build_state")
    assert init_node is not None
    assert not _returns_are_isolated(init_node)
    assert not _has_live_call_ending(init_node, "copy.copy(build)")

    old_tagger = textwrap.dedent(
        """
        def _rank_and_tag(pairs, top_k):
            ranked = sorted(pairs, key=lambda item: item[1], reverse=True)[:top_k]
            ranked_docs = [doc for doc, _ in ranked]
            for doc, score in zip(ranked_docs, ranked_scores):
                doc.metadata["rerank_score"] = score
            return ranked_docs, ranked_scores
        """
    )
    assert not _copies_before_tagging(old_tagger)


def test_gate_rejects_bypass_shapes_around_token_checks() -> None:
    """Comments, dead branches, and alternate metadata writes cannot bypass."""
    commented_auth = textwrap.dedent(
        """
        def get_session(self, session_id):
            # return copy.copy(session)
            return session
        """
    )
    assert _auth_copy_problems(commented_auth), "comment satisfied auth copy check"

    dead_branch_accessor = textwrap.dedent(
        """
        def init_build_state(cls, file_name, file_hash=""):
            if False:
                return copy.copy(build)
            build = initial_build_state(file_name, file_hash)
            return build
        """
    )
    node = _function_or_none(dead_branch_accessor, "init_build_state")
    assert node is not None
    assert not _returns_are_isolated(node), "dead-branch copy satisfied return check"

    commented_write = textwrap.dedent(
        """
        def add_message(cls, role, content, **kwargs):
            # kwargs[key] = dict(value)
            pass
        """
    )
    msg_node = _function_or_none(commented_write, "add_message")
    assert msg_node is not None
    assert not _has_live_statement(msg_node, "kwargs[key] = dict(value)"), (
        "comment satisfied live statement check"
    )

    raw_emb_store = textwrap.dedent(
        """
        def _set_cached_emb(text, vec, model="", text_hash=None):
            # _doc_emb_cache[h] = list(vec)
            _doc_emb_cache[h] = vec
        """
    )
    set_node = _function_or_none(raw_emb_store, "_set_cached_emb")
    assert set_node is not None
    assert _emb_cache_copy_problems(raw_emb_store)
    assert not all(
        _is_copy_expr(v) for v in _subscript_store_values(set_node, "_doc_emb_cache")
    ), "raw vector store passed the copy check"

    update_bypass = textwrap.dedent(
        """
        def _rank_and_tag(pairs, top_k):
            ranked_docs = [doc for doc, _ in pairs]
            for doc, score in pairs:
                doc.metadata.update({"rerank_score": score})
            return ranked_docs, []
        """
    )
    assert not _copies_before_tagging(update_bypass), "metadata.update bypassed"

    setattr_bypass = textwrap.dedent(
        """
        def _rank_and_tag(pairs, top_k):
            ranked_docs = [doc for doc, _ in pairs]
            for doc, score in pairs:
                setattr(doc, "metadata", {**doc.metadata, "rerank_score": score})
            return ranked_docs, []
        """
    )
    assert not _copies_before_tagging(setattr_bypass), "setattr metadata bypassed"

    dead_copy_then_update = textwrap.dedent(
        """
        def _rank_and_tag(pairs, top_k):
            if False:
                ranked_docs = [_copy_document(doc) for doc, _ in pairs]
            ranked_docs = [doc for doc, _ in pairs]
            for doc, score in pairs:
                doc.metadata.update({"rerank_score": score})
            return ranked_docs, []
        """
    )
    assert not _copies_before_tagging(dead_copy_then_update), (
        "dead-branch _copy_document bypassed"
    )

    shallow_pool = textwrap.dedent(
        """
        def get_doc_pool(cls, session_id=None):
            return list(pool.values())
        """
    )
    pool_node = _function_or_none(shallow_pool, "get_doc_pool")
    assert pool_node is not None
    assert not _doc_pool_returns_copied_entries(pool_node), "shallow pool copy passed"


def test_session_write_paths_copy_caller_containers() -> None:
    """Writes copy caller containers in (5b9e9f1/568f8c5/4aeda7b contracts)."""
    source = (_SRC_ROOT / _MANAGER).read_text(encoding="utf-8")
    assert _session_write_problems(source) == []


def test_auth_get_session_returns_copy() -> None:
    """AuthenticationManager.get_session returns a copy (cd9b669)."""
    source = (_SRC_ROOT / _AUTH).read_text(encoding="utf-8")
    assert _auth_copy_problems(source) == []


def test_rerank_embedding_cache_copies_vectors_both_ways() -> None:
    """Document embedding cache copies vectors on read and write (49eec61)."""
    source = (_SRC_ROOT / _RERANKER).read_text(encoding="utf-8")
    assert _emb_cache_copy_problems(source) == []


def test_gate_rejects_pre_fix_write_auth_and_cache_boundaries() -> None:
    """Prove each widened check fails on the real pre-fix commit snapshot."""
    pre_set = _git_show("5b9e9f1^:src/core/session/manager.py")
    assert _session_write_problems(pre_set), "pre-fix set passed write check"

    pre_add = _git_show("568f8c5^:src/core/session/manager.py")
    assert _session_write_problems(pre_add), "pre-fix add_message passed write check"

    pre_auth = _git_show("cd9b669^:src/security/auth_system.py")
    assert _auth_copy_problems(pre_auth), "pre-fix get_session passed auth check"

    pre_emb = _git_show("49eec61^:src/core/async_reranker.py")
    assert _emb_cache_copy_problems(pre_emb), "pre-fix emb cache passed cache check"
