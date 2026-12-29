"""Gate: no test may swallow its own assertion failures.

A broad ``except Exception`` handler around a test body turns every failed
assertion into a logged warning, so the test can never fail.
``tests/integration/test_rag_integration.py`` shipped exactly that shape three
times: ``test_retrieval_top_k`` and ``test_response_generation_basic`` asserted
``retrieve_documents`` / ``generate_response`` — methods removed in ``bda6f8b``
— and the swallow hid the resulting ``AssertionError``; ``test_document_chunking``
wrapped a MagicMock-embedder build in a "semi-passed" swallow that could never
verify chunking. The repo has removed vacuous/dead tests repeatedly
(``8250c93``, ``f680826``, ``36aca22``, ``7214948``, ``1da401d``, ``95b297f``),
but nothing stopped the swallow shape from coming back.

The gate AST-scans every test file: a broad-except handler whose try BODY
asserts and that neither re-raises, skips/fails, nor collects (``append`` /
``extend`` followed by an assertion later in the same function — the
errors-list pattern, e.g. ``test_session_manager_concurrency``) is a swallow
site and fails the run.

A name-literal audit found the bypass shapes the first detector missed, so the
scan now treats ``assert*`` calls (``self.assertEqual``,
``np.testing.assert_allclose``) as assertions, treats ``AssertionError`` and
exception-group catches as broad, covers ``try*``/``except*``, and only
exempts a collect handler when the enclosing function actually asserts after
the try. The detector is proven non-vacuous on synthetic snippets (a log
swallow and every bypass shape are flagged; skip and collect-then-assert are
spared) and proof-flagged against the real ``f680826`` pre-fix source (exactly
the three sites).
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"

_BROAD = frozenset(
    {
        "Exception",
        "BaseException",
        "AssertionError",
        "ExceptionGroup",
        "BaseExceptionGroup",
    }
)
_STOP_CALLS = frozenset({"skipTest", "skip", "fail", "xfail"})
_COLLECT_CALLS = frozenset({"append", "extend"})
_TRY_TYPES: tuple[type[ast.AST], ...] = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)


def _catches_broad(handler: ast.ExceptHandler) -> bool:
    t = handler.type
    if t is None:  # bare except:
        return True
    if isinstance(t, ast.Name):
        return t.id in _BROAD
    if isinstance(t, ast.Tuple):
        return any(isinstance(e, ast.Name) and e.id in _BROAD for e in t.elts)
    return False


def _is_assertion_node(node: ast.AST) -> bool:
    """True for an ``assert`` statement or a unittest/pytest assertion call.

    ``self.assertEqual(...)`` / ``np.testing.assert_allclose(...)`` raise
    ``AssertionError`` just like the ``assert`` keyword, so a broad handler
    around them swallows the failure in the same way. A call whose
    attribute or bare name starts with ``assert`` is treated as an assertion
    (``isinstance`` helpers are named ``assert*`` too by convention).
    """
    if isinstance(node, ast.Assert):
        return True
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute):
            return func.attr.startswith("assert")
        if isinstance(func, ast.Name):
            return func.id.startswith("assert")
    return False


def _try_body_asserts(body: list[ast.stmt]) -> bool:
    return any(_is_assertion_node(n) for stmt in body for n in ast.walk(stmt))


def _collect_receivers(handler: ast.ExceptHandler) -> list[ast.AST]:
    """Receivers of ``append``/``extend`` calls inside the handler."""
    receivers: list[ast.AST] = []
    for n in ast.walk(handler):
        if isinstance(n, ast.Call):
            func = n.func
            if isinstance(func, ast.Attribute) and func.attr in _COLLECT_CALLS:
                receivers.append(func.value)
    return receivers


def _parameter_names(scope: ast.AST) -> set[str]:
    if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return set()
    args = scope.args
    names = [arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    if args.vararg is not None:
        names.append(args.vararg.arg)
    if args.kwarg is not None:
        names.append(args.kwarg.arg)
    return set(names)


def _is_shared_collector(receivers: list[ast.AST], scope: ast.AST) -> bool:
    """True when the handler appends into a parameter list passed by caller.

    Helper threads/functions receive an ``errors`` list, append failures, and
    the caller asserts ``not errors`` after joining — the concurrency test
    pattern in ``test_session_manager_concurrency``. That shared list is the
    legitimate collect pattern even though the assertion lives in the caller.
    """
    params = _parameter_names(scope)
    return any(
        isinstance(receiver, ast.Name) and receiver.id in params
        for receiver in receivers
    )


def _assertion_lines_in(scope: ast.AST) -> list[int]:
    """Line numbers of assertions in ``scope`` outside nested functions."""
    lines: list[int] = []

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if _is_assertion_node(child):
                lines.append(child.lineno)
            visit(child)

    visit(scope)
    return sorted(lines)


def _has_later_assertion(node: ast.AST, assertion_lines: list[int]) -> bool:
    end = getattr(node, "end_lineno", node.lineno)
    return any(line > end for line in assertion_lines)


def _enclosing_function(
    node: ast.AST, parents: dict[ast.AST, ast.AST], tree: ast.Module
) -> ast.AST:
    cur: ast.AST = node
    while cur in parents:
        cur = parents[cur]
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return cur
    return tree


def _detect_swallow_sites(source: str) -> list[tuple[int, int]]:
    """Return ``(try_line, handler_line)`` for every assertion-swallow handler.

    A handler swallows when it catches a broad exception (including
    ``AssertionError`` and exception groups), the try body asserts (via the
    ``assert`` keyword or an ``assert*`` call such as ``self.assertTrue``),
    and the handler neither re-raises, skips/fails, nor collects into a list
    that is asserted after the try in the same function (the collected-errors
    pattern can still fail). An append/collect with no later assertion is not
    an exemption.
    """
    tree = ast.parse(source)
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    hits: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if not isinstance(node, _TRY_TYPES):
            continue
        # Only the try BODY matters: an assert inside the handler re-fails, so
        # that is not a swallow of the try's assertion.
        if not _try_body_asserts(node.body):
            continue
        scope = _enclosing_function(node, parents, tree)
        assertion_lines = _assertion_lines_in(scope)
        for handler in node.handlers:
            if not _catches_broad(handler):
                continue
            calls: list[str] = []
            re_raises = False
            for n in ast.walk(handler):
                if isinstance(n, ast.Raise):
                    re_raises = True
                if isinstance(n, ast.Call):
                    f = n.func
                    if isinstance(f, ast.Attribute):
                        calls.append(f.attr)
                    elif isinstance(f, ast.Name):
                        calls.append(f.id)
            if re_raises:
                continue
            if _STOP_CALLS.intersection(calls):
                continue
            receivers = _collect_receivers(handler)
            if receivers and (
                # Collecting is only safe when the test asserts afterwards
                # locally, or the list was passed in by the caller that asserts.
                _has_later_assertion(node, assertion_lines)
                or _is_shared_collector(receivers, scope)
            ):
                continue
            hits.append((node.lineno, handler.lineno))
    return hits


def test_no_assertion_swallowing_handlers_in_test_tree() -> None:
    """No test file may catch a broad exception around an assert and move on."""
    offenders: list[str] = []
    for path in sorted(TESTS.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        for try_line, handler_line in _detect_swallow_sites(source):
            offenders.append(
                f"{path.relative_to(ROOT).as_posix()}:{handler_line} "
                f"(try at {try_line})"
            )
    assert offenders == [], (
        "tests swallow their own assertion failures (broad except around an "
        "assert that neither re-raises, skips/fails, nor collects): "
        + ", ".join(offenders)
        + " — re-raise, skip, fail, or collect into a list asserted later"
    )


_SWALLOW_SNIPPET = """
def test_swallows():
    try:
        assert False, "boom"
    except Exception:
        logger.warning("ignored")
"""

_SKIP_SNIPPET = """
def test_skips():
    try:
        assert False, "boom"
    except Exception:
        self.skipTest("unavailable")
"""

_COLLECT_SNIPPET = """
def test_collects():
    errors = []
    try:
        assert False, "boom"
    except Exception as exc:
        errors.append(exc)
    assert not errors
"""


def test_detector_flags_a_log_swallow() -> None:
    """Non-vacuity: the log-only swallow shape is detected."""
    hits = _detect_swallow_sites(_SWALLOW_SNIPPET)
    assert len(hits) == 1, hits


def test_detector_spares_skip_and_collect_patterns() -> None:
    """Precision: skip and collect-then-assert handlers are not swallows."""
    assert _detect_swallow_sites(_SKIP_SNIPPET) == []
    assert _detect_swallow_sites(_COLLECT_SNIPPET) == []
    conditional_collect = """
def test_collects_then_asserts_later():
    errors = []
    try:
        assert False, "boom"
    except Exception as exc:
        errors.append(exc)
    if errors:
        assert False, errors
"""
    assert _detect_swallow_sites(conditional_collect) == []
    shared_collect = """
def worker(errors):
    try:
        assert False, "boom"
    except Exception as exc:
        errors.append(exc)
"""
    assert _detect_swallow_sites(shared_collect) == []


def test_gate_rejects_bypass_shapes_around_the_assert_keyword() -> None:
    """Equivalent swallow shapes an agent could write around the first detector."""
    shapes = {
        "unittest assert method": """
def test_swallow_method():
    try:
        self.assertEqual(1, 2)
    except Exception:
        logger.warning("ignored")
""",
        "pytest assert helper": """
def test_swallow_helper():
    try:
        np.testing.assert_allclose([1], [2])
    except Exception:
        pass
""",
        "assertion error catch": """
def test_swallow_assertion_error():
    try:
        assert False, "boom"
    except AssertionError:
        logger.warning("ignored")
""",
        "exception group catch": """
def test_swallow_group():
    try:
        assert False, "boom"
    except ExceptionGroup:
        logger.warning("ignored")
""",
        "try star handler": """
def test_swallow_star():
    try:
        assert False, "boom"
    except* Exception:
        logger.warning("ignored")
""",
        "collect with no later assert": """
def test_collect_no_assert():
    errors = []
    try:
        assert False, "boom"
    except Exception as exc:
        errors.append(exc)
""",
        "collect with assert only in another function": """
def test_collect_no_local_assert():
    errors = []
    try:
        assert False, "boom"
    except Exception as exc:
        errors.append(exc)


def test_other():
    assert True
""",
    }
    for label, snippet in shapes.items():
        assert _detect_swallow_sites(snippet), label


def test_proof_real_pre_fix_swallow_sites_are_flagged() -> None:
    """The f680826 pre-fix source has the three swallow sites the gate rejects."""
    source = subprocess.check_output(
        ["git", "show", "f680826:tests/integration/test_rag_integration.py"],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
    )
    hits = _detect_swallow_sites(source)
    assert len(hits) == 3, hits
    handler_lines = sorted(line for _try_line, line in hits)
    assert handler_lines == [185, 215, 235], handler_lines
