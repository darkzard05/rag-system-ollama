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
``extend`` — the errors-list pattern asserted later, e.g.
``test_session_manager_concurrency``) is a swallow site and fails the run.
The detector is proven non-vacuous on synthetic snippets (a log swallow is
flagged; skip/collect are spared) and proof-flagged against the real
``f680826`` pre-fix source (exactly the three sites).
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"

_BROAD = frozenset({"Exception", "BaseException"})
_STOP_CALLS = frozenset({"skipTest", "skip", "fail"})
_COLLECT_CALLS = frozenset({"append", "extend"})


def _catches_broad(handler: ast.ExceptHandler) -> bool:
    t = handler.type
    if t is None:  # bare except:
        return True
    if isinstance(t, ast.Name):
        return t.id in _BROAD
    if isinstance(t, ast.Tuple):
        return any(isinstance(e, ast.Name) and e.id in _BROAD for e in t.elts)
    return False


def _detect_swallow_sites(source: str) -> list[tuple[int, int]]:
    """Return ``(try_line, handler_line)`` for every assertion-swallow handler.

    A handler swallows when it catches a broad exception, the try body asserts,
    and the handler neither re-raises, skips/fails, nor collects into a list
    (the collected-errors pattern is asserted later, so it can still fail).
    """
    tree = ast.parse(source)
    hits: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        # Only the try BODY matters: an assert inside the handler re-fails, so
        # that is not a swallow.
        if not any(
            isinstance(n, ast.Assert) for stmt in node.body for n in ast.walk(stmt)
        ):
            continue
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
            if _COLLECT_CALLS.intersection(calls):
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
