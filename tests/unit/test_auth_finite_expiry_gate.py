"""Validate numeric auth expiries through one finite-number check.

Expiry validation drifted across four boundaries: API-key ``expires_in``
(``a026c35``, ``2eae3d9``), JWT ``exp`` (``4b92bd1``), and persisted session
state (``61c2075``). Inline ``isinstance`` checks missed NaN/Infinity, and a
non-finite deadline compares False against ``time.time()``, so the token never
expired (or raised on a huge int). ``_is_finite_number`` is now the only finite
check; this gate fails any other ``math.isfinite`` call in the module.
"""

from __future__ import annotations

import ast
import pathlib
import textwrap
import time

from security.auth_system import Token, _is_finite_number, _valid_expires_in

_SOURCE = (
    pathlib.Path(__file__).resolve().parents[2] / "src" / "security" / "auth_system.py"
)
_HELPER = "_is_finite_number"


class _FiniteCallVisitor(ast.NodeVisitor):
    """Collect ``math.isfinite`` calls outside the shared helper."""

    def __init__(self) -> None:
        self._functions: list[str] = []
        self.problems: list[str] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._functions.append(node.name)
        self.generic_visit(node)
        self._functions.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "math"
            and func.attr == "isfinite"
        ):
            owner = self._functions[-1] if self._functions else "<module>"
            if owner != _HELPER:
                self.problems.append(f"{owner}:{node.lineno} calls math.isfinite")
        self.generic_visit(node)


def _finite_violations(source: str) -> list[str]:
    visitor = _FiniteCallVisitor()
    visitor.visit(ast.parse(source))
    return visitor.problems


def test_only_the_shared_helper_checks_finiteness() -> None:
    problems = _finite_violations(_SOURCE.read_text(encoding="utf-8"))
    assert not problems, (
        "Validate auth expiries with _is_finite_number(...) instead of an "
        f"inline math.isfinite check: {problems}"
    )


def test_every_expiry_boundary_uses_the_helper() -> None:
    source = _SOURCE.read_text(encoding="utf-8")
    assert "_is_finite_number(exp)" in source
    assert "_is_finite_number(value)" in source
    assert "_is_finite_number(expires_in, strictly_positive=True)" in source
    assert "_is_finite_number(self.expires_at)" in source


def test_helper_rejects_non_numbers_and_non_finite_values() -> None:
    for value in (None, True, "10", float("nan"), float("inf"), float("-inf")):
        assert _is_finite_number(value) is False, value
    huge = 10**400  # math.isfinite raises OverflowError; must be rejected
    assert _is_finite_number(huge) is False
    assert _is_finite_number(5) is True
    assert _is_finite_number(5.0) is True


def test_helper_positive_variant_rejects_zero_and_negatives() -> None:
    for value in (0, 0.0, -1, -0.5):
        assert _is_finite_number(value, strictly_positive=True) is False
    assert _is_finite_number(1, strictly_positive=True) is True


def test_valid_expires_in_uses_the_helper() -> None:
    assert _valid_expires_in(None) is True
    assert _valid_expires_in(10) is True
    for value in (0, -1, float("nan"), float("inf"), True, "10"):
        assert _valid_expires_in(value) is False, value


def test_non_finite_token_deadlines_are_expired() -> None:
    assert Token(expires_at=float("nan")).is_expired() is True
    assert Token(expires_at=float("inf")).is_expired() is True
    assert Token(expires_at=time.time() + 60).is_expired() is False
    assert Token(expires_at=None).is_expired() is False


def test_gate_rejects_the_pre_fix_implementations() -> None:
    old_jwt = textwrap.dedent(
        """
        def verify_token(payload):
            exp = payload.get("exp")
            if (
                isinstance(exp, bool)
                or not isinstance(exp, (int, float))
                or not math.isfinite(exp)
            ):
                return None
            return payload
        """
    )
    old_expires = textwrap.dedent(
        """
        def _valid_expires_in(expires_in):
            return math.isfinite(expires_in) and expires_in > 0
        """
    )
    assert _finite_violations(old_jwt)
    assert _finite_violations(old_expires)
