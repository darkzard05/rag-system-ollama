"""The committed OpenAPI schema matches the live app, byte for byte.

docs/api/openapi.json drifted from the app schema because regeneration was
a remember-to-run step: ``cf4cecd`` had to regenerate a stale spec that was
missing the /api/v1/login, /api/v1/logout and /api/v1/pdf/{file_hash} paths
and the LoginRequest/LogoutRequest/TokenResponse schemas (its parent
artifact contains zero occurrences of /api/v1/login). The endpoint commits
since then complied, but nothing failed when the step was skipped — and
this gate caught live drift the moment the reachability fix made
``ollama_reachable`` a required wire field.

The gate calls the generator itself
(``scripts/maintenance/export_openapi.py::render_openapi_text``) so the
serialization contract cannot fork between script and check, and compares
the committed bytes exactly.
"""

from __future__ import annotations

import importlib.util
import logging
import pathlib
import subprocess
from typing import Any

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_OUTPUT = _ROOT / "docs" / "api" / "openapi.json"
_EXPORTER = _ROOT / "scripts" / "maintenance" / "export_openapi.py"


def _load_exporter():
    """Load the export script as a module, restoring global logging state.

    The script disables logging at import time (stdout hygiene when run as
    a command); the gate must not leave that side effect on the rest of the
    test session.
    """
    spec = importlib.util.spec_from_file_location(
        "_openapi_exporter_under_test", _EXPORTER
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        logging.disable(logging.NOTSET)
    return module


def _assert_no_drift(exporter: Any) -> None:
    committed = _OUTPUT.read_text(encoding="utf-8")
    generated = exporter.render_openapi_text()
    assert committed == generated, (
        "docs/api/openapi.json drifted from the live app schema; regenerate "
        "with `python scripts/maintenance/export_openapi.py` and commit the "
        "result in the same change as the schema edit"
    )


def test_committed_openapi_matches_the_generated_schema() -> None:
    _assert_no_drift(_load_exporter())


def test_gate_is_not_vacuous_on_a_one_byte_difference(monkeypatch) -> None:
    """A schema change without regeneration must fail the comparison."""
    exporter = _load_exporter()
    committed = _OUTPUT.read_text(encoding="utf-8")
    monkeypatch.setattr(exporter, "render_openapi_text", lambda: committed + " ")
    with pytest.raises(AssertionError):
        _assert_no_drift(exporter)


def test_proof_the_real_drift_missed_shipped_paths() -> None:
    """The cf4cecd stale spec lacked a shipped path; the current one has it."""
    stale = subprocess.check_output(
        ["git", "show", "cf4cecd^:docs/api/openapi.json"],
        cwd=_ROOT,
        text=True,
        encoding="utf-8",
    )
    assert "/api/v1/login" not in stale
    current = _OUTPUT.read_text(encoding="utf-8")
    assert "/api/v1/login" in current
