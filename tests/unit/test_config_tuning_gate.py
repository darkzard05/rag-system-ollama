"""Tuned config knobs must agree across config.py, config.yml, and .env.example.

Two incidents shipped the same class — a tuned knob lived in three layers
(``common.config`` fallback defaults, ``config.yml``, ``.env.example``) and a
stale copy in a lower layer silently won:

- ``1d8fea4``: ``config.yml`` ``timeout: 120`` cut long generations with
  ``httpx.ReadTimeout`` mid-stream (raised to 300). The ``config.py`` fallback
  kept the known-bad 120, so a config missing the key resurrected it.
- ``ef8c2cd``: ``.env.example`` ``OLLAMA_KEEP_ALIVE=10m`` overrode the tuned
  ``config.yml`` ``30m`` because env vars take precedence; the idle model
  expired and the next query paid a 12.6s TTFT. The commit itself noted
  "No test reads the example value". The ``config.py`` fallback kept
  ``"5m"`` — the value ``config.yml``'s own comment calls a 12-22s cold-load
  trap — and the ``ollama_num_predict`` fallback kept 4096 against the tuned
  2048 in both config.yml and the example.

This gate pins the three-layer agreement for the pinned knobs: the
``config.py`` ``_models_config.get()`` fallback must equal the ``config.yml``
value, and any ``.env.example`` entry for a pinned knob must equal the
``config.yml`` value. Proof: the detector fails on the real ``ef8c2cd^``
example (10m) and the pre-fix ``config.py`` (120/5m/4096).
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
from typing import Any

import yaml

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_CONFIG_PY = _ROOT / "src" / "common" / "config.py"
_CONFIG_YML = _ROOT / "config.yml"
_ENV_EXAMPLE = _ROOT / ".env.example"

# env var name -> config.yml ``models`` key. Every knob with a recorded
# three-layer drift incident, plus the knobs .env.example itself declares
# must mirror config.yml ("config.yml(10240/2048)과 동일하게 유지할 것").
_PINNED_KNOBS: dict[str, str] = {
    "OLLAMA_TIMEOUT": "timeout",
    "OLLAMA_KEEP_ALIVE": "keep_alive",
    "OLLAMA_NUM_CTX": "num_ctx",
    "OLLAMA_NUM_PREDICT": "ollama_num_predict",
    "OLLAMA_TEMPERATURE": "temperature",
    "OLLAMA_TOP_P": "top_p",
}


def _config_py_defaults(source: str) -> dict[str, ast.expr]:
    """Map ``models`` keys to their ``_models_config.get()`` fallback nodes."""
    defaults: dict[str, ast.expr] = {}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "get"):
            continue
        if not (isinstance(func.value, ast.Name) and func.value.id == "_models_config"):
            continue
        if len(node.args) < 2 or node.keywords:
            continue
        key_node = node.args[0]
        if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
            defaults[key_node.value] = node.args[1]
    return defaults


def _parse_env_example(text: str) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines, ignoring comments and blanks."""
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key.isidentifier():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def _norm(value: Any) -> str:
    """Comparable form: numbers via float (env strings parse too), else string."""
    if isinstance(value, bool):
        return f"bool:{value}"
    if isinstance(value, (int, float)):
        return f"num:{float(value):.10g}"
    text = str(value).strip()
    try:
        return f"num:{float(text):.10g}"
    except ValueError:
        return f"str:{text}"


def _tuning_problems(
    config_source: str,
    yml_text: str,
    example_text: str | None,
) -> list[str]:
    """One message per three-layer disagreement for a pinned knob."""
    problems: list[str] = []
    defaults = _config_py_defaults(config_source)
    yml = yaml.safe_load(yml_text) or {}
    models = yml.get("models", {}) if isinstance(yml, dict) else {}
    example = _parse_env_example(example_text) if example_text is not None else {}
    for env_name, yml_key in sorted(_PINNED_KNOBS.items()):
        if not isinstance(models, dict) or yml_key not in models:
            problems.append(
                f"config.yml: pinned knob models.{yml_key} is missing — the "
                f"config.py fallback would silently take over"
            )
            continue
        tuned = models[yml_key]
        default_node = defaults.get(yml_key)
        if default_node is None:
            problems.append(
                f"src/common/config.py: no _models_config.get({yml_key!r}, ...) "
                f"fallback for pinned knob {env_name}"
            )
        elif not isinstance(default_node, ast.Constant):
            problems.append(
                f"src/common/config.py line {default_node.lineno}: pinned knob "
                f"{yml_key!r} fallback is not a literal — the tuned value must "
                f"be an explicit constant"
            )
        elif _norm(default_node.value) != _norm(tuned):
            problems.append(
                f"src/common/config.py line {default_node.lineno}: pinned knob "
                f"{yml_key!r} fallback {default_node.value!r} != config.yml "
                f"{tuned!r}"
            )
        if env_name in example and _norm(example[env_name]) != _norm(tuned):
            problems.append(
                f".env.example {env_name}={example[env_name]!r} != config.yml "
                f"{yml_key}={tuned!r} — env vars override config.yml, so a "
                f"stale example silently downgrades the tuned value"
            )
    return problems


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def test_tuned_knobs_agree_across_all_three_layers() -> None:
    problems = _tuning_problems(
        _CONFIG_PY.read_text(encoding="utf-8"),
        _CONFIG_YML.read_text(encoding="utf-8"),
        _ENV_EXAMPLE.read_text(encoding="utf-8"),
    )
    assert not problems, (
        "Tuned config knobs must carry the same value in config.py fallbacks, "
        "config.yml, and .env.example — a stale lower-layer copy wins via env "
        f"precedence or a missing yml key and resurrects known-bad values: "
        f"{problems}"
    )


def test_gate_rejects_real_pre_fix_mistakes() -> None:
    # ef8c2cd^: .env.example carried OLLAMA_KEEP_ALIVE=10m against the tuned
    # config.yml 30m (env precedence overrode it; the fix commit itself noted
    # no test read the example value).
    problems = _tuning_problems(
        _git_show("ef8c2cd^:src/common/config.py"),
        _git_show("ef8c2cd^:config.yml"),
        _git_show("ef8c2cd^:.env.example"),
    )
    assert any(
        problem.startswith(".env.example OLLAMA_KEEP_ALIVE=") for problem in problems
    ), problems

    # 41068a8 (pre-fix): config.py fallbacks still carried the known-bad 120s
    # timeout, "5m" keep_alive, and 4096 num_predict after config.yml was
    # tuned to 300/30m/2048.
    problems = _tuning_problems(
        _git_show("41068a8:src/common/config.py"),
        _git_show("41068a8:config.yml"),
        _git_show("41068a8:.env.example"),
    )
    assert any("timeout" in p and "120" in p for p in problems), problems
    assert any("keep_alive" in p and "5m" in p for p in problems), problems
    assert any("ollama_num_predict" in p and "4096" in p for p in problems), problems
