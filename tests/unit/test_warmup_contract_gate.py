"""Pin the warmup lifecycle and FlashRank cold-start contracts in source.

Repeated fixes landed one edge at a time without a single source gate:

- ``4fcb1c5``: a one-shot startup warmup guard died on the first yield and
  never re-armed after idle VRAM unload; replaced with a process-global state
  machine, bounded retry backoff and a ``needs-rearm`` transition.
- ``9217a7a``: a loaded PDF (``pdf_file_path``) is not user busyness and must
  not abort startup warmup.
- ``73d89b6``: ``get_flashranker()`` returns only a wrapper; ONNX loading is
  deferred to the first scoring call, so startup warmup must score once
  through the single owner ``warmup_flashranker``.
- ``6fad32e``: flashrank's own model download calls ``requests.get`` without
  a timeout and can hold the build lock forever; the bound must stay in
  ``_download_flashrank_model``.
- ``49e45bd``: the post-build background preload yields to user queries, so
  the build must start and await FlashRank warmup before returning.
- ``360a5ae``: embedding retry must be scoped to the failed payload group,
  not re-embed successfully completed groups.

The behavior tests cover each fix in isolation; this gate keeps the source
shapes from regressing in any one path.
"""

from __future__ import annotations

import ast
import math
import pathlib
import subprocess

_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def _functions(tree: ast.Module) -> dict[str, ast.AST]:
    return {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _is_call_to(node: ast.AST, name: str) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name):
        return func.id == name
    if isinstance(func, ast.Attribute):
        return func.attr == name
    return False


def _calls_with_name(node: ast.AST, name: str) -> list[ast.Call]:
    return [
        sub
        for sub in ast.walk(node)
        if isinstance(sub, ast.Call) and _is_call_to(sub, name)
    ]


def _module_assignment_value(tree: ast.Module, name: str) -> ast.AST | None:
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return node.value
    return None


def _finite_positive_tuple(value: ast.AST | None, *, length: int | None = None) -> bool:
    if value is None:
        return False
    try:
        literal = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return False
    if not isinstance(literal, (tuple, list)) or not literal:
        return False
    if length is not None and len(literal) != length:
        return False
    return all(
        isinstance(item, (int, float))
        and not isinstance(item, bool)
        and math.isfinite(item)
        and item > 0
        for item in literal
    )


def _main_warmup_violations(source: str) -> list[str]:
    tree = ast.parse(source)
    funcs = _functions(tree)
    problems: list[str] = []

    lifecycle = funcs.get("_warmup_lifecycle")
    if lifecycle is None:
        problems.append("missing process-global _warmup_lifecycle state")
    else:
        decorators = getattr(lifecycle, "decorator_list", [])
        if not any(
            _is_call_to(dec, "cache_resource")
            or (isinstance(dec, ast.Attribute) and dec.attr == "cache_resource")
            for dec in decorators
        ):
            problems.append("_warmup_lifecycle must be st.cache_resource global")

    if funcs.get("_warmup_with_retry") is None:
        problems.append("missing bounded _warmup_with_retry orchestrator")
    backoff = _module_assignment_value(tree, "_WARMUP_RETRY_BACKOFF_S")
    if not _finite_positive_tuple(backoff):
        problems.append("_WARMUP_RETRY_BACKOFF_S must be finite positive backoff")

    warmup = funcs.get("_warmup_models")
    if warmup is None:
        problems.append("missing _warmup_models wrapper")
    else:
        flag_sets: list[list[str]] = []
        for node in ast.walk(warmup):
            if _is_call_to(node, "any_session_flag"):
                flag_sets.append(
                    [
                        arg.value
                        for arg in node.args
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                    ]
                )
        all_flags = {flag for group in flag_sets for flag in group}
        if not {"new_file_uploaded", "is_building_rag", "is_generating_answer"} <= (
            all_flags
        ):
            problems.append("_warmup_models must yield on active user work flags")
        if "pdf_file_path" in all_flags:
            problems.append(
                "_warmup_models must not yield on loaded pdf_file_path state"
            )

    rearm_found = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.slice, ast.Constant)
                and target.slice.value == "status"
                and isinstance(node.value, ast.Constant)
                and node.value.value == "needs-rearm"
            ):
                rearm_found = True
    if not rearm_found:
        problems.append("idle VRAM unload must set warmup status to needs-rearm")

    trigger = funcs.get("_trigger_global_warmup")
    if trigger is None:
        problems.append("missing _trigger_global_warmup submit gate")
    else:
        lock_guard = any(
            isinstance(node, ast.With)
            and any(
                isinstance(item.context_expr, ast.Subscript)
                and isinstance(item.context_expr.slice, ast.Constant)
                and item.context_expr.slice.value == "lock"
                for item in node.items
            )
            for node in ast.walk(trigger)
        )
        if not lock_guard:
            problems.append("_trigger_global_warmup must check status under lock")
        if not _calls_with_name(trigger, "submit"):
            problems.append("_trigger_global_warmup must submit through worker")

    if not any(
        isinstance(node, ast.Call) and _is_call_to(node, "_trigger_global_warmup")
        for node in ast.walk(tree)
    ):
        problems.append("main() must call _trigger_global_warmup")
    return problems


def _loaders_warmup_violations(source: str) -> list[str]:
    tree = ast.parse(source)
    funcs = _functions(tree)
    problems: list[str] = []

    flashrank = funcs.get("warmup_flashranker")
    if flashrank is None:
        problems.append("missing single owner warmup_flashranker")
    else:
        requests = _calls_with_name(flashrank, "RerankRequest")
        non_empty = False
        for call in requests:
            for arg in [*call.args, *(kw.value for kw in call.keywords)]:
                if isinstance(arg, (ast.List, ast.Tuple)) and arg.elts:
                    non_empty = True
        if not non_empty:
            problems.append("warmup_flashranker must send >=1 passage")
        if not _calls_with_name(flashrank, "_mark_flashrank_warmed"):
            problems.append("warmup_flashranker must mark scored ranker")

    warmup = funcs.get("_warmup_models")
    if warmup is None:
        problems.append("missing core _warmup_models")
    else:
        guarded = False
        for node in ast.walk(warmup):
            if not isinstance(node, (ast.With, ast.AsyncWith)):
                continue
            has_flashrank_cm = any(
                _is_call_to(item.context_expr, "use_flashranker") for item in node.items
            )
            if has_flashrank_cm and any(
                _is_call_to(sub, "warmup_flashranker") for sub in ast.walk(node)
            ):
                guarded = True
        if not guarded:
            problems.append("_warmup_models must warm FlashRank under pin context")

    for sync_name in ("_embed_group_with_retry", "_aembed_group_with_retry"):
        if funcs.get(sync_name) is None:
            problems.append(f"missing per-group retry {sync_name}")
    for retry_name, group_name in (
        ("_embed_with_retry", "_embed_group_with_retry"),
        ("_aembed_with_retry", "_aembed_group_with_retry"),
    ):
        retry = funcs.get(retry_name)
        if retry is None:
            problems.append(f"missing {retry_name}")
            continue
        if not _calls_with_name(retry, "_split_by_payload_size"):
            problems.append(f"{retry_name} must split payload groups")
        if not _calls_with_name(retry, group_name):
            problems.append(f"{retry_name} must retry only via {group_name}")

    hf_async = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "aembed_documents"
    ]
    if not any(_calls_with_name(fn, "_aembed_retry_loop") for fn in hf_async):
        problems.append("HF aembed_documents must use bounded retry loop")
    aembed_groups = funcs.get("_aembed_groups")
    bounded = False
    if aembed_groups is not None:
        for node in ast.walk(aembed_groups):
            if not _is_call_to(node, "wait_for"):
                continue
            for kw in node.keywords:
                if (
                    kw.arg == "timeout"
                    and isinstance(kw.value, ast.Name)
                    and kw.value.id == "_EMBED_REQUEST_TIMEOUT_SECONDS"
                ):
                    bounded = True
    if not bounded:
        problems.append("HF _aembed_groups must bound each wait_for timeout")
    return problems


def _resource_manager_warmup_violations(source: str) -> list[str]:
    tree = ast.parse(source)
    funcs = _functions(tree)
    problems: list[str] = []

    timeout = _module_assignment_value(tree, "_FLASHRANK_DOWNLOAD_TIMEOUT")
    if not _finite_positive_tuple(timeout, length=2):
        problems.append("_FLASHRANK_DOWNLOAD_TIMEOUT must be finite positive pair")

    download = funcs.get("_download_flashrank_model")
    if download is None:
        problems.append("missing bounded _download_flashrank_model")
    else:
        timeout_passed = False
        for node in ast.walk(download):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and isinstance(func.value, ast.Name)
                and func.value.id == "requests"
            ):
                continue
            for kw in node.keywords:
                if (
                    kw.arg == "timeout"
                    and isinstance(kw.value, ast.Name)
                    and kw.value.id == "_FLASHRANK_DOWNLOAD_TIMEOUT"
                ):
                    timeout_passed = True
        if not timeout_passed:
            problems.append("requests.get must pass finite FlashRank timeout")
        cleanup = any(
            isinstance(node, ast.Try)
            and any(
                _is_call_to(sub, "unlink")
                for stmt in node.finalbody
                for sub in ast.walk(stmt)
            )
            for node in ast.walk(download)
        )
        if not cleanup:
            problems.append("FlashRank zip cleanup must run in finally")

    override_found = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or node.name != "_BoundedDownloadRanker":
            continue
        for item in node.body:
            if (
                isinstance(item, ast.FunctionDef)
                and item.name == "_download_model_files"
                and _calls_with_name(item, "_download_flashrank_model")
            ):
                override_found = True
    if not override_found:
        problems.append("_BoundedDownloadRanker must override model download")

    build = funcs.get("_build_flashranker")
    if build is None or not _calls_with_name(build, "_BoundedDownloadRanker"):
        problems.append("_build_flashranker must instantiate bounded ranker")
    return problems


def _pipeline_build_warmup_violations(source: str) -> list[str]:
    tree = ast.parse(source)
    funcs = _functions(tree)
    problems: list[str] = []

    helper = funcs.get("_warmup_flashranker_for_build")
    if helper is None:
        problems.append("missing _warmup_flashranker_for_build")
    else:
        if not _calls_with_name(helper, "use_flashranker"):
            problems.append("build warmup must pin FlashRank context")
        if not _calls_with_name(helper, "warmup_flashranker"):
            problems.append("build warmup must call warmup_flashranker")

    build = funcs.get("build")
    if build is None:
        problems.append("missing PipelineBuilder.build")
    else:
        create_tasks = [
            node
            for node in ast.walk(build)
            if isinstance(node, ast.Call)
            and _is_call_to(node, "create_task")
            and any(
                isinstance(arg, ast.Call)
                and _is_call_to(arg, "_warmup_flashranker_for_build")
                for arg in node.args
            )
        ]
        build_impl_awaits = [
            node
            for node in ast.walk(build)
            if isinstance(node, ast.Await)
            and _calls_with_name(node.value, "_build_impl")
        ]
        if not create_tasks:
            problems.append("build must start FlashRank warmup task")
        if not build_impl_awaits:
            problems.append("build must await _build_impl")
        if create_tasks and build_impl_awaits:
            first_create = min(node.lineno for node in create_tasks)
            build_await = min(node.lineno for node in build_impl_awaits)
            if first_create > build_await:
                problems.append("FlashRank warmup task must start before build work")
            task_awaits = [
                node
                for node in ast.walk(build)
                if isinstance(node, ast.Await)
                and not isinstance(node.value, ast.Call)
                and isinstance(node.value, ast.Name)
                and "warmup" in node.value.id
            ]
            if (
                not task_awaits
                or max(node.lineno for node in task_awaits) < build_await
            ):
                problems.append("build must await FlashRank warmup before returning")
    return problems


def test_current_sources_satisfy_warmup_contract() -> None:
    checks = [
        ("src/main.py", _main_warmup_violations),
        ("src/core/_loaders.py", _loaders_warmup_violations),
        ("src/core/resource_manager.py", _resource_manager_warmup_violations),
        ("src/core/pipeline_builder.py", _pipeline_build_warmup_violations),
    ]
    failures: list[str] = []
    for rel_path, detector in checks:
        source = (_ROOT / rel_path).read_text(encoding="utf-8")
        for problem in detector(source):
            failures.append(f"{rel_path}: {problem}")
    assert not failures, "warmup contract violations:\n" + "\n".join(failures)


def test_gate_rejects_real_pre_fix_warmup_regressions() -> None:
    cases = [
        (
            "4fcb1c5^:src/main.py",
            _main_warmup_violations,
            "needs-rearm",
        ),
        (
            "9217a7a^:src/main.py",
            _main_warmup_violations,
            "pdf_file_path",
        ),
        (
            "73d89b6^:src/core/_loaders.py",
            _loaders_warmup_violations,
            "warmup_flashranker",
        ),
        (
            "360a5ae^:src/core/_loaders.py",
            _loaders_warmup_violations,
            "_embed_group_with_retry",
        ),
        (
            "6fad32e^:src/core/resource_manager.py",
            _resource_manager_warmup_violations,
            "_FLASHRANK_DOWNLOAD_TIMEOUT",
        ),
        (
            "49e45bd^:src/core/pipeline_builder.py",
            _pipeline_build_warmup_violations,
            "_warmup_flashranker_for_build",
        ),
    ]
    for spec, detector, expected in cases:
        problems = detector(_git_show(spec))
        joined = "\n".join(problems)
        assert problems, f"detector accepted pre-fix {spec}"
        assert expected in joined, f"{spec}: expected {expected!r}, got {joined!r}"
