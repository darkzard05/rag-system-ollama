"""Gate: the chat autoscroll invariants must fail the always-on unit path.

The invariants (AGENTS.md "CHAT AUTO-SCROLL INVARIANTS") live in the JS
embedded in ui.py, the single-scroller CSS rule, and the observe-only
sentinel probe. They were enforced only by
``scripts/verification/formal_verify_autoscroll_latch.py``, which ran only
when an agent or human invoked it manually through the formal-verify skill —
an edit to ui.py's JS that broke the latch passed ``pytest tests/unit``,
pre-push, and CI. The class recurred five times (f46662c single-writer
design, c001def/58cd801 scroller cache + retry, 4c91f12 marker placement,
cf9a61f yank baseline, 7553ec0 wheel baseline); every fix had to add its
own tether rule after the bug shipped, and the tether itself stayed off the
critical path.

This gate wires the verifier's layers into ``pytest tests/unit`` (the
pre-push ci-parity ``tests`` group and the CI test job):

- Layer A: source tether — every rule the model relies on is anchored to
  the real ui.py / main.css / src-ui tree text (the tether is the single
  owner of the source contract; its rules are not copied here).
- Layer B: bounded interleaving model — no safety violation at depth 6.
- Layer C: fault injection — the model's checks must be able to fail.
- Proof tests: the tether rejects the real pre-fix revisions (cf9a61f^,
  7553ec0^, f46662c^) and a reconstructed second scroll writer in the
  sentinel probe.

A future exception to the single-writer rule goes into the verifier's
``WRITER_EXCEPTIONS`` with a reason and an expiry date, never as a silent
skip in this gate.
"""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
import types

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / "scripts" / "verification" / "formal_verify_autoscroll_latch.py"
_LIVE_CSS = _ROOT / "src" / "ui" / "styles" / "main.css"
_LIVE_PROBE = _ROOT / "src" / "ui" / "components" / "chat_autoscroll.py"

# The owner stub stands in for the ui.py smart scroller in isolated trees:
# extract_js only needs the inline-JS assignment marker to exist.
_OWNER_STUB = (
    'def inject_custom_css() -> None:\n    js = f"""\n    <script></script>\n    """\n'
)


def _load_verifier() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_formal_verify_autoscroll_latch_under_test", _SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # dataclasses resolve string annotations through sys.modules at class
    # creation, so the module must be registered before exec_module.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_MOD = _load_verifier()


def _git_show(rev_spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", rev_spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def _isolate_ui(monkeypatch, tmp_path, name: str, ui_text: str) -> pathlib.Path:
    """Point the verifier at a past ui.py as the owner file in its own tree.

    UI_PY and SRC_UI_DIR are patched together so the single-writer scan
    exempts the owner stub by identity and never reads the live tree.
    """
    tree = tmp_path / name
    tree.mkdir()
    ui = tree / "ui.py"
    ui.write_text(ui_text, encoding="utf-8")
    monkeypatch.setattr(_MOD, "UI_PY", ui)
    monkeypatch.setattr(_MOD, "SRC_UI_DIR", tree)
    return tree


def test_tether_anchors_live_source() -> None:
    failures = _MOD.source_tether()
    assert not failures, (
        "The chat autoscroll invariants (AGENTS.md CHAT AUTO-SCROLL "
        f"INVARIANTS) must hold in the live source; tether failures: {failures}"
    )


def test_bounded_model_has_no_safety_violation() -> None:
    summary, findings = _MOD.check(6, _MOD.Faults(), 200_000)
    assert not summary["truncated"], "bounded model hit the state cap"
    assert not findings, f"bounded autoscroll model found violations: {findings}"


def test_fault_injection_guards_still_fail() -> None:
    assert _MOD.self_test(6, 200_000) == 0, (
        "A fault-injection guard stopped failing: the model check it proves "
        "no longer detects the corresponding mistake"
    )


def test_tether_rejects_real_pre_fix_mistakes(monkeypatch, tmp_path) -> None:
    # cf9a61f: the force yank left __lastScrollTop stale, so a user drag
    # back to top matched the baseline and the next token yanked the reader.
    _isolate_ui(monkeypatch, tmp_path, "cf9a61f", _git_show("cf9a61f^:src/ui/ui.py"))
    failures = _MOD.source_tether()
    assert any("yank_syncs_last_scroll_top" in f for f in failures), failures

    # 7553ec0: wheel-resume latch clears without a baseline refresh, so a
    # coalesced scroll-up onto the stale position deduped away (depth-7
    # BOTTOM_STICK).
    _isolate_ui(monkeypatch, tmp_path, "7553ec0", _git_show("7553ec0^:src/ui/ui.py"))
    failures = _MOD.source_tether()
    assert any("wheel_down_resume_syncs_baseline" in f for f in failures), failures
    assert any("wheel_landing_syncs_baseline" in f for f in failures), failures

    # f46662c: the single-scroller rule existed without overflow-anchor;
    # Chromium anchoring adjusted scrollTop on its own and cancelled the
    # auto-follow yank. The rule-scoped check must reject it (the old
    # whole-file search would too here, but stays green when only the
    # desktop rule loses the declaration and the mobile block keeps it).
    _isolate_ui(monkeypatch, tmp_path, "f46662c", _git_show("f46662c^:src/ui/ui.py"))
    css = tmp_path / "f46662c_main.css"
    css.write_text(_git_show("f46662c^:src/ui/styles/main.css"), encoding="utf-8")
    monkeypatch.setattr(_MOD, "MAIN_CSS", css)
    failures = _MOD.source_tether()
    assert any("css_anchor" in f for f in failures), failures


def test_single_writer_scan_rejects_a_second_writer(monkeypatch, tmp_path) -> None:
    """A scroll write anywhere in src/ui outside the owner fails the tether.

    The reconstructed shape is the one AGENTS.md warns about ("a second
    writer races the latch and dies mid-stream"), copied from the historical
    9f087d4 status-box auto-scroll pattern: the sentinel probe scrolling the
    scroller it observes. The old check only scanned the probe for
    ``scrollTop =``, so a scrollTo()/scrollBy()/scrollIntoView() writer in
    any component passed.
    """
    tree = tmp_path / "ui_tree"
    (tree / "components").mkdir(parents=True)
    owner = tree / "ui.py"
    owner.write_text(_OWNER_STUB, encoding="utf-8")
    monkeypatch.setattr(_MOD, "UI_PY", owner)
    monkeypatch.setattr(_MOD, "SRC_UI_DIR", tree)
    probe = _LIVE_PROBE.read_text(encoding="utf-8")
    anchor = "                if (scroller) {\n"
    assert anchor in probe
    injected = probe.replace(
        anchor,
        anchor + "                    scroller.scrollTop = scroller.scrollHeight;\n",
        1,
    )
    (tree / "components" / "chat_autoscroll.py").write_text(injected, encoding="utf-8")
    failures = _MOD.source_tether()
    scan_failures = [f for f in failures if "single_writer_scan" in f]
    assert any("chat_autoscroll.py" in f for f in scan_failures), failures


def test_single_writer_scan_ignores_dedupe_and_comparison_shapes(
    monkeypatch, tmp_path
) -> None:
    """The scan must not flag the dedupe baseline, comparisons, or helpers.

    ``__lastScrollTop`` (capital S) is the dedupe baseline, not a write to
    the scroll position; ``scrollTop ==`` comparisons and the local
    ``scrollToBottom`` JS helper are not DOM scroll writes.
    """
    tree = tmp_path / "ui_tree"
    tree.mkdir()
    owner = tree / "ui.py"
    owner.write_text(_OWNER_STUB, encoding="utf-8")
    monkeypatch.setattr(_MOD, "UI_PY", owner)
    monkeypatch.setattr(_MOD, "SRC_UI_DIR", tree)
    benign = """
        // benign shapes that must not trip the single-writer scan
        if (container.__lastScrollTop === container.scrollTop) return;
        container.__lastScrollTop = container.scrollTop;
        const same = a.scrollTop == b.scrollTop;
        scrollToBottom(false);
        scrollToBottom(true);
    """
    (tree / "benign_component.py").write_text(benign, encoding="utf-8")
    failures = _MOD.source_tether()
    scan_failures = [f for f in failures if "single_writer_scan" in f]
    assert not scan_failures, failures
