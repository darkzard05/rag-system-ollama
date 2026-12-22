"""Id-less legacy chat messages must never collide on widget keys.

Two persisted messages without ``msg_id`` (``None``/``""``) rendered the same
widget key and raised StreamlitDuplicateElementKey. The fix landed three times
in separate components instead of one owner:

- ``c0e0edc`` interpolated ``msg_id`` directly into reference button keys;
- ``9ffc541`` added a local ``_NOID_KEY_SEQ`` fallback in ``chat_references``;
- ``2218fdf`` added a second local ``_IDLESS_KEY_SEQ`` fallback in ``chat``.

All message widget keys now go through ``ui.widget_keys.message_widget_key`` /
``message_key_owner``. This gate rejects local sequence counters and raw
``msg_id`` / ``key_owner`` widget-key construction outside ``widget_keys.py``,
and pins the collision behavior plus the real pre-fix revisions.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
from unittest.mock import MagicMock, patch

from ui import widget_keys
from ui.widget_keys import message_key_owner, message_widget_key

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_UI_ROOT = _ROOT / "src" / "ui"


def _node_references_msg_id(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id == "msg_id":
            return True
        if isinstance(child, ast.Attribute) and child.attr == "msg_id":
            return True
        if isinstance(child, ast.Constant) and child.value == "msg_id":
            return True
    return False


def _local_key_sequences(source: str) -> list[str]:
    """Find itertools.count() use (module-local id-less key counters)."""
    problems: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "itertools"
            and func.attr == "count"
        ):
            problems.append(f"line {node.lineno}: itertools.count()")
        elif isinstance(func, ast.Name) and func.id == "count":
            problems.append(f"line {node.lineno}: count()")
    return problems


def _raw_message_key_uses(source: str) -> list[str]:
    """Find widget keys built from raw msg_id or a local key_owner variable."""
    problems: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg != "key":
                    continue
                for child in ast.walk(keyword.value):
                    if isinstance(
                        child, ast.FormattedValue
                    ) and _node_references_msg_id(child.value):
                        problems.append(
                            f"line {child.lineno}: key= interpolates msg_id directly"
                        )
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and "key_owner" in target.id:
                    problems.append(
                        f"line {node.lineno}: local {target.id} widget-key owner"
                    )
    return problems


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=_ROOT, text=True, encoding="utf-8"
    )


def test_ui_has_one_idless_message_key_owner() -> None:
    problems: list[str] = []
    for path in sorted(_UI_ROOT.rglob("*.py")):
        if path.name == "widget_keys.py":
            continue
        rel = path.relative_to(_ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        for problem in _local_key_sequences(source):
            problems.append(f"{rel}: {problem}")
        for problem in _raw_message_key_uses(source):
            problems.append(f"{rel}: {problem}")
    assert not problems, (
        "Build message widget keys only through ui.widget_keys."
        f"message_widget_key/message_key_owner: {problems}"
    )


def test_idless_messages_get_distinct_owners() -> None:
    owners = [
        message_key_owner(None),
        message_key_owner(None),
        message_key_owner(""),
        message_key_owner("", scope="sid-1"),
        message_key_owner(None, scope="sid-1", fingerprint="abc"),
    ]
    assert len(set(owners)) == len(owners), owners
    assert all(owner.startswith("noid") for owner in owners)
    assert "sid-1" in owners[3]
    assert "sid-1" in owners[4]
    assert "abc" in owners[4]


def test_present_msg_id_keeps_stable_widget_key() -> None:
    assert message_key_owner("msg_1") == "msg_1"
    assert message_widget_key("reflink", "msg_1", 1, 5) == "reflink_msg_1_1_5"
    assert message_widget_key("reflink", "msg_1", 1, 5) == message_widget_key(
        "reflink", "msg_1", 1, 5
    )


def _doc() -> MagicMock:
    doc = MagicMock()
    doc.metadata = {"page": 1}
    doc.page_content = "legacy reference excerpt"
    return doc


def test_two_idless_reference_lists_use_distinct_button_keys() -> None:
    import ui.components.chat_references as refs

    keys: list[str] = []
    for _ in range(2):
        st_mock = MagicMock()
        with patch.object(refs, "st", st_mock):
            assert refs.render_reference_list(None, [_doc()]) is True
        (call,) = st_mock.button.call_args_list
        keys.append(str(call.kwargs["key"]))
    assert len(set(keys)) == 2, keys
    assert all(key.startswith("reflink_noid") for key in keys), keys


def test_two_idless_export_actions_use_distinct_download_keys() -> None:
    import ui.components.chat as chat

    keys: list[str] = []
    for _ in range(2):
        st_mock = MagicMock()
        with patch.object(chat, "st", st_mock):
            chat._render_export_actions(None, "answer", "", None, None, None)
        keys.extend(
            str(call.kwargs["key"]) for call in st_mock.download_button.call_args_list
        )
    assert len(keys) == 4
    assert len(set(keys)) == 4, keys
    assert sum(key.startswith("export_md_noid") for key in keys) == 2
    assert sum(key.startswith("export_json_noid") for key in keys) == 2


def test_gate_rejects_real_pre_fix_local_sequences_and_raw_keys() -> None:
    old_refs = _git_show("2218fdf:src/ui/components/chat_references.py")
    old_chat = _git_show("2218fdf:src/ui/components/chat.py")
    old_raw_refs = _git_show("c0e0edc^:src/ui/components/chat_references.py")

    assert any(
        "itertools.count()" in problem for problem in _local_key_sequences(old_refs)
    ), _local_key_sequences(old_refs)
    assert any(
        "itertools.count()" in problem for problem in _local_key_sequences(old_chat)
    ), _local_key_sequences(old_chat)
    assert any("key_owner" in problem for problem in _raw_message_key_uses(old_refs)), (
        _raw_message_key_uses(old_refs)
    )
    assert any("msg_id" in problem for problem in _raw_message_key_uses(old_chat)), (
        _raw_message_key_uses(old_chat)
    )
    assert any(
        "msg_id" in problem for problem in _raw_message_key_uses(old_raw_refs)
    ), _raw_message_key_uses(old_raw_refs)


def test_widget_keys_module_still_owns_the_sequence() -> None:
    assert hasattr(widget_keys, "message_widget_key")
    assert hasattr(widget_keys, "message_key_owner")
