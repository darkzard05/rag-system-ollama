"""message_export serializer + export-action wiring contract tests.

The serializers are pure (no Streamlit), so they are asserted directly. The
wiring helper is checked with ``st`` mocked: a completed answer must emit two
download buttons (Markdown + JSON) whose payload carries the answer body.
Corrupt inputs (scalar content, non-dict/empty reference rows) degrade cleanly.
"""

import json
from unittest.mock import MagicMock, patch

from ui.components.message_export import answer_to_json, answer_to_markdown


def _entry(section="모델 구조", page=3, excerpt="DeepSeek-R1은 671B MoE 모델이다."):
    return {"section": section, "page": page, "sid": "doc1", "excerpt": excerpt}


# --- Markdown serializer --------------------------------------------------


def test_markdown_body_and_numbered_reference():
    md = answer_to_markdown("답변 본문입니다.", [_entry()])
    assert md.startswith("답변 본문입니다.")
    assert "## References" in md
    assert "1." in md
    assert "**모델 구조**" in md
    assert "(p.3)" in md
    assert "DeepSeek-R1은 671B MoE 모델이다." in md
    assert md.endswith("\n")


def test_markdown_without_references_omits_header():
    md = answer_to_markdown("인사만 있는 답변", [])
    assert md == "인사만 있는 답변\n"
    assert "References" not in md


def test_markdown_reference_without_body():
    md = answer_to_markdown("", [_entry(section="서론", page=1, excerpt="첫 문장")])
    assert md.startswith("## References")
    assert "서론" in md
    assert "(p.1)" in md


def test_markdown_empty_everything_is_empty_string():
    assert answer_to_markdown("", []) == ""
    assert answer_to_markdown(None, None) == ""


def test_markdown_skips_non_dict_and_empty_rows():
    md = answer_to_markdown(
        "본문",
        [
            {"bad": "row"},
            "not-a-dict",
            {"section": "", "page": None, "excerpt": ""},
            _entry(section="유효"),
        ],
    )
    assert "유효" in md
    assert "not-a-dict" not in md
    # Only the one meaningful row is numbered as reference 1.
    assert md.count("1. ") == 1


# --- JSON serializer ------------------------------------------------------


def test_json_core_fields_round_trip():
    out = answer_to_json("답변", "생각 과정", [_entry()], {"total_time": 1.2})
    payload = json.loads(out)
    assert payload["answer"] == "답변"
    assert payload["reasoning"] == "생각 과정"
    assert payload["references"][0]["section"] == "모델 구조"
    assert payload["references"][0]["page"] == 3
    assert payload["metrics"] == {"total_time": 1.2}


def test_json_omits_empty_reasoning_and_metrics():
    payload = json.loads(answer_to_json("답변", "", [], None))
    assert payload["answer"] == "답변"
    assert payload["references"] == []
    assert "reasoning" not in payload
    assert "metrics" not in payload


def test_json_tolerates_scalar_inputs():
    payload = json.loads(answer_to_json(None, None, None, None))
    assert payload["answer"] == ""
    assert payload["references"] == []


# --- Wiring (chat._render_export_actions) ---------------------------------


def test_render_export_actions_emits_two_download_buttons():
    import ui.components.chat as chat

    st_mock = MagicMock()
    citations = [
        {"doc_id": "d1", "page": 3, "section": "서론", "text_span": "발췌 문장"}
    ]
    with patch.object(chat, "st", st_mock):
        chat._render_export_actions(
            "msg_1", "답변", "생각", None, citations, {"total_time": 1.0}
        )

    calls = st_mock.download_button.call_args_list
    assert len(calls) == 2
    md_call, json_call = calls
    assert md_call.kwargs["file_name"] == "msg_1.md"
    assert md_call.kwargs["mime"] == "text/markdown"
    assert "답변".encode() in md_call.kwargs["data"]
    assert json_call.kwargs["file_name"] == "msg_1.json"
    assert json_call.kwargs["mime"] == "application/json"
    assert json.loads(json_call.kwargs["data"].decode("utf-8"))["answer"] == "답변"


def test_safe_export_stem_sanitizes_and_falls_back():
    import ui.components.chat as chat

    assert chat._safe_export_stem("msg_1") == "msg_1"
    assert chat._safe_export_stem("a/b c") == "a_b_c"
    assert chat._safe_export_stem(None) == "answer"
    assert chat._safe_export_stem("...") == "answer"


# --- Regenerate (chat._render_regenerate_action) --------------------------


def test_render_regenerate_action_emits_button_with_query():
    import ui.components.chat as chat

    st_mock = MagicMock()
    with (
        patch.object(chat, "st", st_mock),
        patch.object(chat.SessionManager, "get", lambda *a, **k: False),
    ):
        chat._render_regenerate_action("msg_1", "질문", "sid-1")
    (call,) = st_mock.button.call_args_list
    assert call.kwargs["on_click"] is chat._retry_stopped_answer
    assert call.kwargs["args"] == ("sid-1", "질문")
    assert call.kwargs["key"].startswith("regen_msg_1")


def test_render_regenerate_action_hidden_without_query():
    import ui.components.chat as chat

    st_mock = MagicMock()
    with patch.object(chat, "st", st_mock):
        chat._render_regenerate_action("msg_1", "", "sid-1")
        chat._render_regenerate_action("msg_1", None, "sid-1")
        chat._render_regenerate_action("msg_1", "   ", "sid-1")
    assert st_mock.button.call_count == 0


def test_render_regenerate_action_hidden_during_generation():
    import ui.components.chat as chat

    st_mock = MagicMock()
    with (
        patch.object(chat, "st", st_mock),
        patch.object(chat.SessionManager, "get", lambda *a, **k: True),
    ):
        chat._render_regenerate_action("msg_1", "질문", "sid-1")
    assert st_mock.button.call_count == 0
