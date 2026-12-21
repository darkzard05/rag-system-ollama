"""Per-message export serializers for completed answers.

Pure functions with no Streamlit import, so they are unit-testable directly.
The chat timeline (``chat.render_message``) wires them into
``st.download_button``. Markdown mirrors the on-screen reference order
(``chat_references.ordered_reference_entries``); JSON keeps the structured
payload (answer, reasoning, references, metrics) for programmatic reuse.

The serializers are defensive: a corrupt persisted message (scalar content,
non-dict reference rows, missing metrics) degrades to the parts that are
present instead of raising, matching the ``as_list``/``as_dict`` boundary
contract used across the UI layer.
"""

from __future__ import annotations

import json
from typing import Any

__all__ = ["answer_to_json", "answer_to_markdown"]

_REFERENCE_HEADER = "References"


def _clean_text(value: Any) -> str:
    """Return ``value`` stripped when it is a string, else the empty string."""
    return value.strip() if isinstance(value, str) else ""


def _page_label(value: Any) -> str:
    """Format a reference page as ``p.N`` for integral numbers, else empty."""
    if isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return f"p.{value}"
    if isinstance(value, float) and value.is_integer():
        return f"p.{int(value)}"
    return ""


def _reference_rows(entries: list[Any] | None) -> list[dict[str, Any]]:
    """Keep the meaningful dict reference rows, normalized to str/int fields.

    Non-dict entries and rows with no section, page, or excerpt are dropped so a
    corrupt reference cannot emit a blank numbered line.
    """
    rows: list[dict[str, Any]] = []
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        page = entry.get("page")
        page_val = (
            page
            if isinstance(page, (int, float)) and not isinstance(page, bool)
            else None
        )
        section = _clean_text(entry.get("section"))
        excerpt = _clean_text(entry.get("excerpt"))
        if not section and not excerpt and page_val is None:
            continue
        rows.append({"section": section, "page": page_val, "excerpt": excerpt})
    return rows


def answer_to_markdown(content: str, entries: list[Any] | None) -> str:
    """Build a Markdown document: the answer body then numbered references.

    ``entries`` is the ordered reference list from
    ``ordered_reference_entries`` (``page``/``section``/``excerpt``). When there
    are no usable references the output is just the answer body.
    """
    body = _clean_text(content)
    rows = _reference_rows(entries)
    out: list[str] = []
    if body:
        out.append(body)
    if rows:
        if out:
            out.append("")
        out.append(f"## {_REFERENCE_HEADER}")
        out.append("")
        for index, row in enumerate(rows, 1):
            head_bits: list[str] = []
            if row["section"]:
                head_bits.append(f"**{row['section']}**")
            page_label = _page_label(row["page"])
            if page_label:
                head_bits.append(f"({page_label})")
            head = " ".join(head_bits)
            line = f"{index}."
            if head:
                line = f"{line} {head}"
            if row["excerpt"]:
                line = f"{line} {row['excerpt']}"
            out.append(line)
    text = "\n".join(out).strip()
    return text + "\n" if text else ""


def answer_to_json(
    content: str,
    thought: str | None,
    entries: list[Any] | None,
    metrics: dict[str, Any] | None,
) -> str:
    """Build a JSON document with the answer, reasoning, references and metrics.

    Empty reasoning and metrics are omitted so the payload stays minimal.
    References are the normalized rows (``section``/``page``/``excerpt``).
    """
    payload: dict[str, Any] = {
        "answer": _clean_text(content),
        "references": _reference_rows(entries),
    }
    reasoning = _clean_text(thought)
    if reasoning:
        payload["reasoning"] = reasoning
    if isinstance(metrics, dict) and metrics:
        payload["metrics"] = metrics
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
