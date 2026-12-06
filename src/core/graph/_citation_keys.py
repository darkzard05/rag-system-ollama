"""Single source for locating the ``citations`` array key in model JSON.

Two paths need to answer the same question: which ``"citations"`` token is the
real array key? The incremental streamer asks it on every chunk so references
render before the JSON closes; the broken-JSON recovery asks it once so a
truncated answer still yields citations. Nested metadata, an unescaped answer
string, and chunk boundaries each produced a separate past fix because the two
paths used different searches. The search lives here so a fix applies to both.

The scan stays lexical on purpose: a final answer may contain unescaped quotes,
so a real JSON parser can reject exactly the buffers this has to recover from.
Requiring ``: [`` after the key rejects prose mentions of the word, taking
the latest match and rejecting keys nested below the root object reject
nested metadata, and a match only counts when it sits in object-key position (``{`` or ``,``
before it), so a ``"citations"`` token echoed inside a string field after the
real array cannot win.
"""

from __future__ import annotations

CITATIONS_KEY = '"citations"'
_WHITESPACE = " \t\r\n"


def _prefix_state(blob: str, key_start: int) -> tuple[bool, int]:
    """Return (inside-string, brace depth) at ``key_start``.

    Quote parity alone flips for the rest of the buffer after one unescaped
    quote in an answer string, so a quote is classified by what follows it:
    a quote whose next non-whitespace character is a structural delimiter
    (``,`` ``:`` ``}`` ``]``) or EOF is a closing quote and resyncs to
    out-of-string, a quote inside a string followed by anything else is an
    unescaped inner quote and stays in-string, and any other quote outside a
    string opens one. This mirrors the closing-quote heuristic in
    ``_repair_json``. Braces are counted only outside strings.
    """
    in_string = False
    escaped = False
    depth = 0
    for i, ch in enumerate(blob[:key_start]):
        if escaped:
            escaped = False
            continue
        if in_string and ch == "\\":
            escaped = True
            continue
        if ch == '"':
            j = i + 1
            while j < len(blob) and blob[j] in _WHITESPACE:
                j += 1
            if j >= len(blob) or blob[j] in ",:}]":
                in_string = False
            elif not in_string:
                in_string = True
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
    return in_string, depth


def _inside_string(blob: str, key_start: int) -> bool:
    """Return True when ``key_start`` is inside a string value."""
    return _prefix_state(blob, key_start)[0]


def _is_object_key(blob: str, key_start: int, *, check_in_string: bool = True) -> bool:
    """Return True when ``key_start`` opens a key in object-key position.

    A structural key is preceded (ignoring whitespace) by ``{`` or ``,``.
    A token echoed inside a string value never is. A key nested inside
    another object (brace depth above 1) is metadata, not the root
    citations field; rejecting it here also keeps the incremental scanner
    from locking onto a nested key before the root key has streamed in.
    A key at the start of the buffer has no preceding byte, so it is
    accepted.
    """
    in_string, depth = _prefix_state(blob, key_start)
    if depth > 1:
        return False
    if check_in_string and in_string:
        return False
    cursor = key_start - 1
    while cursor >= 0 and blob[cursor] in _WHITESPACE:
        cursor -= 1
    return cursor < 0 or blob[cursor] in "{,"


def _scan_for_key(
    blob: str, search_from: int, *, check_in_string: bool
) -> tuple[int | None, int, list[int], bool]:
    """Scan for the key, returning (latest strict match, resume, candidates, pending).

    ``candidates`` collects every ``"citations": [`` token in object-key
    position ignoring string state. A candidate whose ``[`` has not arrived
    yet (EOF after the key, after ``:``, or in the whitespace after either)
    is pending: the scan stops with ``resume`` at that candidate's start so
    the next feed retries it instead of losing the key. A candidate is only
    passed once ``[`` is seen or a non-whitespace character other than the
    expected ``:``/``[`` definitively rejects it.
    """
    latest: int | None = None
    candidates: list[int] = []
    while True:
        idx = blob.find(CITATIONS_KEY, search_from)
        if idx < 0:
            break
        cursor = idx + len(CITATIONS_KEY)
        while cursor < len(blob) and blob[cursor] in _WHITESPACE:
            cursor += 1
        if cursor >= len(blob):
            return latest, idx, candidates, True
        if blob[cursor] != ":":
            search_from = cursor
            continue
        cursor += 1
        while cursor < len(blob) and blob[cursor] in _WHITESPACE:
            cursor += 1
        if cursor >= len(blob):
            return latest, idx, candidates, True
        if blob[cursor] == "[":
            if _is_object_key(blob, idx, check_in_string=False):
                candidates.append(idx)
            if _is_object_key(blob, idx, check_in_string=check_in_string):
                latest = idx
        search_from = cursor
    return latest, search_from, candidates, False


class CitationsArrayKeyLocator:
    """Find the last ``"citations": [`` token, resuming across feeds.

    ``find`` is incremental: each call only rescans from the end of the
    previous match. A key split across a chunk boundary is retried on the next
    call, so a partial buffer never locks the caller onto a false match.
    """

    def __init__(self) -> None:
        self._search_from = 0

    def find(self, blob: str, *, allow_fallback: bool = True) -> int | None:
        latest, next_from, candidates, pending = _scan_for_key(
            blob, self._search_from, check_in_string=True
        )
        if allow_fallback and latest is None and not pending and len(candidates) == 1:
            # Bounded fallback: with no string-clean match, a sole
            # object-position candidate is the only plausible array key.
            # Two or more candidates stay unresolved rather than letting
            # the latest (possibly echoed) one win unchecked, and a
            # pending candidate defers the fallback until its ``[``
            # arrives and can be judged on its own merits.
            latest = candidates[0]
        self._search_from = next_from
        return latest


def find_citations_array_key(blob: str) -> int | None:
    """Return the start of the last ``"citations": [`` key, or ``None``."""
    return CitationsArrayKeyLocator().find(blob)
