"""Single source for locating the ``citations`` array key in model JSON.

Two paths need to answer the same question: which ``"citations"`` token is the
real array key? The incremental streamer asks it on every chunk so references
render before the JSON closes; the broken-JSON recovery asks it once so a
truncated answer still yields citations. Nested metadata, an unescaped answer
string, trailing garbage objects, and chunk boundaries each produced a
separate past fix because the two paths used different searches. The search
lives here so a fix applies to both.

The scan stays lexical on purpose: a final answer may contain unescaped
quotes, so a real JSON parser can reject exactly the buffers this has to
recover from. Three checks decide "real":

1. Object-key position inside the root object only (``{``, ``,``, or a
   just-closed string value before it — the missing-comma shape — outside
   any string, enclosed by the first top-level ``{``). A token
   echoed inside a string value, nested metadata, an array element, or a
   trailing second object after the root closed is never the root key.
2. The array the key opens must be followed by a plausible root
   continuation (``,`` or ``}`` after its ``]``). An echoed token inside a
   prose answer is followed by more prose, which rejects it even when an
   unescaped quote in the prose resynced the string tracking before it.
   Prefix-only tracking cannot separate that decoy from a real key that
   follows an unescaped quote, so this forward check is load-bearing.
3. Until the deciding continuation arrives the candidate is pending, not
   accepted. The incremental scanner must not lock onto a key whose array
   is still streaming; whole-buffer recovery (``final=True``) accepts an
   EOF-pending candidate so truncated real citations still recover.

Quote parity flips for the rest of the buffer after one unescaped quote in
an answer string, so quotes are classified by what follows them: a quote
whose next non-whitespace character is a structural delimiter (``,`` ``:``
``}`` ``]``) or EOF is a closing quote and resyncs to out-of-string, a
quote inside a string followed by anything else is an unescaped inner
quote and stays in-string, and any other quote outside a string opens one.
This mirrors the closing-quote heuristic in ``_repair_json``.
"""

from __future__ import annotations

import json
import re

CITATIONS_KEY = '"citations"'
# Longest token that can decode to "citations": the surrounding quotes plus
# every letter written as a ``\uXXXX`` escape (2 + 9*6). A candidate that
# straddles a feed boundary starts within this many chars of the buffer
# end, which bounds how far the resume point may advance (see
# ``_scan_for_key``).
_DECODED_KEY_MAX_TOKEN_LEN = 2 + len("citations") * 6
_QUOTED_TOKEN_RE = re.compile(r'"(?:\\[\s\S]|[^"\\])*"')
# Bounded variant for candidate search: a token decoding to "citations"
# (9 chars) spans at most 54 units between its quotes, so longer tokens can
# never match and are rejected after a bounded number of steps.
_BOUNDED_TOKEN_RE = re.compile(r'"(?:\\[\s\S]|[^"\\]){0,54}"')
_WHITESPACE = " \t\r\n"


def _string_state_step(ch: str, in_string: bool, escaped: bool) -> tuple[bool, bool]:
    """Advance the JSON string-state machine by one in-string character.

    Shared by every scanner that tracks ``in_string``/``escaped`` while
    walking a buffer: an escaped char clears the flag, a backslash arms
    it, and an unescaped quote closes the string. Callers handle the
    entering quote themselves because several sites peek at the token
    that just opened or closed.
    """
    if escaped:
        return in_string, False
    if ch == "\\":
        return True, True
    if ch == '"':
        return False, False
    return in_string, escaped


def _prefix_state(blob: str, key_start: int) -> tuple[bool, int, int]:
    """Return (inside-string, enclosing ``{``, root ``{``) at ``key_start``.

    ``enclosing`` is the position of the innermost unmatched ``{`` outside
    strings (``-1`` when none), and ``root`` is the first ``{`` opened at
    bracket depth 0 (``-1`` when the buffer has no root object yet).
    """
    in_string = False
    escaped = False
    brace_stack: list[int] = []
    bracket_depth = 0
    root_start = -1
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
            if (
                j >= len(blob)
                or blob[j] in ",:}]"
                # Missing comma (round-13 pin): a closing quote followed by
                # a `"key":` token closes the string here; prose echoes that
                # resync this way are still rejected by the continuation
                # check in _continuation_verdict.
                or (
                    in_string
                    and blob[j] == '"'
                    and re.match(r'"[^"\n]{0,80}"\s*:', blob[j:])
                )
            ):
                in_string = False
            elif not in_string:
                in_string = True
            continue
        if not in_string:
            if ch == "{":
                if not brace_stack and bracket_depth == 0 and root_start < 0:
                    root_start = i
                brace_stack.append(i)
            elif ch == "}":
                if brace_stack:
                    brace_stack.pop()
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]" and bracket_depth > 0:
                bracket_depth -= 1
    enclosing = brace_stack[-1] if brace_stack else -1
    return in_string, enclosing, root_start


def _is_object_key(blob: str, key_start: int) -> bool:
    """Return True when ``key_start`` is a root-object key, not an echo.

    A structural key is preceded (ignoring whitespace) by ``{``, ``,``, or
    a just-closed string value (missing-comma shape)
    and enclosed by the first top-level ``{``: nested metadata, a trailing
    object after the root closed, and an object inside a top-level array
    are all enclosed by a different ``{`` and rejected here. Enclosing
    ``-1`` (the heuristic popped the root at a ``}`` inside prose, or the
    buffer starts at the key) keeps the legacy bare-position acceptance.
    A token echoed inside a string value is rejected by the string check.
    """
    in_string, enclosing, root_start = _prefix_state(blob, key_start)
    if in_string:
        return False
    if enclosing >= 0 and enclosing != root_start:
        return False
    cursor = key_start - 1
    while cursor >= 0 and blob[cursor] in _WHITESPACE:
        cursor -= 1
    # A preceding '"' (just-closed string value) also qualifies: the
    # missing-comma shape `"ok" "citations": [...]` sits at root depth
    # outside any string (echoes inside values fail the in_string check
    # above), so accepting it cannot promote prose echoes (round-13 pin).
    return cursor < 0 or blob[cursor] in '{,"'


def _array_end(blob: str, array_open: int) -> int:
    """Return the index of the ``]`` matching ``array_open``, or ``-1``."""
    depth = 1
    in_string = False
    escaped = False
    i = array_open + 1
    while i < len(blob):
        ch = blob[i]
        if in_string:
            in_string, escaped = _string_state_step(ch, in_string, escaped)
        elif ch == '"':
            in_string = True
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _continuation_verdict(blob: str, array_open: int, *, final: bool) -> str:
    """Judge what follows a candidate array: ``valid``/``invalid``/``pending``.

    A real root ``citations`` value is followed by ``,`` (next field) or
    ``}`` (root close). Anything else (prose word, quote, bracket) means
    the array sits inside prose text. ``final`` (whole-buffer) recovery
    treats EOF right after the array — or an unclosed array at EOF — as
    valid so truncated citations recover; the incremental scan stays
    pending until the deciding character arrives.
    """
    end = _array_end(blob, array_open)
    if end < 0:
        return "valid" if final else "pending"
    cursor = end + 1
    while cursor < len(blob) and blob[cursor] in _WHITESPACE:
        cursor += 1
    if cursor >= len(blob):
        return "valid" if final else "pending"
    if blob[cursor] == "}":
        return "valid"
    if blob[cursor] != ",":
        return "invalid"
    if final:
        # Whole-buffer recovery stays lenient: a truncated buffer may end
        # in prose after the comma and still carry the real citations.
        return "valid"
    # Mid-stream a comma only proves a next field when what follows it can
    # be one: a quoted key or the root close. ``, more prose`` is an echoed
    # token inside the answer string and must not lock the scanner.
    cursor += 1
    while cursor < len(blob) and blob[cursor] in _WHITESPACE:
        cursor += 1
    if cursor >= len(blob):
        return "pending"
    return "valid" if blob[cursor] in '"}' else "invalid"


def _decoded_key_candidates(blob: str, search_from: int) -> list[tuple[int, int]]:
    """``(start, end)`` of quoted tokens that decode to ``citations``.

    A key written with ``\\uXXXX`` escapes (``"cit\\u0061tions"``) is the
    same JSON key, but the literal search cannot see it. Only tokens that
    contain an escape are decoded; plain tokens are the literal search's
    job. Undecodable tokens are skipped.

    Every quote at or after ``search_from`` is tried as a token start
    (bounded to ``_DECODED_KEY_MAX_TOKEN_LEN``) instead of maximal
    ``finditer`` tokenization: the resume point may land mid-string after
    a margin advance, where maximal pairing would consume a real key's
    opening quote as the previous string's closing quote and lose it.
    Trying each quote is parity-independent; downstream ``_is_object_key``
    and continuation checks reject echoes that maximal tokenization would
    have consumed silently.
    """
    candidates: list[tuple[int, int]] = []
    pos = blob.find('"', search_from)
    while pos >= 0:
        m = _BOUNDED_TOKEN_RE.match(blob, pos)
        if m is not None and "\\u" in m.group(0):
            decoded: object = None
            try:
                decoded = json.loads(m.group(0))
            except (json.JSONDecodeError, ValueError):
                decoded = None
            if decoded == "citations":
                candidates.append((pos, m.end()))
        pos = blob.find('"', pos + 1)
    return candidates


def citations_key_token_end(blob: str, key_start: int) -> int:
    """End index of the key token at ``key_start`` (literal or ``\\u``-escaped)."""
    if blob.startswith(CITATIONS_KEY, key_start):
        return key_start + len(CITATIONS_KEY)
    m = _QUOTED_TOKEN_RE.match(blob, key_start)
    return m.end() if m else key_start + 1


def _scan_for_key(
    blob: str, search_from: int, *, final: bool
) -> tuple[int | None, int, bool]:
    """Scan for the key, returning (latest valid match, resume, pending).

    A candidate whose ``:`` or ``[`` has not arrived yet (EOF after the
    key, after ``:``, or in the whitespace after either), or whose array
    continuation is still pending, stops the scan with ``resume`` at that
    candidate's start so the next feed retries it instead of losing the
    key. A candidate is only passed once ``[`` is seen and its
    continuation verdict is ``valid`` or ``invalid``.
    """
    latest: int | None = None
    # Cheap gate: without a literal ``\u`` in the unscanned tail no token
    # can decode to the key, so skip the per-feed regex tokenization of the
    # whole buffer (the re-scan that made long answers quadratic).
    decoded = (
        _decoded_key_candidates(blob, search_from)
        if blob.find("\\u", search_from) >= 0
        else []
    )
    decoded_pos = 0
    while True:
        while decoded_pos < len(decoded) and decoded[decoded_pos][0] < search_from:
            decoded_pos += 1
        lit = blob.find(CITATIONS_KEY, search_from)
        dec_start, dec_end = (
            decoded[decoded_pos] if decoded_pos < len(decoded) else (-1, -1)
        )
        if lit < 0 and dec_start < 0:
            # Buffer exhausted with nothing pending. Advance the resume
            # point to the straddle margin instead of leaving it at the
            # previous feed's position, which forced a full re-scan of
            # the tail on every feed (quadratic on long answers). Any
            # candidate completing in a later feed starts at or after
            # this point: literal keys need 11 chars, decoded keys at
            # most _DECODED_KEY_MAX_TOKEN_LEN, and a complete candidate
            # before the margin would have been found in this pass.
            search_from = max(search_from, len(blob) - _DECODED_KEY_MAX_TOKEN_LEN)
            break
        if dec_start >= 0 and (lit < 0 or dec_start < lit):
            idx, token_end = dec_start, dec_end
            decoded_pos += 1
        else:
            idx, token_end = lit, lit + len(CITATIONS_KEY)
            if dec_start == lit:
                decoded_pos += 1
        cursor = token_end
        while cursor < len(blob) and blob[cursor] in _WHITESPACE:
            cursor += 1
        if cursor >= len(blob):
            return latest, idx, True
        if blob[cursor] != ":":
            search_from = cursor
            continue
        cursor += 1
        while cursor < len(blob) and blob[cursor] in _WHITESPACE:
            cursor += 1
        if cursor >= len(blob):
            return latest, idx, True
        if blob[cursor] == "[" and _is_object_key(blob, idx):
            verdict = _continuation_verdict(blob, cursor, final=final)
            if verdict == "pending":
                return latest, idx, True
            if verdict == "valid":
                latest = idx
        search_from = cursor
    return latest, search_from, False


class CitationsArrayKeyLocator:
    """Find the ``"citations": [`` key, resuming across feeds.

    ``find`` is incremental when ``final=False`` (the streaming scanner):
    a candidate stays pending — and the resume point stays at its start —
    until its array continuation decides it, so a partial buffer never
    locks the caller onto a false match. ``final=True`` (whole-buffer
    recovery) accepts EOF-pending candidates and returns the last valid
    key, so duplicate root keys choose the last one.
    """

    def __init__(self) -> None:
        self._search_from = 0
        self._pending_at: int | None = None

    @property
    def pending_at(self) -> int | None:
        """Start of the candidate the last ``find`` left pending, if any.

        Exposed for the scanner's resource bound only (an array that
        streams 64KB without validating must not be rescanned forever);
        it carries no validity claim — pending means undecided.
        """
        return self._pending_at

    def find(self, blob: str, *, final: bool = True) -> int | None:
        latest, next_from, pending = _scan_for_key(blob, self._search_from, final=final)
        self._pending_at = next_from if pending else None
        self._search_from = next_from
        return latest


def find_citations_array_key(blob: str) -> int | None:
    """Return the start of the last valid ``"citations": [`` key, or ``None``."""
    return CitationsArrayKeyLocator().find(blob)
