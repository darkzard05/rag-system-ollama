"""Single source for locating the ``citations`` array key in model JSON.

Two paths need to answer the same question: which ``"citations"`` token is the
real array key? The incremental streamer asks it on every chunk so references
render before the JSON closes; the broken-JSON recovery asks it once so a
truncated answer still yields citations. Nested metadata, an unescaped answer
string, and chunk boundaries each produced a separate past fix because the two
paths used different searches. The search lives here so a fix applies to both.

The scan stays lexical on purpose: a final answer may contain unescaped quotes,
so a real JSON parser can reject exactly the buffers this has to recover from.
Requiring ``: [`` after the key rejects prose mentions of the word, and taking
the latest match rejects nested metadata that appears before the real array.
"""

from __future__ import annotations

CITATIONS_KEY = '"citations"'
_WHITESPACE = " \t\r\n"


class CitationsArrayKeyLocator:
    """Find the last ``"citations": [`` token, resuming across feeds.

    ``find`` is incremental: each call only rescans from the end of the
    previous match. A key split across a chunk boundary is retried on the next
    call, so a partial buffer never locks the caller onto a false match.
    """

    def __init__(self) -> None:
        self._search_from = 0

    def find(self, blob: str) -> int | None:
        latest: int | None = None
        search_from = self._search_from
        while True:
            idx = blob.find(CITATIONS_KEY, search_from)
            if idx < 0:
                break
            cursor = idx + len(CITATIONS_KEY)
            while cursor < len(blob) and blob[cursor] in _WHITESPACE:
                cursor += 1
            if cursor >= len(blob):
                # The delimiter may arrive in the next chunk.
                break
            if blob[cursor] == ":":
                cursor += 1
                while cursor < len(blob) and blob[cursor] in _WHITESPACE:
                    cursor += 1
                if cursor < len(blob) and blob[cursor] == "[":
                    latest = idx
            search_from = cursor
        self._search_from = search_from
        return latest


def find_citations_array_key(blob: str) -> int | None:
    """Return the start of the last ``"citations": [`` key, or ``None``."""
    return CitationsArrayKeyLocator().find(blob)
