"""Incremental scanner for the ``citations`` array in streamed JSON.

Dispatches completed citation objects mid-generation so the UI can render
references before the full JSON document finishes streaming. The scanner is
stateful: ``_cursor``/``_emitted`` persist across ``feed`` calls, and a fresh
instance must be created per generation attempt.
"""

from __future__ import annotations

import json
from typing import Any

from core.graph._citation_keys import CitationsArrayKeyLocator, citations_key_token_end

_SUICIDE_BYTES = 64 * 1024

_SEEK_KEY = "SEEK_KEY"
_SEEK_COLON = "SEEK_COLON"
_SEEK_ARRAY = "SEEK_ARRAY"
_IN_ARRAY = "IN_ARRAY"
_IN_OBJECT = "IN_OBJECT"
_IN_STRING = "IN_STRING"
_ESCAPE = "ESCAPE"
_UNICODE_ESCAPE = "UNICODE_ESCAPE"
_DONE = "DONE"


class PartialCitationScanner:
    """Stateful, order-agnostic scanner over the streamed JSON buffer."""

    def __init__(self) -> None:
        self._state = _SEEK_KEY
        self._cursor = 0
        self._emitted = 0
        self._array_start: int | None = None
        self._array_element_count = 0
        self._obj_start = 0
        self._depth = 0
        self._array_depth = 0
        self._skip_object = False
        self._string_return = _IN_OBJECT
        self._unicode_remaining = 0
        # The shared locator is the only lock-on authority in SEEK_KEY.
        # The scanner's own quote tracking flips parity on unescaped
        # quotes in the answer, so a local token match cannot tell a real
        # key from an echoed one; recovery uses the same search instead
        # of re-implementing it.
        self._key_locator = CitationsArrayKeyLocator()
        self.dead = False

    def _find_citations_key(self, accumulated: str) -> int | None:
        # Mid-stream the locator stays non-final: a candidate whose array
        # continuation has not arrived yet is pending, so an echoed token
        # inside the answer cannot lock the scan before its following
        # prose disqualifies it. Whole-buffer recovery asks final=True.
        return self._key_locator.find(accumulated, final=False)

    @property
    def emitted(self) -> int:
        """Number of citation objects harvested so far."""
        return self._emitted

    def feed(self, accumulated: str) -> list[tuple[int, dict[str, Any]]]:
        """Scan ``accumulated`` and return newly completed citation objects.

        Returns a list of ``(index, object)`` tuples where ``index`` is the
        harvest order within the citations array. Objects that fail
        ``json.loads`` validation stay buffered (not emitted). Once ``dead``
        is set (64KB past array start with zero harvest), always returns [].
        """
        if self.dead or self._state == _DONE:
            return []
        out: list[tuple[int, dict[str, Any]]] = []
        n = len(accumulated)
        if self._state == _SEEK_KEY:
            key_at = self._find_citations_key(accumulated)
            if key_at is not None:
                self._cursor = citations_key_token_end(accumulated, key_at)
                self._state = _SEEK_COLON
                # Whole-buffer parsing chooses the last duplicate key, so a
                # new lock restarts harvest indices at zero; consumers
                # upsert by index and truncate to arr_len, which replaces
                # the earlier array's items instead of appending after them.
                self._emitted = 0
                self._array_start = None
                self._array_element_count = 0
        while self._cursor < n:
            ch = accumulated[self._cursor]
            if self._state == _SEEK_KEY:
                # No local lock-on here: the locator (consulted at feed
                # entry) is the only authority that may leave SEEK_KEY,
                # by rewinding the cursor to the validated key. This
                # branch only advances past unscanned text.
                self._cursor += 1
                continue
            elif self._state == _SEEK_COLON:
                if ch in " \t\r\n":
                    self._cursor += 1
                elif ch == ":":
                    self._cursor += 1
                    self._state = _SEEK_ARRAY
                else:
                    # A value equal to "citations" is not the array key.
                    self._state = _SEEK_KEY
            elif self._state == _SEEK_ARRAY:
                if ch == "[":
                    self._array_start = self._cursor
                    self._array_depth = 1
                    self._array_element_count = 0
                    self._cursor += 1
                    self._state = _IN_ARRAY
                elif ch in " \t\r\n:":
                    self._cursor += 1
                else:
                    # The word may sit inside answer text when the model omits
                    # JSON escaping. Keep looking for the real array key.
                    self._state = _SEEK_KEY
            elif self._state == _IN_ARRAY:
                if ch in " \t\r\n,":
                    self._cursor += 1
                elif ch == '"':
                    # A string element is skipped as a whole: brackets and
                    # braces inside it must not end the array or start an
                    # object. Quotes/escapes reuse the _IN_STRING states.
                    self._array_element_count += 1
                    self._string_return = _IN_ARRAY
                    self._state = _IN_STRING
                    self._cursor += 1
                elif ch == "[":
                    self._array_element_count += 1
                    self._array_depth += 1
                    self._cursor += 1
                elif ch == "]":
                    self._cursor += 1
                    if self._array_depth <= 1:
                        # Whole-buffer parsing chooses the last duplicate
                        # key, so a closed array never finishes the scan:
                        # keep seeking so a later duplicate key re-locks and
                        # restarts harvest indices (feed entry resets them).
                        # With no duplicate, the locator simply never fires
                        # again and the scanner idles in SEEK_KEY.
                        self._state = _SEEK_KEY
                    else:
                        self._array_depth -= 1
                elif ch == "{":
                    self._array_element_count += 1
                    self._obj_start = self._cursor
                    self._depth = 1
                    # Only a "{" at array depth 1 (outside strings) opens a
                    # citation object; deeper objects belong to a nested
                    # array element and are skipped without emitting.
                    self._skip_object = self._array_depth > 1
                    self._cursor += 1
                    self._state = _IN_OBJECT
                else:
                    self._cursor += 1
            elif self._state == _IN_OBJECT:
                if ch == '"':
                    self._string_return = _IN_OBJECT
                    self._state = _IN_STRING
                    self._cursor += 1
                elif ch == "{":
                    self._depth += 1
                    self._cursor += 1
                elif ch == "}":
                    self._depth -= 1
                    self._cursor += 1
                    if self._depth == 0:
                        if self._skip_object:
                            self._skip_object = False
                        else:
                            candidate = accumulated[self._obj_start : self._cursor]
                            try:
                                obj = json.loads(candidate)
                            except (json.JSONDecodeError, ValueError):
                                obj = None
                            if isinstance(obj, dict):
                                out.append((self._emitted, obj))
                                self._emitted += 1
                        self._state = _IN_ARRAY
                else:
                    self._cursor += 1
            elif self._state == _IN_STRING:
                if ch == "\\":
                    self._state = _ESCAPE
                    self._cursor += 1
                elif ch == '"':
                    self._state = self._string_return
                    self._cursor += 1
                else:
                    self._cursor += 1
            elif self._state == _ESCAPE:
                if ch == "u":
                    self._unicode_remaining = 4
                    self._state = _UNICODE_ESCAPE
                else:
                    self._state = _IN_STRING
                self._cursor += 1
            elif self._state == _UNICODE_ESCAPE:
                self._unicode_remaining -= 1
                self._cursor += 1
                if self._unicode_remaining == 0:
                    self._state = _IN_STRING
            else:
                break
            if (
                self._array_start is not None
                and self._emitted == 0
                and self._cursor - self._array_start > _SUICIDE_BYTES
            ):
                self.dead = True
                return []
        if self._state == _SEEK_KEY and self._emitted == 0:
            # The locator has not validated a key yet, but a pending
            # candidate's array may already have streamed past the bound
            # with no harvest. Same guard as the in-array check, keyed
            # on the pending candidate instead of a locked array start.
            pending_at = self._key_locator.pending_at
            if pending_at is not None:
                array_open = accumulated.find("[", pending_at)
                if array_open >= 0 and self._cursor - array_open > _SUICIDE_BYTES:
                    self.dead = True
                    return []
        return out
