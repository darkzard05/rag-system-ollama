"""Single source for JSON string-escape decoding (parity with ``json.loads``).

Both the streaming ``final_answer`` extractor and the broken-JSON recovery
path must decode JSON string escapes exactly like ``json.loads``. The escape
table and surrogate-pair combination were hand-copied and drifted across
those paths (``fd12108``, ``78c4507``, ``67b50f3``), so they live here and
``tests/unit/test_json_escape_owner_gate.py`` rejects local copies.
"""

from __future__ import annotations

JSON_ESCAPE_DECODE: dict[str, str] = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}

_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_HIGH_SURROGATE_MIN = 0xD800
_HIGH_SURROGATE_MAX = 0xDBFF
_LOW_SURROGATE_MIN = 0xDC00
_LOW_SURROGATE_MAX = 0xDFFF


def is_hex4(text: str) -> bool:
    """True when ``text`` is exactly four hexadecimal digits."""
    return len(text) == 4 and all(c in _HEX_DIGITS for c in text)


def is_high_surrogate(code: int) -> bool:
    """True for a UTF-16 high-surrogate code unit."""
    return _HIGH_SURROGATE_MIN <= code <= _HIGH_SURROGATE_MAX


def is_low_surrogate(code: int) -> bool:
    """True for a UTF-16 low-surrogate code unit."""
    return _LOW_SURROGATE_MIN <= code <= _LOW_SURROGATE_MAX


def combine_surrogate_pair(high: int, low: int) -> str:
    """Combine UTF-16 surrogate code units into their scalar character."""
    return chr(
        0x10000 + ((high - _HIGH_SURROGATE_MIN) << 10) + (low - _LOW_SURROGATE_MIN)
    )


def decode_json_escape(blob: str, backslash: int) -> tuple[str, int] | None:
    """Decode one JSON string escape starting at ``backslash``.

    Returns ``(decoded_text, next_index)`` or ``None`` when the escape is
    incomplete or unknown. A high surrogate combines only with an immediately
    following ``\\uDC00-\\uDFFF`` escape; an unpairable one stays lone exactly
    like ``json.loads``.
    """
    i = backslash
    n = len(blob)
    if i + 1 >= n or blob[i] != "\\":
        return None
    nxt = blob[i + 1]
    decoded = JSON_ESCAPE_DECODE.get(nxt)
    if decoded is not None:
        return decoded, i + 2
    if nxt != "u" or i + 6 > n:
        return None
    hex4 = blob[i + 2 : i + 6]
    if not is_hex4(hex4):
        return None
    code = int(hex4, 16)
    if is_high_surrogate(code) and blob[i + 6 : i + 8] == "\\u":
        low_hex = blob[i + 8 : i + 12]
        if is_hex4(low_hex):
            low = int(low_hex, 16)
            if is_low_surrogate(low):
                return combine_surrogate_pair(code, low), i + 12
    return chr(code), i + 6
