"""Single source of truth for LLM/embedder model identity extraction.

Session-selected models were repeatedly lost to ``DEFAULT_OLLAMA_MODEL``
because each call site re-implemented ``getattr(model) or getattr(model_name)``
and ``bind()`` wrappers expose no model attribute:

- post-build preload always warmed the default model (``7d0ac2f``);
- unnamed cached llm/embedder objects bypassed model-switch detection
  (``e6620a5``);
- grade passed the default instead of the config llm identity to
  ``_safe_invoke`` (``fe2019c``).

Every identity lookup now goes through :func:`model_identity`, which treats
present-but-None attributes as missing and unwraps common wrapper links.
"""

from __future__ import annotations

from typing import Any

_WRAPPER_LINKS = ("bound", "_inner", "_delegate")
_MAX_UNWRAP_DEPTH = 3


def model_identity(obj: Any) -> str:
    """Return the non-empty model name carried by an LLM/embedder wrapper.

    Checks ``model`` then ``model_name`` (the HF wrapper exposes ``model=None``
    alongside ``model_name``). If the object is unnamed, follows common wrapper
    links (LangChain ``bound``, shared memo/loading wrappers ``_inner``/
    ``_delegate``) up to a small fixed depth so a ``bind()`` result keeps the
    underlying model identity. Returns ``""`` when no identity is available.
    """
    current = obj
    seen: list[Any] = []
    for _ in range(_MAX_UNWRAP_DEPTH + 1):
        if current is None or any(current is item for item in seen):
            break
        seen.append(current)
        for attr in ("model", "model_name"):
            value = getattr(current, attr, None)
            if isinstance(value, str) and value:
                return value
        next_obj: Any = None
        for link in _WRAPPER_LINKS:
            candidate = getattr(current, link, None)
            if candidate is not None and candidate is not current:
                next_obj = candidate
                break
        current = next_obj
    return ""
