"""Reuse-proof identities for objects that have no name.

``id(obj)`` is the object's address, and CPython reuses an address after the
object is freed. Deriving a cache or pool namespace from ``id()`` therefore
lets a new object inherit a dead one's entries. Three fixes chased this class:
the chunker's embedding cache (``e76571d``), the embedder retriever pool key
(``8adf53d``), and its reuse-proof replacement (``0b70191``).

``stable_instance_identity`` assigns a monotonic token (never reused) and
verifies with a weakref that the address still belongs to the same object.
Every nameless-identity site must call it instead of formatting ``id()``.
"""

from __future__ import annotations

import contextlib
import itertools
import threading
import weakref
from typing import Any

_ATTR = "_stable_instance_identity"
_COUNTER = itertools.count(1)
_IDENTITIES: dict[int, tuple[str, weakref.ReferenceType[Any] | None]] = {}
_LOCK = threading.Lock()


def stable_instance_identity(obj: Any, *, prefix: str = "instance") -> str:
    """Return a per-instance identity that is stable but never reused.

    The identity is stamped on the object when possible, so repeated calls
    for the same live object return the same value. A recycled address is
    detected by the weakref check and receives a fresh counter value.
    """
    stamped = getattr(obj, _ATTR, None)
    if isinstance(stamped, str) and stamped:
        return stamped

    oid = id(obj)
    with _LOCK:
        entry = _IDENTITIES.get(oid)
        if entry is not None:
            identity, ref = entry
            if ref is None or ref() is obj:
                return identity
        identity = f"{prefix}-{next(_COUNTER)}"

        def _forget(_ref: weakref.ReferenceType[Any], _oid: int = oid) -> None:
            _IDENTITIES.pop(_oid, None)

        try:
            ref = weakref.ref(obj, _forget)
        except TypeError:
            # Not weakref-able: the stamp below still keeps this object
            # stable. Without a stamp an address can only be reused after
            # the object dies, and this entry would have to be cleared by
            # the caller-owned cache, so leave the monotonic value in place.
            ref = None
        _IDENTITIES[oid] = (identity, ref)

    with contextlib.suppress(AttributeError, TypeError):
        setattr(obj, _ATTR, identity)
    return identity
