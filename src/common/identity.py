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

import itertools
import threading
import weakref
from typing import Any

_ATTR = "_stable_instance_identity"
_COUNTER = itertools.count(1)
_IDENTITIES: dict[int, tuple[str, weakref.ReferenceType[Any] | None]] = {}
# Objects that cannot carry a weakref or stamp are pinned while they own an
# identity. This trades bounded retention for cache-namespace safety: without
# one of those pins, CPython could hand a new object the dead object's id().
_UNPINNABLE: dict[int, Any] = {}
_LOCK = threading.Lock()


def _stamp_identity(obj: Any, identity: str) -> bool:
    """Stamp ``identity`` and return True only when the readback confirms it."""
    try:
        setattr(obj, _ATTR, identity)
    except (AttributeError, TypeError):
        return False
    return getattr(obj, _ATTR, None) == identity


def stable_instance_identity(obj: Any, *, prefix: str = "instance") -> str:
    """Return a per-instance identity that is stable but never reused.

    The identity is stamped on the object when possible, so repeated calls
    for the same live object return the same value. A recycled address is
    detected by the weakref check and receives a fresh counter value.

    An object that supports neither a weakref nor a verified stamp is pinned
    while it owns an identity. This trades retention for cache-namespace
    safety instead of letting a recycled address inherit another object's
    pool/cache namespace.
    """
    stamped = getattr(obj, _ATTR, None)
    if isinstance(stamped, str) and stamped:
        return stamped

    oid = id(obj)
    with _LOCK:
        if _UNPINNABLE.get(oid) is obj:
            entry = _IDENTITIES.get(oid)
            if entry is not None:
                return entry[0]

        entry = _IDENTITIES.get(oid)
        if entry is not None:
            identity, ref = entry
            if ref is not None and ref() is obj:
                return identity
            if ref is None and _UNPINNABLE.get(oid) is not obj:
                # No live pin and no stamp: this entry cannot prove that the
                # object at this address is the old owner. Replace it with an
                # identity for the live object.
                fresh = f"{prefix}-{next(_COUNTER)}"
                if _stamp_identity(obj, fresh):
                    _IDENTITIES.pop(oid, None)
                    _UNPINNABLE.pop(oid, None)
                    return fresh

        identity = f"{prefix}-{next(_COUNTER)}"

        def _forget(_ref: weakref.ReferenceType[Any], _oid: int = oid) -> None:
            _IDENTITIES.pop(_oid, None)

        try:
            ref = weakref.ref(obj, _forget)
        except TypeError:
            # Not weakref-able. Pin the object so its address cannot be
            # recycled while this identity is still valid.
            _IDENTITIES[oid] = (identity, None)
            _UNPINNABLE[oid] = obj
            return identity
        _IDENTITIES[oid] = (identity, ref)

    # The weakref already makes this identity reuse-proof. Keep the stamp as a
    # fast path when the object supports one, but do not make it mandatory.
    _stamp_identity(obj, identity)
    return identity
