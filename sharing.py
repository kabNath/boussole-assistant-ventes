"""Deployment mode, and the isolation that a shared deployment needs.

Boussole is a local-first tool: one person, one machine, one database, and
every conversation in the application is theirs. That is the `local` mode and
it is the default -- nothing here changes it.

Exposing the same application at a URL that several people reach breaks three
assumptions that are perfectly safe on a single machine:

  * every conversation in app.db belongs to the person asking, so the endpoints
    that list, read, rename and delete conversations need no owner filter;
  * the active dataset can live in a module-level variable, because there is
    only ever one reader;
  * two answers computed from the same question are interchangeable, so the
    answer cache can key on the question alone.

In `shared` mode this module supplies what those three need: an owner
identity carried in a signed cookie, a per-owner active dataset, and the
pieces the cache key has to include. It deliberately does not pretend to be
an authentication system -- there are no accounts, no passwords and no
authorisation levels. A cookie owner is a browser, not a user: it separates
visitors from one another, which is what a public demonstration of synthetic
data requires, and it is not a protection for confidential data.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import threading

COOKIE = "bsl_owner"
COOKIE_MAX_AGE = 30 * 24 * 3600


def mode() -> str:
    """`local` (default) or `shared`. Read on every call so tests can switch it."""
    m = os.environ.get("BOUSSOLE_MODE", "local").strip().lower()
    return m if m in ("local", "shared") else "local"


def is_shared() -> bool:
    return mode() == "shared"


# --------------------------------------------------------------- the secret

_secret_lock = threading.Lock()
_secret: bytes | None = None


def secret() -> bytes:
    """The key the owner cookie is signed with.

    Taken from BOUSSOLE_SECRET when set. When it is not, a random key is
    generated for the life of the process: cookies then stop being recognised
    at every restart, so visitors lose their conversation history. That is
    acceptable for a throwaway demonstration and wrong for anything else,
    which is why `warnings()` reports it.
    """
    global _secret
    env = os.environ.get("BOUSSOLE_SECRET", "").strip()
    if env:
        return env.encode("utf-8")
    with _secret_lock:
        if _secret is None:
            _secret = secrets.token_bytes(32)
        return _secret


def warnings() -> list[str]:
    """Deployment problems worth printing at startup. Empty in local mode."""
    out = []
    if is_shared() and not os.environ.get("BOUSSOLE_SECRET", "").strip():
        out.append("BOUSSOLE_SECRET is not set: owner cookies are signed with a key that is "
                   "regenerated at every restart, so visitors lose their conversations.")
    return out


# ---------------------------------------------------------------- the owner

def sign(owner_id: str) -> str:
    mac = hmac.new(secret(), owner_id.encode("utf-8"), hashlib.sha256).hexdigest()[:32]
    return f"{owner_id}.{mac}"


def verify(cookie_value: str) -> str | None:
    """The owner id a cookie carries, or None when it was not signed by us."""
    if not cookie_value or "." not in cookie_value:
        return None
    owner_id, _, mac = cookie_value.rpartition(".")
    if not owner_id or not mac:
        return None
    expected = hmac.new(secret(), owner_id.encode("utf-8"), hashlib.sha256).hexdigest()[:32]
    return owner_id if hmac.compare_digest(mac, expected) else None


def new_owner() -> str:
    return secrets.token_hex(16)


# -------------------------------------------------- the per-owner dataset

_db_lock = threading.Lock()
_db_by_owner: dict[str, str] = {}


def set_dataset(owner: str | None, path: str) -> None:
    if owner is None:
        return
    with _db_lock:
        _db_by_owner[owner] = str(path)


def dataset(owner: str | None, default: str) -> str:
    if owner is None:
        return default
    with _db_lock:
        return _db_by_owner.get(owner, default)


def forget(owner: str | None) -> None:
    if owner is None:
        return
    with _db_lock:
        _db_by_owner.pop(owner, None)


def owner_count() -> int:
    with _db_lock:
        return len(_db_by_owner)
