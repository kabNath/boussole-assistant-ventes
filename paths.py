"""Where the application finds the files it ships with.

Boussole runs two ways, and they put its assets in different places:

  * from a checkout -- static/, demo/, docs/ sit next to the modules;
  * from an installation -- the modules land in site-packages and the data
    files in <prefix>/share/boussole/, because data next to a top-level
    module is not something a wheel carries.

An installed copy that cannot find static/ serves an empty interface, which is
how this module came to exist: the first clean-environment install produced
exactly that. So asset lookup is explicit and ordered, and `missing()` reports
what could not be found rather than letting the application start broken.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def candidates(name: str) -> list[Path]:
    """Every place `name` could legitimately be, best first."""
    out = [HERE / name, Path(sys.prefix) / "share" / "boussole" / name]
    base = os.environ.get("BOUSSOLE_SHARE", "").strip()
    if base:
        out.insert(0, Path(base) / name)
    out.append(Path.cwd() / name)
    return out


def asset_dir(name: str) -> Path:
    """The directory shipped under `name`, or the checkout path when absent.

    Returning the checkout path for something missing keeps the error at the
    point of use ("static/index.html not found") instead of at import time.
    """
    for p in candidates(name):
        if p.is_dir():
            return p
    return HERE / name


def asset(name: str) -> Path | None:
    """A shipped file, or None."""
    for p in candidates(name):
        if p.is_file():
            return p
    return None


def missing(*names: str) -> list[str]:
    """Which of these assets this installation cannot find."""
    return [n for n in names if not any(p.exists() for p in candidates(n))]
