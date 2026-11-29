from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _absolute(arg: str) -> str:
    try:
        p = Path(arg)
        return str(p.resolve()) if not p.is_absolute() and p.exists() else arg
    except (OSError, ValueError):
        return arg


def enter_project() -> Path:
    if Path.cwd().resolve() != ROOT:
        sys.argv[1:] = [_absolute(a) for a in sys.argv[1:]]
        os.chdir(ROOT)
    return ROOT
