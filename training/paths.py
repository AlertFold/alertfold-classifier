"""Keeps the files that a command line names inside this repository and its cache.

ALERTFOLD_DATA_DIR allows one more folder, for data that is kept elsewhere.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT = os.path.realpath(Path(__file__).resolve().parent.parent)
CACHE = os.path.realpath(Path.home() / ".cache/alertfold-classifier")
EXTRA = os.path.realpath(os.path.expanduser(os.environ.get("ALERTFOLD_DATA_DIR") or ROOT))


def safe_path(path: str | os.PathLike[str]) -> Path:
    """The real path, if it is in one of the folders above. Fails for any other."""
    resolved = os.path.realpath(os.path.expanduser(path))
    if resolved == ROOT or resolved.startswith(ROOT + os.sep):
        return Path(resolved)
    if resolved == CACHE or resolved.startswith(CACHE + os.sep):
        return Path(resolved)
    if resolved == EXTRA or resolved.startswith(EXTRA + os.sep):
        return Path(resolved)
    raise ValueError(f"{path} is outside {ROOT} and {CACHE}. Set ALERTFOLD_DATA_DIR to allow another folder.")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Adds a line that survives a crash, also after a line that a crash cut short."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    with path.open("ab+") as f:
        if f.seek(0, os.SEEK_END):
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                line = b"\n" + line
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
