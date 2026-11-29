"""The repository root, against which every configured input path is resolved."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def repo_path(path: str | Path) -> Path:
    """Resolve a configured path: an absolute path as given (``~`` expanded), a relative one below :data:`ROOT`.

    Run directories are created below ``ROOT / 'logs'`` and the input files of a
    run are recorded relative to :data:`ROOT` too, so a configuration means the
    same files from any working directory.
    """
    return ROOT / Path(path).expanduser()
