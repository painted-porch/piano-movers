"""
Move a run's kernel logs out of the kernel checkout, so the next run does not read them.

A kernel older than release 0.4.0 writes its conversation logs into
``<checkout>/logs/`` and re-reads every one of them on every read of the marks
(marcus #1028); logs left by one run would slow the next. After each run they
are moved into the run's own folder, where they also stay with the run's
record. The release this repository runs against, 0.4.2, writes them into the
run's data directory instead, and then there is nothing here to move.
"""

from __future__ import annotations

import shutil
from pathlib import Path


def stow_logs(checkout: Path, run_dir: Path, since: float) -> list[Path]:
    """
    Move every log file the kernel wrote into its checkout since a time into a run's folder.

    Parameters
    ----------
    checkout : Path
        The kernel checkout the run's server served from.
    run_dir : Path
        The run's folder; files go to ``<run_dir>/kernel-logs/``, keeping
        their place under ``logs/``.
    since : float
        The run's start, as a Unix time; files last written before it stay.

    Returns
    -------
    list[Path]
        Where each moved file now is.
    """
    source = checkout / "logs"
    moved: list[Path] = []
    if not source.is_dir():
        return moved
    for path in sorted(source.rglob("*")):
        if path.is_file() and path.stat().st_mtime >= since:
            target = run_dir / "kernel-logs" / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), target)
            moved.append(target)
    return moved
