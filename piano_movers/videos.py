"""
Make each finished run's video once, on request, and keep it outside the run.

The live view offers a video of any finished run for download. Rendering one
takes a minute or two, so it runs in the background: the first request starts
it, later requests report progress, and the finished file is served from a
folder of its own. Run folders are never written to, so making a video can
never change a run's record.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

Render = Callable[[Path, Path], None]
"""A renderer: given a run folder and an output path, write the run's video there or raise."""


class Videos:
    """
    Make and keep the videos of finished runs.

    Parameters
    ----------
    folder : Path
        Where the videos are kept, one ``<run name>.mp4`` each.
    render : Render
        What makes one video.
    workers : int
        How many videos may be made at once.
    """

    def __init__(self, folder: Path, render: Render, workers: int = 2) -> None:
        self.folder, self.render = folder, render
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._busy: dict[str, Future[None]] = {}
        self._failed: set[str] = set()
        self._lock = threading.Lock()

    def path(self, run: Path) -> Path:
        """Return where a run's video is kept."""
        return self.folder / f"{run.name}.mp4"

    def request(self, run: Path) -> str:
        """
        Ask for a run's video, starting it if it is neither made nor being made.

        Parameters
        ----------
        run : Path
            The run's folder.

        Returns
        -------
        str
            ``"unfinished"`` when the run has no result yet (nothing is
            started); ``"rendering"`` while the video is being made;
            ``"ready"`` when a video newer than the run's result exists;
            ``"failed"`` once after a render failed, so that the next request
            tries again.
        """
        result = run / "results.json"
        if not result.exists():
            return "unfinished"
        out = self.path(run)
        with self._lock:
            busy = self._busy.get(run.name)
            if busy is not None:
                if not busy.done():
                    return "rendering"
                del self._busy[run.name]
            if run.name in self._failed:
                self._failed.discard(run.name)
                return "failed"
            if out.exists() and out.stat().st_mtime >= result.stat().st_mtime:
                return "ready"
            self.folder.mkdir(parents=True, exist_ok=True)
            self._busy[run.name] = self._pool.submit(self._make, run, out)
            return "rendering"

    def wait(self) -> None:
        """Block until every video being made is finished (for tests and shutdown)."""
        with self._lock:
            busy = list(self._busy.values())
        for future in busy:
            future.result()

    def _make(self, run: Path, out: Path) -> None:
        """Render into a partial file and move it into place, so a half-made video is never served."""
        part = out.with_name(out.stem + ".part.mp4")
        try:
            self.render(run, part)
            part.replace(out)
        except Exception:  # noqa: BLE001 - any failure is reported to the viewer as "failed"
            part.unlink(missing_ok=True)
            with self._lock:
                self._failed.add(run.name)
