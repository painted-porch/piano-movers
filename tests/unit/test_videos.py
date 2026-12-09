"""
Unit tests for making run videos on request from the live view (no rendering, no ffmpeg).
"""

import json
import os
import threading
from pathlib import Path

import pytest

from piano_movers.videos import Videos

pytestmark = pytest.mark.unit


def finished(root: Path, name: str, at: float = 1000.0) -> Path:
    """Return a run folder that has a result written at the given time."""
    run = root / name
    run.mkdir()
    (run / "results.json").write_text(json.dumps({"solved": True}))
    os.utime(run / "results.json", (at, at))
    return run


class FakeRender:
    """Stands in for the renderer: records what it was asked and can be released on demand."""

    def __init__(self) -> None:
        self.asked: list[tuple[Path, Path]] = []
        self.release = threading.Event()

    def __call__(self, run: Path, out: Path) -> None:
        self.asked.append((run, out))
        self.release.wait(2)
        out.write_bytes(b"mp4")


class TestVideos:
    """Test suite for Videos, which makes each finished run's video once and serves it."""

    def test_unfinished_run_has_no_video(self, tmp_path: Path) -> None:
        """A run still going cannot be filmed to its end, so no video is started."""
        run = tmp_path / "haiku-load-seed1"
        run.mkdir()
        render = FakeRender()
        assert (Videos(tmp_path / "v", render).request(run), render.asked) == ("unfinished", [])

    def test_first_request_starts_one_render(self, tmp_path: Path) -> None:
        """Asking twice while a video is being made starts it only once."""
        run, render = finished(tmp_path, "haiku-grip-seed1"), FakeRender()
        videos = Videos(tmp_path / "v", render)
        states = [videos.request(run), videos.request(run)]
        render.release.set()
        videos.wait()
        assert (states, len(render.asked)) == (["rendering", "rendering"], 1)

    def test_made_video_is_ready_and_kept_outside_the_run(self, tmp_path: Path) -> None:
        """Once made, the video is ready, lives in the videos folder and the run folder is untouched."""
        run, render = finished(tmp_path, "haiku-grip-seed1"), FakeRender()
        render.release.set()
        videos = Videos(tmp_path / "v", render)
        videos.request(run)
        videos.wait()
        assert (videos.request(run), videos.path(run), sorted(p.name for p in run.iterdir())) == \
            ("ready", tmp_path / "v" / "haiku-grip-seed1.mp4", ["results.json"])

    def test_video_older_than_the_result_is_made_again(self, tmp_path: Path) -> None:
        """A video made before the run's result changed is stale and is rendered afresh."""
        run, render = finished(tmp_path, "haiku-grip-seed1", at=2000.0), FakeRender()
        (tmp_path / "v").mkdir()
        old = tmp_path / "v" / "haiku-grip-seed1.mp4"
        old.write_bytes(b"old")
        os.utime(old, (1000.0, 1000.0))
        render.release.set()
        videos = Videos(tmp_path / "v", render)
        assert videos.request(run) == "rendering"

    def test_failed_render_reports_failure_and_can_be_retried(self, tmp_path: Path) -> None:
        """A render that raises is reported as failed, and the next request tries again."""
        run = finished(tmp_path, "haiku-grip-seed1")
        calls: list[int] = []

        def broken(_: Path, __: Path) -> None:
            calls.append(1)
            raise RuntimeError("ffmpeg missing")

        videos = Videos(tmp_path / "v", broken)
        videos.request(run)
        videos.wait()
        assert (videos.request(run), len(calls)) == ("failed", 1)
