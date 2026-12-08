"""
Unit tests for moving a run's kernel logs out of the kernel checkout.
"""

import os
from pathlib import Path

import pytest

from piano_movers.logs import stow_logs

pytestmark = pytest.mark.unit


class TestStowLogs:
    """Test suite for stow_logs."""

    def test_moves_logs_written_since_the_run_began(self, tmp_path: Path) -> None:
        """Log files written during the run move to the run's folder; older ones stay."""
        logs = tmp_path / "checkout" / "logs" / "conversations"
        logs.mkdir(parents=True)
        old, new = logs / "conversations_old.jsonl", logs / "conversations_new.jsonl"
        old.write_text("x\n")
        os.utime(old, (1000, 1000))
        new.write_text("y\n")
        moved = stow_logs(tmp_path / "checkout", tmp_path / "run", since=2000)
        assert ([p.name for p in moved], old.exists(), new.exists()) == (["conversations_new.jsonl"], True, False)
