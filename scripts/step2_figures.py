"""
Draw step 2's pictures from its traces: carriers over time against Eq. 12, and the loads' paths.

Usage
-----
    .venv/bin/python scripts/step2_figures.py STEP2_DIR
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from piano_movers.ants import LARGE, SMALL, equilibrium_carriers


def main() -> int:
    """Write carriers.png and paths.png into the step 2 folder."""
    out = Path(sys.argv[1])
    traces = np.load(out / "traces.npz")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, size, params in zip(axes, ("small", "large"), (SMALL, LARGE), strict=True):
        runs = [traces[k] for k in traces.files if k.startswith(size + "_")]
        n = min(len(r) for r in runs)
        counts = np.array([r[:n, 7] for r in runs])
        t = runs[0][:n, 0]
        for r in counts[:5]:
            ax.plot(t, r, color="#9aa7b8", lw=0.6)
        ax.plot(t, counts.mean(axis=0), color="#1f4e8c", lw=2, label="average of 100 runs")
        ax.axhline(equilibrium_carriers(params), color="#c0392b", ls="--", lw=1.5,
                   label=f"the paper's formula (Eq. 12): {equilibrium_carriers(params):.1f}")
        ax.axvspan(200, 400, color="#f3f0e6", zorder=0, label="window the rule averages over")
        ax.set_title(f"{size} load ({params.n_max} places to hold): ants holding it", fontsize=10)
        ax.set_xlabel("seconds")
        ax.set_ylabel("ants on the load")
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "carriers.png", dpi=120)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, size in zip(axes, ("small", "large"), strict=True):
        runs = [traces[k] for k in traces.files if k.startswith(size + "_")][:12]
        for r in runs:
            ax.plot(r[:, 1] - r[0, 1], r[:, 2] - r[0, 2], lw=0.8)
        ax.plot(0, 0, "ko", ms=4)
        ax.set_aspect("equal")
        ax.set_title(f"{size} load: 12 runs of 400 s in open space\n(informed ants know the way is to the right)",
                     fontsize=10)
        ax.set_xlabel("cm")
        ax.set_ylabel("cm")
    fig.tight_layout()
    fig.savefig(out / "paths.png", dpi=120)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
