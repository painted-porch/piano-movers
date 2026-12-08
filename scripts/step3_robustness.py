"""
Step 3: check that the open-space results do not depend on the two settings the paper does not give.

The paper publishes damping times mass, not the load's mass, and gives no
physics time step. Step 2 used a settling time of 0.1 s (which sets the mass)
and a time step of 0.005 s. This reruns step 2's 100 seeds of each load with:

- "half step": settling 0.1 s, time step 0.0025 s;
- "half settling": settling 0.05 s, time step 0.0025 s (the step must halve
  too, to keep damping times step at or below 0.05, see ``piano_movers.ants``).

Preregistered rule (fixed before any run, committed with this script):
    For both loads and both variants, each of five measures averaged over the
    100 runs must lie within 5% of step 2's value: mean carriers (200-400 s),
    mean speed, mean turning speed, mean order parameter, and straightness
    (net distance over distance travelled). All 20 comparisons must hold.

Usage
-----
    .venv/bin/python scripts/step3_robustness.py STEP2_DIR OUT_DIR [--runs 100] [--workers 12]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from step2_ant_count import DURATION, SIZES, summarise  # type: ignore[import-not-found]

from piano_movers.ants import Colony

VARIANTS = {"half step": (0.1, 0.0025), "half settling": (0.05, 0.0025)}
MEASURES = ("mean_carriers", "speed_cm_per_s", "turning_rad_per_s", "order_parameter_mean",
            "straightness_net_over_travelled")
LIMIT = 0.05


def one_run(variant: str, size: str, seed: int) -> tuple[str, str, int, np.ndarray]:
    """Run one open-space colony with a variant's settings."""
    relax, step = VARIANTS[variant]
    load, params, _ = SIZES[size]
    trace = Colony(load, params, seed=seed, relax=relax, max_step=step).run(DURATION)
    return variant, size, seed, trace.array()


def main() -> int:
    """Run both variants, compare with step 2, and write results.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("step2", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    baseline = {s["load"]: s for s in json.loads((args.step2 / "results.json").read_text())["sizes"]}
    begun = time.time()
    jobs = [(v, size, seed) for v in VARIANTS for size in SIZES for seed in range(1, args.runs + 1)]
    runs: dict[tuple[str, str], dict[int, np.ndarray]] = {(v, s): {} for v in VARIANTS for s in SIZES}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for variant, size, seed, samples in pool.map(one_run, *zip(*jobs, strict=True)):
            runs[(variant, size)][seed] = samples
    comparisons = []
    for (variant, size), by_seed in runs.items():
        summary = summarise(size, by_seed)
        for measure in MEASURES:
            base, now = float(baseline[size][measure]), float(summary[measure])  # type: ignore[arg-type]
            change = (now - base) / base
            comparisons.append({"variant": variant, "load": size, "measure": measure, "step2": base,
                                "variant_value": now, "relative_change": change, "within_5_percent": abs(change) <= LIMIT})
    result = {"seconds": round(time.time() - begun, 1), "variants": {k: {"settling_s": v[0], "time_step_s": v[1]}
                                                                      for k, v in VARIANTS.items()},
              "comparisons": comparisons, "passes": all(c["within_5_percent"] for c in comparisons)}
    (args.out / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
