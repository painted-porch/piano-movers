# piano-movers

A rebuild of the ant and human piano-movers puzzle of Dreyer, Haluts, Korman, Gov, Fonio and Feinerman, "Comparing cooperative geometric puzzle solving in ants versus humans", PNAS 122(1) e2414274121, 2025.

Every length and parameter comes from the paper and its supplementary appendix.
No code is copied from the authors' repository, which has no licence.

## What is here

| File | Purpose |
| --- | --- |
| `piano_movers/geometry.py` | The boards and loads of Supplementary Tables S1 and S2, and the load points L1 to L6 |
| `piano_movers/states.py` | The paper's states and transition regions (Table S3), exact collision checks, and path length (Eq. 2) |
| `piano_movers/cspace.py` | The discretized configuration space: free poses, state pieces, the state map, and shortest routes |
| `scripts/step1_scoring_check.py` | Step 1: checks the puzzle and its scoring against the paper before any ant is simulated |

## Running

```bash
python3 -m venv .venv && .venv/bin/pip install -e . pytest ruff mypy
.venv/bin/python -m pytest -q
.venv/bin/python scripts/step1_scoring_check.py ~/marcus-experiments/piano-movers/step1
```
