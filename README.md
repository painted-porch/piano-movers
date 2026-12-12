# piano-movers

Ants can carry a load much bigger than any one of them through a narrow maze, with no leader and no way to talk.
This repository rebuilds that puzzle in a computer, then hands the ants' choices to AI agents that coordinate only through a shared board, to see whether they can do the same.

The results, with replays of real runs, are at [marcus-ai.dev/piano-movers](https://marcus-ai.dev/piano-movers/), and every run with its cost is on [the record page](https://marcus-ai.dev/piano-movers/record.html).

## Where the puzzle comes from

The puzzle is from Dreyer, Haluts, Korman, Gov, Fonio and Feinerman, "Comparing cooperative geometric puzzle solving in ants versus humans", *PNAS* 122(1) e2414274121 (2024), from Ofer Feinerman's lab at the Weizmann Institute of Science.
They had ants and people move a T-shaped load through two narrow openings between three rooms.
Every length and parameter here comes from the paper and its supplementary appendix.
No code is copied from the authors' repository, which has no licence, and none of the lab's films or figures are copied here; the pages embed the lab's own films where they are published.

## How the AI agents coordinate

The agents coordinate through [Marcus](https://github.com/painted-porch/marcus), an open-source coordination board for AI agents.
A board here is a shared list of cards that agents read and write; no agent sends a message to another.
Each free place on the load where an ant can hold is an open card, and an agent grabs the load by taking a card.
Each turn the physics posts on the board what every held place feels, and the agent holding that place posts what it does: pull in a direction, hold, or let go.
The physics runs outside the board, in [Box2D](https://box2d.org/), one simulated second per turn.

The code reaches Marcus only through its public tools, by way of [marcus-toolkit](https://github.com/painted-porch/marcus-toolkit).
Nothing in Marcus was changed for this work; every run started its own private copy of Marcus at commit `9bc18ec19f08a8a34c3e850f6bbc14fa5106193b`.

## Glossary

| Term | Meaning here |
| --- | --- |
| Rule ant | An agent that follows the paper's model of an ant: a few lines of code with random draws, no AI |
| AI ant | An agent that asks a language model what to do each turn |
| Vision | What an AI ant is shown: only its own grip (`grip`), the whole load (`load`), or the whole board with its walls (`board`) |
| State | Where the load is, in the paper's lettering: `a` start room, `b` dead end, `c` second room, then `e`, `f`, `g`, `h` on the way out |
| Turn | One simulated second, in which every holding agent decides once |

## Where to look in the code first

| File | Purpose |
| --- | --- |
| `piano_movers/geometry.py` | The rooms and loads of Supplementary Tables S1 and S2 |
| `piano_movers/states.py` | The paper's states and how a pose of the load is scored (Table S3, Eq. 2) |
| `piano_movers/ants.py` | The paper's ant model (Supplementary Note 1), rebuilt from its text |
| `piano_movers/world.py` | The load in the puzzle, driven one ant at a time by outside decision-makers |
| `piano_movers/board.py` | The Marcus board as the ants use it: grip cards, what each grip feels, what each ant does |
| `piano_movers/rule_turns.py` | The rule ants, played in turns |
| `piano_movers/ant_brain.py` | The AI ant: its instructions and how its answer is read |
| `piano_movers/model_ants.py` | Asking all holding AI ants at once, under a spending limit |
| `scripts/step7_ai_run.py` | One colony run through a private Marcus board, with AI ants or rule ants |
| `site/` | The pages on marcus-ai.dev, built from the run records by `site/build.py` |

The scripts are numbered in the order the work was done.
Steps 1 to 4 check the rebuilt puzzle and ant model against the paper, step 5 puts rule ants on a real Marcus board, step 6 asks a model single questions, step 7 runs whole colonies, and step 8 re-asks stuck moments.

## Running it

Install the package and run the unit tests, which need no network and no Marcus:

```bash
python3 -m venv .venv
.venv/bin/pip install -e . pytest ruff mypy
.venv/bin/python -m pytest -m unit -q
```

Colony runs also need marcus-toolkit, and runs with AI ants need the Anthropic SDK:

```bash
.venv/bin/pip install anthropic "marcus-toolkit @ git+https://github.com/painted-porch/marcus-toolkit"
```

Check the rebuilt puzzle against the paper (free, no Marcus):

```bash
.venv/bin/python scripts/step1_scoring_check.py runs/step1
```

A colony run needs a checkout of Marcus at release `v0.4.2` (kernel contract 2.2.4, [`docs/architecture/kernel-contract.md`](https://github.com/painted-porch/marcus/blob/v0.4.2/docs/architecture/kernel-contract.md)), the release this repository runs against, and a Python environment that can run its server.
Rule ants cost nothing:

```bash
.venv/bin/python scripts/step7_ai_run.py runs/rule-seed1 --brain rule --seed 1 --max-turns 900 \
  --checkout <a Marcus checkout at v0.4.2> --server-python <python that runs Marcus>
```

AI ants call Claude through the Anthropic API, read the key from `CLAUDE_API_KEY`, and stop at the dollar limit given by `--cap-usd`.
The script removes every other `*_API_KEY` variable before it starts Marcus, so the board itself never calls a model.

```bash
CLAUDE_API_KEY=... .venv/bin/python scripts/step7_ai_run.py runs/haiku-grip-seed1 --brain model \
  --model claude-haiku-5-5 --thinking disabled --vision grip --seed 1 --cap-usd 1 --max-turns 900 \
  --checkout <a Marcus checkout at v0.4.2> --server-python <python that runs Marcus>
```

Each run writes its settings, every turn, every board call and, for AI ants, every model call with its cost into the run folder.
The rule-ant run above passed against `v0.4.2` on 2026-12-11: the load was through at turn 200 after 750 decisions, exactly as on the earlier kernel, and Marcus made no model calls.
The runs published on the site were served by an earlier Marcus commit, named beside each replay.
That kernel wrote its logs into its own checkout and read all of them back on every read of the marks ([issue #1028](https://github.com/painted-porch/marcus/issues/1028)), so each run needed a Marcus checkout of its own.
Release `v0.4.2` writes its logs into the run's own `data/` folder and no longer reads them back, so runs can share one checkout.

## Licence

MIT, see `LICENSE`.
The paper and the lab's films belong to their authors and are not covered by this licence.
