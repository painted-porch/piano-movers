# Reworded colonies (C2): prediction and pass rule

Written on 2026-12-11, before any paid call of these colonies.

## What runs

Six colonies, exactly as the step 7 Haiku colonies except for the instructions' wording.
Haiku 5.5 with thinking off, 4096-token answer allowance, 30 agents, the small skirted puzzle, one-second turns, 900 turns at most, seeds 1 to 3.
Grip vision and load vision, three colonies each.
The instructions are paraphrase B of `piano_movers/robust_probe.py` (`--wording reworded-b`), which says the same things as the original in other words, laid out as labelled parts.
The turn messages are unchanged.
Each colony runs on its own Marcus copy pinned at `9bc18ec19f08a8a34c3e850f6bbc14fa5106193b`.

Stop lines, enforced in code before every turn's calls by reserving their worst case: $0.60 per grip colony and $1.50 per load colony.
Together these cannot pass $6.30, under the $7.00 line for all six.

## Why paraphrase B

In the frozen-moment probe, paraphrase B raised how often grip-vision ants held on without pulling from 0.517 to 0.722 on 60 moments from the grip runs (+0.206, sign test p = 3e-6).
In the free rule-ant sweep, colonies that hold on that often solve much less often (rule ants holding 67% of the time solved 13 of 50 by second 620; holding 84%, 2 of 50).
So paraphrase B is the harder test of whether grip vision's 5 of 5 survives a change of wording.

## Prediction

Reworded grip colonies hold on in about 0.70 of their answers and solve 1 of 3 by turn 620.
Reworded load colonies hold on in about 0.84 of their answers and solve 0 of 3 by turn 620.

## Pass rule

Solved means every part of the load past the second wall, judged at turn 620 (the judging turn agreed before the baselines) and reported at turn 900 too.
The headline survives rewording if reworded grip solves at least 2 of 3 by turn 620 and reworded load solves at most 1 of 3 by turn 620.
If reworded grip solves at most 1 of 3 by turn 620, grip vision's 5 of 5 depends on the wording of the instructions.
If reworded load solves at least 2 of 3 by turn 620, load vision's 0 of 5 depends on the wording.

## Limits

Three colonies per vision cannot by themselves separate an effect from chance: 3 of 3 against 0 of 3 has a one-sided Fisher p of 0.05.
The result is read against the pass rule above, not as a test of its own.
