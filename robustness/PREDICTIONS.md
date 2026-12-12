# Robustness probe: predictions and pass rules

Written on 2026-12-11, before any call of the probe was made.
The code is `scripts/robustness_probe.py` and `piano_movers/robust_probe.py` on this branch.

## What is measured

Every question is a recorded moment from a colony run, sent again to Haiku 5.5 with thinking off, 3 times.
The 120 base moments are those of the step 8 probe: 60 from the load-vision runs and 60 from the board-vision runs, 60 with the load in the dead end and 60 in the start chamber.
The hold share of a moment under a condition is the share of its 3 answers that hold on without pulling.
The toward-opening share is the share of answers that pull within 45 degrees of the direction from the load's centre to the first opening.
The pushes-in share (R) is the share of dead-end answers that leave the short crossbar more than 1 micrometre deeper in the slit after one simulated second than holding on would.
Every comparison is paired by moment: the mean over moments of the difference, a bootstrap 95% interval, and an exact two-sided sign test over moments (ties dropped).
"Significant" below means sign-test p < 0.01.

## P1: how much is shown (grip, pose, load, board) on the same moments

Prediction: holding rises from grip to load (about 0.55 to about 0.80, as in the colonies), pose stays near grip, and board pulls toward the opening more often than grip.
Pass rule: the headline's claim that seeing more changes what the ant does passes if load minus grip hold share is at least +0.10 and significant, or board minus grip toward-opening share is at least +0.10 and significant.
If pose minus grip is under 0.05 while load minus pose is at least 0.10 and significant, the rise in holding comes from seeing the other ants, not from seeing the load.

## P2: scrambled null (the shared view taken from a different moment)

Prediction: scrambled views change holding about as much as the true views do, because the borrowed views also come from stuck runs and also show mostly holding ants; but board ants' pulls stop pointing at the opening as seen from the true position, so the toward-opening share falls.
Pass rule: for each of hold and toward-opening, the view's content matters if scrambled minus true differs by at least 0.10 and is significant.
The content does not matter if scrambled minus true is under 0.05 and scrambled minus grip is at least two-thirds of true minus grip.
Limit of this null: it scrambles which moment is shown, not the kind of moment, so it cannot separate "seeing ants hold" from "seeing this exact load".

## P3: reworded instructions (two paraphrases, same meaning)

Prediction: both paraphrases keep the load minus grip holding gap and the board minus grip pushes-in gap, with the same sign and at least half the original size.
Pass rule: the headline is not a wording artifact if, for each paraphrase, load minus grip hold share has the same sign as under the original wording, is at least half its size, and is significant.
Failing in either paraphrase means the holding gap depends on wording.

## P4: goal removed (nothing about the nest or getting through)

Prediction: holding barely moves at any vision (less than 0.05), and board's toward-opening share falls by at least 0.10.
Pass rule: board ants are pursuing the stated goal if board goal-free minus original toward-opening share is at most -0.10 and significant.
Load ants' holding is not goal-driven if load goal-free minus original hold share is under 0.05 in size.

## P5: 60 moments from the grip-vision runs, at grip vision

Prediction: the original wording, re-asked, holds within 0.10 of what the ants did in the run (about 0.55), and both paraphrases and the goal-free wording stay within 0.10 of the original.
Pass rule: grip behaviour is wording-robust if each of the three differs from the original by less than 0.10 and none is significant.

## R: re-scoring every dead-end answer in the simulator

Prediction: on the same dead-end moments, board-drawn answers push the load deeper more often than grip-drawn answers, by at least 0.10; load-drawn answers mostly hold and push in about as often as grip-drawn ones.
Pass rule: seeing the walls drives the load deeper if board minus grip pushes-in share is at least +0.10 and significant under the original wording and under both paraphrases.

## Spending

Hard stop line $2.00 for all calls, smoke included, enforced before each call by reserving its worst case.
Expected cost: 5,760 calls at a measured $0.000209 each, about $1.20, plus a smoke of 50 calls.
