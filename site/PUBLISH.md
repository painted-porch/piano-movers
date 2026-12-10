# "Piano Movers" on marcus-ai.dev

Published on 9 December 2026 on Larry's go ("go with your recommendation and publish on gh-pages").
Republished the same night once the last two runs ended: the board-vision colony with thinking at high effort (`step10/think-board-seed1`, Maria M-0107) and the large-load rule colony stopped at turn 200 (`step11/base-rule-large-seed1`, M-0105).
No run is pending; every number on the pages is final unless new runs are added.

## The code on GitHub

Larry approved a repository on 10 December 2026 ("Yes piano-movers code gets its own github repository").
It was created private, as `painted-porch/piano-movers`, like the other experiment repositories in the organization.

## Still waiting on Larry

- Whether `painted-porch/piano-movers` is made public. Once it is, the record page and the share card's "Open source · MIT" can link to it; until then they do not, since readers could not open a private repository.

## How to republish

1. Rebuild: `.venv/bin/python site/build.py --publish`.
   Publish mode leaves out any run still going, swaps the draft notice and `noindex` for the canonical, og and twitter tags, and adds the GoatCounter and `buttons.js` scripts.
2. Check the story and record pages by eye at 1400 and 390 pixels wide.
3. Copy `site/piano-movers/` into `~/dev/marcus-site/piano-movers/` with `rsync -a --delete --exclude SOURCE`, then update the commit in `piano-movers/SOURCE`.
   `~/dev/marcus-site` is a checkout of `painted-porch/marcus-site`, branch `gh-pages`, which replaced the kernel repository's `gh-pages` as the site's home on 10 December 2026 (painted-porch/marcus#947).
   Before pushing, check which repository serves the domain with `gh api repos/painted-porch/marcus-site/pages --jq .cname`.
   If it is not `marcus-ai.dev` yet, the domain switch in #947 has not happened, and a push to `marcus-site` alone does not reach marcus-ai.dev; ask in #947 how to publish before going further.
4. Commit there with `PRE_COMMIT_ALLOW_NO_CONFIG=1` and the house message `Piano Movers: <one sentence>`, and push without force.
5. Check that the Pages build reached the new commit and that every page returns 200.

## What the pages hold

- Every number on the story page, the record page and the share card is read from the run records by `facts.py` (unit tests in `tests/unit/test_site_facts.py`).
- Story: hero ledger, the real experiment with the lab's videos embedded and credited, the setup with the instructions word for word, Exhibits A to F, what this says about Marcus, the limits, and the total model cost.
- Record page: definitions with a worked example of the test used, one section per batch with its runs, the large colony's turn times by block of 50 turns with the board-read times, what it cost with list prices, what went wrong, method and limits.
- Share card (1600 by 900) and front-page card.
