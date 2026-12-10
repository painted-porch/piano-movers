# Before "Piano Movers" goes on marcus-ai.dev

Published on 9 December 2026 on Larry's go ("go with your recommendation and publish on gh-pages"). Rebuild with `--publish` and copy again when the remaining runs end.

## Waiting on Larry

- The headline. The draft uses "Ants carry furniture through a maze without a word. So did thirty AI agents." (Larry 2026-12-09: the story is the agents mimicking ants on a semi-complex task) (`HEADLINE` in `page_story.py`, also on the share card and the front-page card).
- Whether the piano-movers code goes on GitHub, which would let the record page link to it; creating a repository needs his go.
- The go to publish.

## Waiting on runs

- The board-vision colony with thinking at high effort (`step10/think-board-seed1`).
- The large-load rule colony, stopped at turn 200 (`step11/base-rule-large-seed1`).

Both are read by `facts.py`; a rebuild after they end updates every number, and the draft notice names any run still going.

## To switch at publish

- Remove the DRAFT notice (`DRAFT` in `build.py`) and `robots noindex` from the story and record pages; keep `noindex` on the replay pages.
- Add `link rel=canonical`, the og and twitter tags (`og:site_name` "On the Record", image `share-card.png` with its size and alt text).
- Add the GoatCounter script and GitHub's `buttons.js` to the story and record pages.
- Copy `site/piano-movers/` into the `piano-movers/` directory of `gh-pages`, keep its `SOURCE` stamp, apply `front-page-card.html` to the front page, and commit with the house message `Piano Movers: <one sentence>`.

## Already done (2026-12-09)

- Every number on the story page, the record page and the share card is read from the run records by `facts.py` (unit tests in `tests/unit/test_site_facts.py`).
- Story: hero ledger, the real experiment with the lab's videos embedded and credited, the setup with the instructions word for word, Exhibits A to F, what this says about Marcus, the limits, and the total model cost.
- Record page: definitions with a worked example of the test used, one section per batch with its runs, what it cost with list prices, what went wrong, method and limits.
- Share card (1600 by 900) and front-page card.
- Checked by eye at 1400 and 390 pixels wide, with nothing wider than the screen on a phone.
