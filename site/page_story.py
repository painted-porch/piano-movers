"""
The story page of "Piano Movers", rendered from the facts in ``facts.gather()``.

Every number is taken from the facts. The prose is written for a reader who
has never worked with AI agents, ants or this project, in the style of the
site's other experiment pages.
"""

from __future__ import annotations

import html
from typing import Any

from facts import DEAD_END

WORDS = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
         9: "nine", 10: "ten", 12: "twelve", 15: "fifteen", 30: "thirty"}

#: The page's headline: a provocative question or claim, then the answer in italics (house style).
HEADLINE = ("Ants carry furniture through a maze without a word.",
            "So did thirty AI agents.")

#: What a stuck agent said, word for word (step7/haiku-load-seed1, turn 234, ant-017, state b, action hold).
QUOTE = ("The load is nearly stationary and everyone is holding without pulling, so the group is stalled. "
         "I don't know where the opening is, and pulling blindly risks wedging the load, so I'll hold and wait "
         "for the others to move it.")


def in_words(n: int) -> str:
    """Write a small whole number in words, as the site does in running text; larger ones stay as digits."""
    return WORDS.get(n, f"{n:,}")


def chance(p: float) -> str:
    """Say how often luck alone would give a result, as "about 1 time in N"."""
    return f"about 1 time in {round(1 / p):,}"


def stalls(group: dict[str, Any]) -> str:
    """
    Say in how many runs a group stalled, that is, did not get the load out.

    Parameters
    ----------
    group : dict[str, Any]
        A group's ``solved`` and ``n``.

    Returns
    -------
    str
        For example "in all 3 runs" or "in 4 runs of 5".
    """
    stalled, n = group["n"] - group["solved"], group["n"]
    return f"in all {n} runs" if stalled == n else f"in {stalled} runs of {n}"


def money(usd: float) -> str:
    """Dollars to the cent."""
    return f"${usd:,.2f}"


def tally(rows: list[tuple[str, list[dict[str, Any]], str]]) -> str:
    """
    Draw one row of squares per colony, one square per run: filled when the run got the load out.

    Parameters
    ----------
    rows : list[tuple[str, list[dict[str, Any]], str]]
        For each colony its label, its runs (from ``facts.read_run``) and the words beside it.

    Returns
    -------
    str
        The figure's HTML, with a text description for screen readers.
    """
    lines, said = [], []
    for label, runs, note in rows:
        solved = sum(r["outcome"] == "solved" for r in runs)
        cells = "".join(
            f'<i class="{"ok" if r["outcome"] == "solved" else "run" if r["outcome"] == "running" else "no"}"'
            f' title="{html.escape(_cell_title(r))}"></i>' for r in runs)
        lines.append(f'<div class="trow"><span class="who">{label}</span><span class="cells">{cells}</span>'
                     f'<span class="val">{solved} of {len(runs)}</span><span class="note">{note}</span></div>')
        said.append(f"{label}: {solved} of {len(runs)} got the load out")
    return (f'<div class="tally" role="img" aria-label="{html.escape(". ".join(said))}.">' + "".join(lines) +
            '<div class="tkey" aria-hidden="true"><span><i class="ok"></i>got the load out</span>'
            '<span><i class="no"></i>did not</span></div></div>')


def _cell_title(run: dict[str, Any]) -> str:
    """A square's hover text: the seed and how the run ended."""
    seed = run["config"].get("seed")
    if run["outcome"] == "solved":
        return f"Seed {seed}: out in {run['turns']} turns"
    if run["outcome"] == "running":
        return f"Seed {seed}: still running at turn {run['turns']}"
    return f"Seed {seed}: not out after {run['turns']} turns ({run['outcome']})"


def probe_chart(probe: dict[str, Any]) -> str:
    """
    Draw the dead-end answers of each model as one bar split three ways.

    Parameters
    ----------
    probe : dict[str, Any]
        ``facts["probe"]``.

    Returns
    -------
    str
        The figure's HTML: for each model, its answers that drew the load out
        (green), made no difference (grey) and pushed it deeper (red), each
        part labelled with its count.
    """
    rows, said = [], []
    for row in probe["rows"]:
        n = row["answers"]
        parts = [("out", row["draws_out"]), ("same", row["no_difference"]), ("in", row["pushes_in"])]
        segs = "".join(f'<span class="seg {k}" style="width:{100 * v / n:.2f}%">{v if v >= 12 else ""}</span>'
                       for k, v in parts if v)
        rows.append(f'<div class="srow"><span class="who">{row["brain"]}</span><span class="stack">{segs}</span></div>')
        said.append(f'{row["brain"]}: {row["draws_out"]} drew it out, {row["no_difference"]} made no difference,'
                    f' {row["pushes_in"]} pushed it deeper')
    return (f'<div class="stacks" role="img" aria-label="Out of {probe["rows"][0]["answers"]} answers each. '
            f'{html.escape("; ".join(said))}.">' + "".join(rows) +
            '<div class="tkey" aria-hidden="true"><span><i class="out"></i>drew the load back out</span>'
            '<span><i class="same"></i>no difference</span><span><i class="in"></i>pushed it deeper</span></div></div>')


def _pct(part: int, whole: int) -> int:
    """A share as a whole percentage."""
    return round(100 * part / whole)


def panels(f: dict[str, Any], replays: dict[str, dict[str, str]]) -> str:
    """
    Write the page's panels.

    Parameters
    ----------
    f : dict[str, Any]
        ``facts.gather()``.
    replays : dict[str, dict[str, str]]
        For each replay shown, its ``caption`` and ``aspect``.

    Returns
    -------
    str
        The panels' HTML, in order.
    """
    rule, chance_, grip, load, board = f["rule"], f["chance"], f["grip"], f["load"], f["board"]
    dice, hold, t, c = f["dice"], f["hold"], f["tests"], f["choices"]
    think, probe = f["think"], f["probe"]
    rw, hs, rb = f["reworded"], f["holding"], f["robust"]
    rw_spent = sum(r["spent"] for v in ("grip", "load") for r in rw[v]["runs"])
    grip_caps = sorted(r["turns"] for r in rw["grip"]["runs"] if r["outcome"] == "spending limit")
    reached = sum(any(s in ("c", "e", "e'", "f", "g", "h") for s in r["states"]) for r in chance_["runs"])
    seeing = load["runs"] + board["runs"]
    caps = sorted(r["turns"] for r in seeing if r["outcome"] == "spending limit")
    rows = {r["brain"]: r for r in probe["rows"]}
    opus, fable = rows["Opus 5.5"], rows["Fable 5.2"]
    g_off, l_off = c["grip_off_seed1"], c["load_off_seed1"]
    g_on, l_on, b_on = c["think"].get("grip"), c["think"].get("load"), c["think"].get("board")
    b_off = c["board_off_seed1"]

    def anim(stem: str, title: str, fallback: str) -> str:
        r = replays[stem]
        return (f'<figure><div class="anim" data-anim style="aspect-ratio:{r["aspect"]}"><iframe src="replay/{stem}.html"'
                f' title="{title}" loading="lazy" scrolling="no"></iframe><div class="fallback">{fallback}</div></div>'
                f'<figcaption>{r["caption"]}</figcaption>__KEY__</figure>')

    def cap(title: str, sub: str, meta: str) -> str:
        return (f'<div><div class="record-cap"><div class="rc-title">{title}<span class="rc-sub"> {sub}</span></div>'
                f'<div class="rc-meta">{meta}</div></div><div class="record-rule" style="margin-top:9px"></div>'
                f'<div class="record-rule d"></div></div>')

    tb = think.get("board")
    board_think = "" if tb is None else (
        f"out in {tb['turns']} turns" if tb["outcome"] == "solved"
        else f"still running at turn {tb['turns']}" if tb["outcome"] == "running"
        else f"no money left at turn {tb['turns']}")
    board_row = ("" if tb is None else f'<div class="row"><span>Seeing the whole room</span><span class="v"><span class="nw">{board_think}</span>'
                 f' · <span class="nw">thinking off: {board["solved"]} of {board["n"]}</span></span></div>')
    which = ("one colony of each kind" if len(think) == 3
             else "one colony feeling only its grip and one seeing the whole load")
    think_spent = sum(r["spent"] for r in think.values())
    large = f["large"]

    out = []
    out.append(f"""<section class="panel" id="p0"><div class="inner">
  <div class="mh-block">
    <div class="mh"><span class="mh-brand">Piano Movers</span><span class="mh-file">File № 6 · Dec 2026</span></div>
    <div class="rule-strong" style="margin-top:9px"></div><div class="rule-hair"></div>
  </div>
  __DRAFT__
  <span class="eyebrow">An experiment, with every run on the record</span>
  <h1>{HEADLINE[0]} <span class="grad">{HEADLINE[1]}</span></h1>
  <p class="standfirst">Marcus is open-source software for running AI agents as a team. The agents never message each other. They share one board, take their work from it, and write down what they did. This page puts that to a test that ants pass every day: carrying something too big for any one of them through a gap it barely fits.</p>
  <p class="byline">By Lawrence Gray, PhD, Gray Labs, who built Marcus. The puzzle, and the films of real ants and people on this page, come from a study by Ofer Feinerman's lab at the Weizmann Institute of Science, published in <i>PNAS</i> in December 2024. Its authors took no part in this work, and nothing here implies their endorsement. Every run on this page left a record, and <a href="record.html">the record page</a> lists each one with what it cost.</p>
  <p class="byline"><b>Corrected 11 December 2026.</b> This page first said that seeing more made the agents worse. Further tests showed that the outcome turned on how often the agents pulled, which the wording of their instructions changed as much as what they saw. <a href="#p8b">Exhibit G</a> has the tests, and <a href="record.html#correction">the record</a> says what changed.</p>
  <div class="problem">
    <span class="ledg-tag">Thirty AI agents · one T-shaped load · two narrow openings</span>
    <div class="ledg-sub"><b>Picture thirty movers and one awkward piece of furniture.</b> The load is shaped like a T, and it has to pass through two narrow openings, one in each of two walls. Each mover is an AI agent, which is one copy of an AI model making its own choices. An agent holds the load at one place, and once a second it chooses to pull, hold on or let go. Nobody can talk. In the first version an agent knows only what its own grip feels, the way an ant does.</div>
    <div class="ledg-stat"><span class="ledg-num green">{grip['solved']} of {grip['n']}</span><span class="ledg-cap">runs got the load out when each agent felt only its own grip. That is at least as well as agents following the real ants' habits ({rule['solved']} of {rule['n']}), and far better than agents that pulled at random ({chance_['solved']} of {chance_['n']}).</span></div>
    <div class="ledg-sub">Then I let each agent see the whole load as well: where it was, how it moved, and where every other agent was pulling. The same colony got the load out {load['solved']} times in {load['n']}. It pushed the load into a dead end, and there most agents held still, each waiting for somebody else to move it.</div>
    <div class="ledg-sub"><b>Then the twist.</b> I gave the agents that felt only their grip the same instructions in other words, with every fact kept. They stalled too, {stalls(rw['grip'])}. What decided the outcome was how often the agents pulled, not how much they could see.</div>
  </div>
</div></section>""")

    out.append("""<section class="panel" id="p1"><div class="inner">
  <span class="eyebrow">The real experiment</span>
  <h2>Ants and people, carrying the same T through the same slits</h2>
  <p>In a study published in December 2024, Ofer Feinerman's lab gave ants and people the same puzzle. It is a version of the piano movers' problem, the old question of how to get a big, awkward object through a narrow door. A T-shaped load starts in a room. Between it and the way out stand two walls, each with one slit, and the T fits through a slit only when it is turned the right way.</p>
  <p>Groups of ants got better at it the larger they were. People did not. A group of people who were not allowed to speak or gesture did 32% worse than one person alone, by the authors' measure, and the authors call that silent group the fair comparison to ants, because both have to go by feeling the load move.</p>
  <p>The authors also wrote down a model of a single ant, with two habits. An ant that has just grabbed the load knows the way out for about 11 seconds. After that, an ant that feels the load move tends to pull the same way. A group of simulated ants with those two habits solves the puzzle.</p>
  <div class="reals">
__REALS__
  </div>
  <p class="credit">Videos: Ofer Feinerman's lab, Weizmann Institute of Science, shown from the lab's own YouTube channel. From T. Dreyer, A. Haluts, A. Korman, N. Gov, E. Fonio and O. Feinerman, "Comparing cooperative geometric puzzle solving in ants versus humans", <i>PNAS</i> 122(1), e2414274121 (2024), <a href="https://doi.org/10.1073/pnas.2414274121" target="_blank" rel="noopener">doi.org/10.1073/pnas.2414274121 ↗</a>. They are the authors' work, not ours.</p>
</div></section>""")

    out.append("""<section class="panel" id="p2"><div class="inner">
  <span class="eyebrow">The setup</span>
  <h2>The same puzzle, on a Marcus board</h2>
  <p>I rebuilt the puzzle as a simulation from the ants' version in the paper: the room, the two slits, the load and how it slides and turns when it is pulled. The load has 15 places where an agent can hold it. Thirty agents share those places, and one turn is one second.</p>
  <div class="rules">
    <div class="rule"><span class="n">1</span><span><b>Each place on the load is a card on a Marcus board.</b>
      <small>An agent with nothing to do asks the board for a card. Nobody hands one out. An agent holds the load only where it took a card.</small></span></div>
    <div class="rule"><span class="n">2</span><span><b>Each second, what an agent's grip feels is written on the board, and the agent reads it there.</b>
      <small>It says which way the load is moving at that place, how hard it tugs, and, for an agent that has just arrived, which way the next opening lies.</small></span></div>
    <div class="rule"><span class="n">3</span><span><b>The agent writes its answer on the board: pull in a direction, hold on, or let go.</b>
      <small>Then the simulation moves the load one second and the next turn begins.</small></span></div>
    <div class="rule"><span class="n">4</span><span><b>No agent can message another.</b>
      <small>All any agent knows about the others comes through the load and the board.</small></span></div>
  </div>
  <p>This is everything an AI agent is told, in the version where it feels only its own grip. Each second, a message with the numbers its grip feels follows it.</p>
  <div class="typed">__PROMPT__</div>
  <p class="foot">These instructions were fixed before the counted runs and did not change during them. A result on this page is a result about these instructions as much as about any model.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p3"><div class="inner">
  {cap("Exhibit A:", "two colonies with no AI in them", f"30 agents each · {rule['n'] + chance_['n']} runs · no model, no cost")}
  <p>Before any AI could be judged, I needed to know what a colony with no intelligence does in the same setup. So the first agents are a few lines of code each. In one colony every agent plays the ant from the paper's model: a newcomer pulls toward the next opening, and after that it tends to pull the way it feels the load move. In the other, every agent rolls dice. It arrives and lets go just as often, but it pulls in a random direction and ignores both the way out and the motion.</p>
  {anim("rule", "Replay: thirty agents following the real ants' habits", "Thirty agents following the ants' habits carry the load out of the maze.")}
  <div class="vs"><div class="side l"><span class="tag">The ants' habits</span><span class="n">{rule['solved']} of {rule['n']}</span><span class="lbl">runs got the load out within 900 seconds, in {rule['solved_turns'][0]} to {rule['solved_turns'][-1]} turns.</span></div><div class="side r"><span class="tag">Pure chance</span><span class="n">{chance_['solved']} of {chance_['n']}</span><span class="lbl">runs got the load out. In {in_words(chance_['n'] - reached)} of the {in_words(chance_['n'])} the load never reached the second room.</span></div></div>
  <p><b>Chance almost never solves this puzzle, and the ants' two habits usually do.</b> Luck alone would split ten runs this unevenly {chance(t['rule_vs_chance'])}. So an AI colony that solves is doing something, and the fair question is whether it does as well as the ants' habits.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p4"><div class="inner">
  {cap("Exhibit B:", "AI agents that feel only their own grip", f"Claude Haiku 5.5, thinking off · {grip['n']} runs · {money(grip['spent'])}")}
  <p>Then I replaced each few lines of code with an AI model. Every second, each holding agent asks Claude Haiku 5.5, with its thinking turned off, what to do, given the instructions above and what its grip feels. It is not given the ants' habits.</p>
  {anim("grip", "Replay: AI agents that feel only their grip", "Thirty AI agents that feel only their grip carry the load out.")}
  {tally([("The ants' habits", rule["runs"], "no AI"), ("Pure chance", chance_["runs"], "no AI"), ("AI, feeling its grip", grip["runs"], "Claude Haiku 5.5")])}
  <p><b>The AI agents did at least as well as the ants' habits.</b> They got the load out in all {in_words(grip['n'])} runs, at about the same speed: the middle AI run took {grip['median_turns']:g} turns, and the middle rule run about {int(rule['median_turns'])}. Against pure chance, luck would give a gap this big {chance(t['grip_vs_chance'])}. Nobody gave them the ants' habits, and the board told them only what an ant could feel.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p5"><div class="inner">
  {cap("Exhibit C:", "let them see the whole load", f"Claude Haiku 5.5, thinking off · {load['n'] + board['n']} runs · {money(load['spent'] + board['spent'])}")}
  <p>An ant cannot see the load it carries. An AI agent can be shown it. So I gave each agent more to go on and changed nothing else. In one setting each agent also saw the whole load: where it was, which way it pointed and moved, and where every other agent held it and pulled. In another, each agent saw the whole room, the walls as well as the load.</p>
  {anim("load-stuck", "Replay: AI agents that see the whole load", "Thirty AI agents that see the whole load push it into the dead end and hold still there.")}
  {tally([("AI, feeling its grip", grip["runs"], "from Exhibit B"), ("AI, seeing the load", load["runs"], "Claude Haiku 5.5"), ("AI, seeing the room", board["runs"], "Claude Haiku 5.5")])}
  <p><b>Under these instructions, more to see made the team worse.</b> Seeing the whole load, the colony got it out {load['solved']} times in {load['n']}. That is worse than the ants' habits, a gap luck would give {chance(t['rule_vs_load'])}, and no better than chance. Seeing the walls too, it got out {in_words(board['solved'])} time in {board['n']}.</p>
  <p>The record shows what went wrong. These colonies pushed the load into the dead end, a pocket beside the first slit that the T can enter but not pass through. Once it was there, the agents held still. In the dead end they chose to hold on {c['dead_end_hold']:,} times in {c['dead_end_answers']:,}, and their reasons say why.</p>
  <blockquote class="say"><p>"{QUOTE}"</p>
    <footer>Claude Haiku 5.5 · an agent seeing the whole load, in the dead end</footer></blockquote>
  <p>Every agent waited for another agent to move first, and for long stretches none did. As <a href="#p8b">Exhibit G</a> shows, it was the holding that stalled them, and seeing the load was only one of the things that made them hold.</p>
  <p class="foot">The colonies that did not solve were stopped by their spending limits, $1.00 for a colony seeing the load and $1.40 for one seeing the room, after {caps[0]} to {caps[-1]} turns, so some might have got out with more time. To be fair to them I also judged every colony at turn {t['judged_at']}, before any limit stopped one, and the comparison comes out the same.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p6"><div class="inner">
  {cap("Exhibit D:", "the dead end, asked again", f"Haiku 5.5, Sonnet 5.5, Opus 5.5, Fable 5.2 · {probe['moments']} jammed moments · {money(probe['spent'])}")}
  <p>Perhaps Haiku was simply not clever enough. To test that without paying for whole colonies, I took {probe['moments']} real moments when an agent was stuck in the dead end, sent each one word for word to stronger models, three times each, and tested every answer in the simulation. Does the move draw the load back out of the pocket, or push it deeper?</p>
  <figure>{probe_chart(probe)}<figcaption>Each bar is {probe['rows'][0]['answers']} answers, {probe['moments']} moments asked three times each, half with the whole load in view and half with the whole room. Each answer was tested for one second in the simulation against the agent simply holding on.</figcaption></figure>
  <p><b>The strongest models pushed the load deeper.</b> Claude Opus 5.5 pushed it deeper in {opus['pushes_in']} of {opus['answers']} answers and drew it out in {opus['draws_out']}. Claude Fable 5.2 pushed it deeper in {fable['pushes_in']} and drew it out in {fable['draws_out']}. Their reasons were alike: the nest is ahead, so pull toward it. From the dead end, ahead is deeper. The way out of this puzzle starts by backing away from the goal.</p>
  <p>Thinking first changed how often an agent acted, not which way it went. Haiku with thinking off held still in most of these moments. Every other model pulled in most of them.</p>
  <p class="foot">One second is a short horizon. A pull that drives the load deeper for a second might start a turn that frees it later, and this test cannot see that. All {probe['moments']} moments came from Haiku colonies, so a stronger colony might not have jammed the same way.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p7"><div class="inner">
  {cap("Exhibit E:", "three agents that never wait", f"Claude Haiku 5.5 and three rule agents · {dice['n'] + hold['n']} runs · {money(dice['spent'] + hold['spent'])}")}
  <p>If the agents stall because each one waits for another to move first, then a few agents that never wait should get them going. So I put three of the rule agents from Exhibit A among 27 AI agents, and changed nothing in the AI's instructions. As a check, in other runs the same three agents only held on and never pulled.</p>
  {tally([("Three rule agents", dice["runs"], "pull by the ants' habits"), ("Three that only hold", hold["runs"], "the check"), ("No extra agents", seeing, "from Exhibit C")])}
  <p><b>It did not clearly help.</b> With three rule agents the colony got out {in_words(dice['solved'])} times in {in_words(dice['n'])}, against {in_words(hold['solved'])} in {in_words(hold['n'])} when they only held on. Luck alone gives a gap that size {chance(t['dice_vs_hold'])}. When the load did leave the dead end, the rule agents were holding it no more often than the agents that never pulled, so the AI agents were not simply waiting for a push.</p>
</div></section>""")

    pulls = ""
    if g_on and l_on:
        pulls = (f" Feeling only its grip, a thinking agent pulled in {_pct(g_on['pull'], g_on['answers'])} of every 100 answers,"
                 f" against {_pct(g_off['pull'], g_off['answers'])} with thinking off. Seeing the whole load, it pulled in"
                 f" {_pct(l_on['pull'], l_on['answers'])} against {_pct(l_off['pull'], l_off['answers'])}.")
        if b_on and tb is not None and tb["outcome"] != "running":
            pulls += (f" Seeing the whole room, {_pct(b_on['pull'], b_on['answers'])} against"
                      f" {_pct(b_off['pull'], b_off['answers'])}.")
    room = ""
    if tb is not None and tb["outcome"] not in ("running", "solved"):
        entered = next(i + 1 for i, s in enumerate(tb["states"]) if s == DEAD_END) if DEAD_END in tb["states"] else None
        room = ("" if entered is None else
                f"<p>Seeing the whole room, the thinking colony took the load into the dead end at turn {entered},"
                f" and the load spent {tb['dead_end_turns']} turns there before the money ran out."
                " Acting more helped only where the load could move.</p>")
    tl = think["load"]
    stall = sum(s == "c" for s in tl["states"])
    out.append(f"""<section class="panel" id="p8"><div class="inner">
  {cap("Exhibit F:", "let them think first", f"Claude Haiku 5.5, thinking at high effort · {len(think)} single runs · {money(think_spent)}")}
  <p>Every AI colony so far had its thinking turned off. Last, I ran {which} with Haiku thinking hard before every answer. These are single runs, so they are a first look and not a counted result.</p>
  {anim("think-load", "Replay: thinking AI agents that see the whole load", "Thirty thinking AI agents that see the whole load get it stuck in the second room, then carry it out.")}
  <div class="leaders">
    <div class="row"><span>Feeling its grip</span><span class="v ok"><span class="nw">out in {think['grip']['turns']} turns</span> · <span class="nw">thinking off: {grip['solved_turns'][0]} to {grip['solved_turns'][-1]}</span></span></div>
    <div class="row"><span>Seeing the whole load</span><span class="v ok"><span class="nw">out in {tl['turns']} turns</span> · <span class="nw">thinking off: {load['solved']} of {load['n']}</span></span></div>
    {board_row}
  </div>
  <p><b>Thinking made the agents act.</b>{pulls} Feeling only its grip, the thinking colony was faster than any colony with thinking off. Seeing the whole load, a colony got the load out for the first time, but only after {stall} turns stuck in the second room, long past turn {t['judged_at']}, where I judged the others.</p>
  {room}
  <p>One run of each cannot show that thinking is the reason. It does show that a colony seeing the whole load can get out.</p>
  <p class="foot">Before the counted runs I made single trials with Claude Sonnet 5.5, thinking off, one in each setting. Feeling its grip it got out in {f['sonnet'][4]['turns']} turns, and seeing the whole load in {f['sonnet'][5]['turns']}. Seeing the whole room it was still in the dead end when I stopped it after {f['sonnet'][6]['turns']} turns and {money(f['sonnet'][6]['spent'])}. The record page lists them.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p8b"><div class="inner">
  {cap("Exhibit G:", "the same instructions, in other words", f"Claude Haiku 5.5, thinking off · {rw['grip']['n'] + rw['load']['n']} runs and {rb['probe_calls']:,} single questions · {money(rw_spent + rb['probe_spent'])}")}
  <p>Exhibit C seems to say that seeing more made the agents worse. Before believing that, I tested it three ways.</p>
  <p>First, single questions. I took real moments from the runs and asked Haiku what it would do, changing one thing at a time. Shown a description of the whole load, an agent held on in {round(rb['load_minus_grip'] * 100)} more answers out of every 100 than when it felt only its grip. Shown the load as it stood at some other moment of the run, which told it nothing true, it held on in {round(rb['scrambled_minus_grip'] * 100)} more. With the instructions reworded, every fact kept, the gap between seeing and feeling shrank to about {round(max(rb['reworded_gaps']) * 100)} in 100.</p>
  <p>Second, whole colonies with the instructions reworded the same way.</p>
  {tally([("AI, feeling its grip", grip["runs"], "original wording"), ("AI, feeling its grip", rw["grip"]["runs"], "reworded"), ("AI, seeing the load", rw["load"]["runs"], "reworded")])}
  <p><b>Reworded, the agents that felt only their grip stalled too.</b> They got the load out {rw['grip']['solved']} times in {rw['grip']['n']}, against {grip['solved']} of {grip['n']} under the original wording. They held on in {round(hs['grip_reworded'] * 100)} of every 100 answers instead of {round(hs['grip'] * 100)}, and sat in the dead end until their money ran out. Agents seeing the load, reworded, got out {rw['load']['solved']} times in {rw['load']['n']}, holding in {round(hs['load_reworded'] * 100)} of every 100.</p>
  <p>Third, no AI at all. I made the rule agents of Exhibit A hold on more often and changed nothing else. Holding in about {round(rb['held']['hold_share'] * 100)} of every 100 turns, they got the load out by turn {t['judged_at']} in {rb['held']['solved_by_620s']} of {rb['held']['n']} runs, against {rb['rule']['solved_by_620s']} of {rb['rule']['n']} for the unchanged rule agents.</p>
  <p><b>So what decided the outcome was how often the agents pulled, not how much they could see.</b> Under one wording, agents feeling their grip pulled often enough to carry the load out. Anything that made them hold more, a view of the load, a view of the wrong moment, or the same instructions in other words, left the team waiting in the dead end.</p>
  <p class="foot">Three reworded colonies a setting, under rules written before they ran. The reworded colonies feeling their grip ran out of money at turns {grip_caps[0]} to {grip_caps[-1]}, after the turn-{t['judged_at']} judgement, so whether they would have got out by turn 900 is not known. The rule agents were run 50 or 100 times a setting in the simulation alone, at no cost.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p9"><div class="inner">
  <span class="eyebrow">What this says about Marcus</span>
  <h2>The board coordinated them, and small changes decided whether they pulled</h2>
  <div class="rules">
    <div class="rule"><span class="n">1</span><span><b>A shared board was enough to coordinate thirty AI agents on a physical task.</b>
      <small>They never exchanged a message. Feeling only their grip through the board, under one wording of their instructions, they got the load out in every run, at least as well as agents following the real ants' habits.</small></span></div>
    <div class="rule"><span class="n">2</span><span><b>Small changes in what each agent is told can decide what the team does.</b>
      <small>Same model, same board, same puzzle. Under one wording, agents feeling their grip got out {grip['solved']} times in {grip['n']}. Shown the load, they got out {load['solved']} times in {load['n']}. Given the same instructions in other words, {rw['grip']['solved']} times in {rw['grip']['n']}. Each change made the agents hold on more, and a team that holds too much stalls.</small></span></div>
    <div class="rule"><span class="n">3</span><span><b>A team can stall while every member acts sensibly.</b>
      <small>Each agent's choice to hold and wait was reasonable on its own. Thirty such choices left the load where it was. Nobody was in charge, and nobody broke the tie.</small></span></div>
    <div class="rule"><span class="n">4</span><span><b>A stronger model was not the fix.</b>
      <small>Asked the same jammed moments, the strongest models pulled hard toward the goal and drove the load deeper.</small></span></div>
    <div class="rule"><span class="n">5</span><span><b>The board said why.</b>
      <small>Every decision was a line on the board with its reason beside it. I did not have to guess what thirty agents were thinking when they stopped.</small></span></div>
  </div>
  <p>If you run AI agents as a team, test what each one is told and what it can see, and test the wording, not only the facts. A change that makes each agent more careful can leave the whole team waiting.</p>
</div></section>""")

    large_line = ""
    if large and len(large["curve"]) >= 3:
        first, last = large["curve"][0], large["curve"][-1]
        large_line = (f"""  <p><b>The groups are small.</b> The paper's most striking result is about large groups of ants. I tried one large colony, {large['agents']} rule agents on a load with 120 places, and the board could not keep up. A turn that should take a second took about {first['seconds']:.0f} seconds in its first {first['last']} turns and about {last['seconds']:.0f} seconds in turns {last['first']} to {last['last']}, because the version of Marcus I used reads back every mark ever written each time an agent asks (<a href="https://github.com/painted-porch/marcus/issues/1028" target="_blank" rel="noopener">issue #1028</a>). AI colonies that large wait on that fix.</p>\n""")
    out.append(f"""<section class="panel" id="p10"><div class="inner">
  <span class="eyebrow">What this does not show</span>
  <h2>The limits, plainly</h2>
  <p><b>It is a simulation.</b> The room, the load and the physics are rebuilt from the paper's model, not filmed. My version of the puzzle is easier than the paper's, for reasons I have not yet found, so its rule agents solve it more often than the paper's ants would.</p>
  <p><b>Five runs a setting, or three, finds only large differences.</b> The chances quoted on this page are not corrected for making several comparisons. The thinking runs and the Sonnet runs were made once each.</p>
  <p><b>Money stopped the runs that did not solve.</b> Each colony had a spending limit, and the colonies that could see more spent theirs before turn 900. Judged at turn {t['judged_at']}, before any limit stopped a run, the comparisons come out the same.</p>
  <p><b>The AI results hold for one wording.</b> The same instructions in other words turned {grip['solved']} of {grip['n']} into {rw['grip']['solved']} of {rw['grip']['n']} for agents feeling their grip (Exhibit G). Other wordings could change the other results too.</p>
{large_line}  <div class="cta">
    <div class="links">
      <a class="plink go" href="record.html">The record: every run and its cost →</a>
      <a class="plink" href="https://github.com/painted-porch/piano-movers" target="_blank" rel="noopener">The code ↗</a>
      <a class="plink" href="../the-first-pellet/">The First Pellet →</a>
      <a class="plink" href="../termites-dont-hold-meetings/">Termites Don't Hold Meetings →</a>
      <a class="plink" href="https://github.com/painted-porch/marcus" target="_blank" rel="noopener">Marcus on GitHub ↗</a>
    </div>
    <p class="foot" style="margin-top:14px">The replays are drawn from each run's own record of every turn and are not animations of a rule. The models are Anthropic's Claude Haiku 5.5, Claude Sonnet 5.5, Claude Opus 5.5 and Claude Fable 5.2, called through the public API as shipped. Anthropic took no part in this work, and nothing here implies its endorsement. All the model calls behind this page cost {money(f['costs']['total'])} together. Contact: <a href="mailto:info@graylabs.ai">info@graylabs.ai</a>.</p>
  </div>
</div></section>""")
    return "\n\n".join(out)


#: The page's own additions to the house layout: the run tallies, the split bars and the draft box.
EXTRA_CSS = """
  .leaders .nw{white-space:nowrap;}
  .draft{font-family:var(--mono);font-size:14px;line-height:1.45;color:var(--red);border:1.5px dashed var(--red);padding:10px 12px;margin:0 0 18px;background:var(--panel);}
  .reals{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0 6px;align-items:start;}
  .reals .col{display:flex;flex-direction:column;gap:14px;}
  .reals h3{font-family:var(--mono);font-size:13px;font-weight:400;letter-spacing:.18em;text-transform:uppercase;color:var(--red);margin:0;}
  .reals figure{margin:0;}
  @media (max-width:560px){ .reals{grid-template-columns:1fr;} }
  .reals .yt{position:relative;aspect-ratio:16/9;background:var(--inner);border:1px solid var(--line);}
  .reals .yt iframe{position:absolute;inset:0;width:100%;height:100%;border:0;}
  .reals figcaption{margin-top:6px;}
  .credit{font-family:var(--mono);font-size:12.5px;color:var(--mute);line-height:1.45;margin-top:10px;}
  .key{display:flex;flex-wrap:wrap;gap:6px 16px;font-family:var(--mono);font-size:13px;color:var(--mute);margin-top:6px;}
  .key i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:5px;vertical-align:-1px;}
  .tally{display:flex;flex-direction:column;gap:9px;margin:4px 0;}
  .trow{display:grid;grid-template-columns:170px auto 62px 1fr;gap:12px;align-items:center;}
  .trow .who{font-family:var(--mono);font-size:13.5px;color:var(--ink);line-height:1.2;}
  .trow .cells{display:flex;gap:4px;flex-wrap:wrap;}
  .trow .val{font-family:var(--mono);font-size:13.5px;font-weight:700;color:var(--ink);font-variant-numeric:tabular-nums;white-space:nowrap;}
  .trow .note{font-family:var(--mono);font-size:12.5px;color:var(--mute);}
  .tally i,.tkey i{display:inline-block;width:18px;height:18px;border-radius:3px;box-sizing:border-box;}
  .tally i.ok,.tkey i.ok{background:var(--green);}
  .tally i.no,.tkey i.no{border:1.5px solid rgba(32,28,22,.45);background:transparent;}
  .tally i.run{border:1.5px dashed var(--amber);background:transparent;}
  .tkey{display:flex;flex-wrap:wrap;gap:6px 18px;font-family:var(--mono);font-size:12.5px;color:var(--mute);margin-top:4px;}
  .tkey i{width:12px;height:12px;vertical-align:-1px;margin-right:6px;}
  .stacks{display:flex;flex-direction:column;gap:9px;}
  .leaders .row > span:first-child{white-space:nowrap;flex:none;margin-right:14px;} .leaders .row .v{text-align:right;white-space:normal;}
  .srow{display:grid;grid-template-columns:205px 1fr;gap:12px;align-items:center;}
  .srow .who{font-family:var(--mono);font-size:13.5px;color:var(--ink);line-height:1.2;}
  .stack{display:flex;height:24px;gap:2px;}
  .seg{display:flex;align-items:center;justify-content:center;font-family:var(--mono);font-size:12.5px;font-weight:700;color:#f6f4ec;border-radius:2px;min-width:2px;}
  .seg.out,.tkey i.out{background:var(--green);} .seg.in,.tkey i.in{background:var(--red);}
  .seg.same,.tkey i.same{background:rgba(32,28,22,.13);} .seg.same{color:var(--ink);}
  @media (max-width:640px){
    .trow{grid-template-columns:1fr auto;row-gap:4px;} .trow .who{grid-column:1 / -1;} .trow .note{grid-column:1 / -1;}
    .srow{grid-template-columns:1fr;gap:4px;} .leaders .row .v{text-align:left;} }
"""
