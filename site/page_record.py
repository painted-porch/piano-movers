"""
The record page of "Piano Movers": every run, how it ended, and what it cost, rendered from ``facts.gather()``.
"""

from __future__ import annotations

from typing import Any

from page_story import money

#: List prices per million tokens (input, output), as charged in the run records (``piano_movers.model_ants.MODELS``).
PRICES = (("Claude Haiku 5.5", "$0.10", "$0.50"), ("Claude Sonnet 5.5", "$2", "$10"),
          ("Claude Opus 5.5", "$4", "$20"), ("Claude Fable 5.2", "$8", "$40"))

STYLE = """
  body{padding:0 0 110px;overflow-x:hidden;}
  .wrap{max-width:900px;margin:0 auto;padding:32px 22px 0;box-sizing:border-box;}
  .eyebrow{font-family:var(--mono);font-size:13px;letter-spacing:3px;text-transform:uppercase;color:var(--red);display:block;margin-top:26px;}
  h1{margin:12px 0 0;font-weight:600;font-size:clamp(34px,6.4vw,54px);line-height:1.05;letter-spacing:-.015em;text-wrap:balance;}
  h2{margin:54px 0 0;font-weight:600;font-size:clamp(24px,3.6vw,31px);line-height:1.18;}
  p{margin:16px 0 0;font-size:18px;line-height:1.62;color:var(--body);max-width:68ch;}
  p.lead{font-size:clamp(18px,2.4vw,20px);}
  p.foot{font-size:14.5px;color:var(--mute);}
  b,strong{color:var(--ink);font-weight:600;}
  ul{margin:14px 0 0;padding-left:22px;max-width:68ch;}
  li{font-size:18px;line-height:1.62;color:var(--body);margin-top:8px;}
  .tw{overflow-x:auto;margin:20px -4px 0;padding:0 4px 6px;}
  table{border-collapse:collapse;font-family:var(--mono);font-size:13px;min-width:100%;}
  th,td{border-bottom:1px dotted rgba(32,28,22,.34);padding:8px 12px;text-align:right;white-space:nowrap;}
  th:first-child,td:first-child{text-align:left;white-space:normal;min-width:13em;font-family:var(--sans);font-size:15.5px;color:var(--body);}
  thead th{border-bottom:1px solid var(--ink);font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--mute);font-weight:400;white-space:normal;}
  thead th:first-child{color:var(--ink);font-family:var(--mono);font-size:12px;letter-spacing:.14em;}
  tbody tr:last-child td{border-bottom:1px solid var(--ink);}
  tbody tr:hover{background:var(--panel);}
  td.ok{color:var(--green);font-weight:700;} td.no{color:var(--red);font-weight:700;} td.c0{color:var(--dim);}
  tr.sum td{border-top:1px solid var(--ink);font-weight:700;color:var(--ink);}
  .rc-title{line-height:1.2;}
  .ex{margin-top:46px;}
  .ex .record-cap{margin-bottom:0;}
  @media (max-width:640px){
    th:first-child,td:first-child{min-width:9.5em;font-size:15px;padding-left:0;} th,td{padding:8px 8px;}
    thead th{letter-spacing:.06em;white-space:nowrap;} }
  .links{display:flex;flex-wrap:wrap;gap:10px;margin-top:26px;}
  .plink{font-family:var(--mono);font-size:13.5px;color:var(--ink);text-decoration:none;border:1px solid var(--line2);border-radius:3px;padding:7px 13px;}
  .plink:hover{border-color:var(--ink);background:var(--panel);}
  .plink.go{background:var(--ink);color:var(--bg);border-color:var(--ink);}
  code{font-family:var(--mono);font-size:14px;overflow-wrap:anywhere;}
  .draft{font-family:var(--mono);font-size:14px;line-height:1.45;color:var(--red);border:1.5px dashed var(--red);padding:10px 12px;margin:18px 0 0;background:var(--panel);}
"""

SEES = {"grip": "feels its grip", "load": "sees the whole load", "board": "sees the whole room"}


def _ended(run: dict[str, Any]) -> tuple[str, str]:
    """A run's outcome in words, and the table cell's class."""
    if run["outcome"] == "solved":
        return f"out in {run['turns']} turns", "ok"
    if run["outcome"] == "running":
        return f"running, turn {run['turns']}", ""
    if run["outcome"] == "spending limit":
        return f"spending limit, turn {run['turns']}", "no"
    if run["outcome"] == "turn limit":
        return f"not out by turn {run['turns']}", "no"
    return f"{run['outcome']}, turn {run['turns']}", "no"


def _table(head: list[str], rows: list[list[str]], classes: list[list[str]] | None = None,
           total: list[str] | None = None) -> str:
    """A record table with a header row, body rows and an optional total row."""
    cls = classes or [[""] * len(r) for r in rows]
    body = "".join("<tr>" + "".join(f'<td class="{c}">{v}</td>' if c else f"<td>{v}</td>" for v, c in zip(r, k)) + "</tr>"
                   for r, k in zip(rows, cls))
    if total:
        body += '<tr class="sum">' + "".join(f"<td>{v}</td>" for v in total) + "</tr>"
    return ('<div class="tw"><table><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) +
            f"</tr></thead><tbody>{body}</tbody></table></div>")


def _runs(runs: list[dict[str, Any]], label: Any, paid: bool = True) -> str:
    """One row per run: what it was, how it ended, its turns in the dead end and, for model runs, its spend."""
    head = ["Run", "Ended", "Turns in the dead end"] + (["Spent", "Limit"] if paid else [])
    rows, classes = [], []
    for r in runs:
        ended, c = _ended(r)
        row = [label(r), ended, str(r["dead_end_turns"])]
        if paid:
            row += [money(r["spent"]), money(r["cap"]) if r["cap"] else "none"]
        rows.append(row)
        classes.append(["", c, ""] + (["", ""] if paid else []))
    total = None
    if paid:
        total = ["Together", "", "", money(sum(r["spent"] for r in runs)), ""]
    return _table(head, rows, classes, total)


def _section(title: str, meta: str, body: str, anchor: str = "") -> str:
    """One record section with the house caption and rules."""
    ident = f' id="{anchor}"' if anchor else ""
    return (f'<section class="ex"{ident}><div class="record-cap"><div class="rc-title">{title}</div>'
            f'<div class="rc-meta">{meta}</div></div><div class="record-rule" style="margin-top:9px"></div>'
            f'<div class="record-rule d"></div>{body}</section>')


def render(f: dict[str, Any], fonts: str, draft: str) -> str:
    """
    Write the record page.

    Parameters
    ----------
    f : dict[str, Any]
        ``facts.gather()``.
    fonts : str
        The address of the web fonts' stylesheet.
    draft : str
        The draft notice's HTML, or "" once the page is published.

    Returns
    -------
    str
        One HTML document.
    """
    t = f["tests"]
    mixed = lambda r: (f"{'Three rule agents' if r['config'].get('rule_kind') == 'dice' else 'Three that only hold'}, "
                       f"{SEES[r['config']['vision']]}, seed {r['config']['seed']}")
    vision_seed = lambda r: f"{SEES[r['config']['vision']].capitalize()}, seed {r['config']['seed']}"

    def sonnet(r: dict[str, Any]) -> str:
        cfg = r["config"]
        thinking = "thinking off" if cfg.get("thinking") == "disabled" else "thinking on"
        return f"Sonnet 5.5, {thinking}, {SEES[cfg.get('vision') or 'grip']}"

    def check(r: dict[str, Any]) -> str:
        cfg = r["config"]
        who = ("rule agents" if cfg["brain"] == "rule" else "pure-chance agents" if cfg["brain"] == "dice"
               else "Haiku 5.5" + (f" with {cfg['rule_ants']} rule agents" if cfg.get("rule_ants") else ""))
        size = ", large load, 100 agents" if str(cfg.get("condition", "")).startswith("large") else ""
        view = ", with the whole room sent over the board" if cfg["brain"] == "rule" and cfg.get("vision") == "board" else ""
        return f"Check: {who}{size}{view}"

    n_runs = (sum(f[k]["n"] for k in ("rule", "chance", "grip", "load", "board", "dice", "hold")) + len(f["think"])
              + sum(v["n"] for v in f["reworded"].values())
              + len(f["sonnet"]) + len(f["checks"]) + (1 if f["large"] else 0))
    questions = f["probe"]["calls"] + sum(q["calls"] for q in f["costs"]["questions"][:2])
    probe_rows = [[r["brain"], str(r["answers"]), str(r["draws_out"]), str(r["no_difference"]), str(r["pushes_in"])]
                  for r in f["probe"]["rows"]]
    cost_rows = [
        ["Seven trial colonies, Claude Sonnet 5.5", money(sum(r["spent"] for r in f["sonnet"]))],
        ["Fifteen counted colonies, Claude Haiku 5.5, thinking off",
         money(sum(f[k]["spent"] for k in ("grip", "load", "board")))],
        ["Twelve mixed colonies, Claude Haiku 5.5 and three rule agents", money(f["dice"]["spent"] + f["hold"]["spent"])],
        ["Three colonies, Claude Haiku 5.5, thinking at high effort", money(sum(r["spent"] for r in f["think"].values()))],
        ["Six colonies, Claude Haiku 5.5, the instructions reworded",
         money(sum(v["spent"] for v in f["reworded"].values()))],
        ["Short checks before the batches", money(sum(r["spent"] for r in f["checks"]))],
    ] + [[q["what"], money(q["usd"])] for q in f["costs"]["questions"]]
    large = f["large"]
    large_body = ""
    if large:
        curve = [[f"{p['first']} to {p['last']}", f"{p['holders']:g}", f"{p['seconds']:.1f} s"] for p in large["curve"]]
        reads = large["reads"]
        read_line = (f" One agent reading the board took {reads['first'] / 1000:.2f} s in the first quarter of the run"
                     f" and {reads['last'] / 1000:.2f} s in the last, while the same 100 agents were reading,"
                     " so the time grew with the marks on the board, not with the agents."
                     if reads and large["run"]["outcome"] != "running" else "")
        large_body = _section(
            "A large colony", f"{large['agents']} rule agents · 1 run · no model, no cost",
            f"<p>To see whether a colony the size of the paper's large ant groups could run on the board at all, {large['agents']} rule agents carried the paper's large load, which has 120 places to hold. {'The run was stopped at turn 200 by decision' if large['run']['outcome'] != 'running' else 'The run is set to stop at turn 200'}, since the answer was clear long before 900 turns. The time to play one turn grew far faster than the number of agents holding the load.</p>"
            + _table(["Turns", "Agents holding, middle value", "Time for one turn, middle value"], curve)
            + f'<p class="foot">{large["run"]["turns"]} turns took {large["hours"]:.1f} hours. Marcus at the version used reads back every mark ever written each time an agent asks, which is <a href="https://github.com/painted-porch/marcus/issues/1028" target="_blank" rel="noopener">issue #1028</a>.{read_line}</p>')

    sections = [
        _section("The two colonies with no AI", f"{f['rule']['n'] + f['chance']['n']} runs · 9 Dec 2026 · no model, no cost",
                 "<p>Thirty agents each, run one after the other, 900 turns at most. Planned before the runs: the AI colonies would be compared with both, on the number solved and on turns to solve.</p>"
                 + _runs(f["rule"]["runs"], lambda r: f"The ants' habits, seed {r['config']['seed']}", paid=False)
                 + _runs(f["chance"]["runs"], lambda r: f"Pure chance, seed {r['config']['seed']}", paid=False)),
        _section("AI agents, thinking off", f"{f['grip']['n'] + f['load']['n'] + f['board']['n']} runs · 9 Dec 2026 · Claude Haiku 5.5",
                 "<p>Five seeds in each of three settings, set before the first run. Each colony had a spending limit: $0.60 feeling its grip, $1.00 seeing the load, $1.40 seeing the room.</p>"
                 + _runs(f["grip"]["runs"] + f["load"]["runs"] + f["board"]["runs"], vision_seed)),
        _section("Three agents that never wait", f"{f['dice']['n'] + f['hold']['n']} runs · 9 Dec 2026 · Claude Haiku 5.5 and three rule agents",
                 f"<p>Agreed before the runs: an arm passes if it solves 2 of 3 in a setting. The three rule agents were at fixed places in the agent list, so the first grip of every run was taken by an AI agent. Neither arm passed in either setting. Together, {f['dice']['solved']} of {f['dice']['n']} against {f['hold']['solved']} of {f['hold']['n']}; luck alone gives a gap that size about 1 time in {round(1 / t['dice_vs_hold'])}.</p>"
                 + _runs(f["dice"]["runs"] + f["hold"]["runs"], mixed)),
        _section("The dead end, asked again", f"{f['probe']['moments']} moments · {f['probe']['calls']:,} questions · 9 Dec 2026",
                 f"<p>{f['probe']['moments']} moments were drawn at random from four Haiku colonies, at most one per turn, all with the load in the dead end. Each moment's message was sent unchanged to each model three times. Each answer was then tested in the simulation: the world was rebuilt as it stood, the agent's place given the answer, and one second run. An answer drew the load out if it left the T's short bar less deep in the pocket than simply holding on would have, by more than a micrometre. In {f['probe']['faithful']} of the {f['probe']['moments']} moments, replaying the agent's own answer landed the load within a tenth of where the run had it.</p>"
                 + _table(["Model", "Answers", "Drew it out", "No difference", "Pushed it deeper"], probe_rows)),
        _section("Thinking at high effort", "3 single runs · 9 Dec 2026 · Claude Haiku 5.5",
                 f"<p>Single runs, seed 1, with a limit of $5 feeling the grip and $10 seeing the whole load{' or the whole room' if 'board' in f['think'] else ''}, and room for 16,000 tokens of answer.</p>"
                 + _runs(list(f["think"].values()), lambda r: f"{SEES[r['config']['vision']].capitalize()}, thinking high")),
        _section("The same instructions, in other words", f"{sum(v['n'] for v in f['reworded'].values())} runs and {f['robust']['probe_calls']:,} questions · 11 Dec 2026 · Claude Haiku 5.5",
                 f"<p>Made after the page was first published, to test whether its claim that seeing more made the agents worse would survive. The single questions took 120 real moments, half in the start chamber and half in the dead end, and asked each three times in each version: feeling the grip, seeing the load, seeing the room, a view from a different moment, two rewordings of the instructions and one without the goal. Shown the load, Haiku held in {round(f['robust']['load_minus_grip'] * 100)} more answers in 100 than feeling its grip; shown a view from another moment, {round(f['robust']['scrambled_minus_grip'] * 100)} more; reworded, the gap fell to {round(f['robust']['reworded_gaps'][0] * 100)} and {round(f['robust']['reworded_gaps'][1] * 100)}. The colonies below use the second rewording, three seeds a setting, with spending limits of $0.60 feeling the grip, as for the counted colonies, and $1.50 seeing the load, against $1.00 for the counted ones. The rule written before they ran, that reworded colonies feeling their grip would get out in at least 2 of 3, failed.</p>"
                 + _runs(f["reworded"]["grip"]["runs"] + f["reworded"]["load"]["runs"],
                         lambda r: f"{SEES[r['config']['vision']].capitalize()}, reworded, seed {r['config']['seed']}")),
        _section("Trials with Claude Sonnet 5.5", "7 runs · 8 and 9 Dec 2026",
                 "<p>Single runs made to find faults before the counted batches. The first, with Sonnet's thinking on, spent most of its time in the dead end and was stopped by hand. Three more with thinking on were stopped within minutes because answers were being cut off. The last three ran with thinking off.</p>"
                 + _runs(f["sonnet"], sonnet)),
        _section("Short checks", f"{len(f['checks'])} runs · before each batch",
                 "<p>Short runs to check each script end to end before its batch.</p>" + _runs(f["checks"], check)),
    ]
    if large_body:
        sections.append(large_body)
    sections.append(_section("What it cost", "every paid call",
                             "<p>The Marcus board never calls a model in these runs. It is started with every provider key removed, and each run counts the model calls in the board's own log: none, in every run. Only the agents spend money, and every model run was started with a spending limit in dollars that the code enforces.</p>"
                             + _table(["Step", "Cost"], cost_rows, total=["All model calls", money(f["costs"]["total"])])
                             + "<p class=\"foot\">Prices are Anthropic's list prices on the days of the runs, per million tokens in and out: "
                             + ", ".join(f"{n} at {i} and {o}" for n, i, o in PRICES) + ".</p>"))

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="robots" content="noindex">
<title>The Record</title>
<meta name="description" content="Every run behind Piano Movers: how each ended, the rules written before the counted runs, what went wrong, and what it all cost.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{fonts}">
<link rel="stylesheet" href="otr.css">
<style>{STYLE}</style>
</head>
<body>
<nav class="otrnav" aria-label="Piano Movers">
  <span class="brand">Piano Movers</span>
  <a href="index.html">The story</a>
  <a class="cur" href="record.html">The record</a>
  <a href="https://github.com/painted-porch/marcus" target="_blank" rel="noopener">GitHub</a>
</nav>
<div class="otr-frame" aria-hidden="true"></div>
<main class="wrap">
  <div class="mh-block">
    <div class="mh"><span class="mh-brand">The Record</span><span class="mh-file">{n_runs} runs · {questions:,} questions · Dec 2026</span></div>
    <div class="rule-strong" style="margin-top:9px"></div><div class="rule-hair"></div>
  </div>
  {draft}
  <span class="eyebrow">What the board kept</span>
  <h1>Every run, how it ended, and what it cost</h1>
  <p class="lead">In the experiment behind <a href="index.html">Piano Movers</a>, thirty agents carried a T-shaped load through a simulated maze, and the only thing passing between them was a Marcus board. This page lists every run, with the rules written before the counted ones and the places where something went wrong.</p>
  <p>A <b>run</b> is one colony carrying the load until it is out, its 900 turns are up, or its money runs out. A <b>turn</b> is one second. A run <b>got the load out</b> when every part of the load was past the second wall. The <b>dead end</b> is the pocket beside the first slit that the T can enter but not pass through. A <b>counted</b> run is one made under rules written beforehand. A <b>trial</b> or <b>check</b> is a run made to find faults, and it proves nothing by itself.</p>
  <p>Where this page says how often luck would give a result, it uses Fisher's exact test, one-sided. A worked example: of ten runs, four got the load out. There are 210 ways to choose which four of the ten runs those were. In five of them all four fall in the same colony of five. So luck puts all the solutions in one colony 5 times in 210, about 1 time in 42. Colonies were judged at turn {t['judged_at']} as well as at the end, because the colonies that could see more were stopped by their spending limits before turn 900.</p>
  {"".join(sections)}

  <h2>What went wrong, and what I got wrong</h2>
  <ul>
    <li id="correction"><b>The page first claimed more than the runs showed.</b> Published on 9 December 2026, it said that seeing more made the agents worse and that what each agent can see decides what the team does. Tests made on 11 December showed that the same instructions in other words stalled agents feeling only their grip as well, {f['reworded']['grip']['solved']} times in {f['reworded']['grip']['n']}. The story was corrected the same day to the narrower claim: under one wording, agents feeling their grip pulled often enough to get out, and whatever made them hold more stalled the team.</li>
    <li><b>The first three trials cut their own answers off.</b> With Sonnet's thinking on and room for only 1,024 tokens, answers in the wider settings ran out before the action. The runs were stopped within minutes, and every later run had room for 4,096 tokens or more.</li>
    <li><b>Two trials ran on in the dead end.</b> The first trial and the Sonnet colony seeing the whole room sat in the dead end for most of their runs before I stopped them by hand. Together they cost {money(sum(r["spent"] for r in f["sonnet"] if r["outcome"].startswith("stopped by hand")))}, the largest cost on this page.</li>
    <li><b>The first scoring of the stuck moments used the wrong test.</b> It counted a pull as good when it pointed at the first opening. From the dead end the way out starts by drawing the T back, so every answer was scored again in the simulation, and that second scoring is the one shown.</li>
    <li><b>I edited a script while it was running.</b> The baselines' queue script was changed in place after its record had been sealed, so the notebook refused the next entry. The original was restored byte for byte and the slip recorded.</li>
    <li><b>I rounded two costs wrongly</b> in the notebook entry on the mixed colonies, and corrected them there.</li>
    <li><b>The run viewer was public for about 15 minutes</b> while I moved it behind a login. It showed run data only.</li>
    <li><b>Several runs shared one laptop.</b> That slowed the board and stretched the wall time, but it does not change what happens in a turn.</li>
  </ul>

  <h2>Method and limits</h2>
  <p>The agents reach Marcus only through its public tools: take a card, report what was done, give an opinion on a subject, read the history of a subject. Nothing was changed inside Marcus for this work. Every run started its own copy of Marcus at <code>painted-porch/marcus @ 9bc18ec19f08a8a34c3e850f6bbc14fa5106193b</code> with no local changes. The puzzle's physics follows the model in the paper's supplement, and its rooms and load use the sizes the authors give for their simulations. Where the counts on this page come from five runs, they can show only large differences, and the chances quoted are not corrected for making several comparisons.</p>
  <p>The code for the puzzle, the agents, every run and these pages is open source under the MIT licence, at <a href="https://github.com/painted-porch/piano-movers" target="_blank" rel="noopener">painted-porch/piano-movers</a>.</p>
  <div class="links">
    <a class="plink go" href="index.html">← The story</a>
    <a class="plink" href="https://github.com/painted-porch/piano-movers" target="_blank" rel="noopener">The code ↗</a>
    <a class="plink" href="https://github.com/painted-porch/marcus" target="_blank" rel="noopener">Marcus on GitHub ↗</a>
  </div>
</main>
</body>
</html>
"""
