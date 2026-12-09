"""
A mixed colony: most holding agents ask the model, a few play the paper's rule.

The rule agents read the same felt marks off the same board and post their
actions the same way; nothing about the model agents' instructions changes.
They differ only in how they decide. :func:`no_pull` makes the check arm's
agents: the same rule, with every pull turned into holding on, so they arrive,
hold and let go like rule agents but never move the load.
"""

from __future__ import annotations

from collections.abc import Callable

from piano_movers.turns import DecideBatch
from piano_movers.world import Action, GripSense

Decide = Callable[[str, GripSense], Action]


def no_pull(rule: Decide) -> Decide:
    """
    Return a rule that does everything ``rule`` does except pull.

    Parameters
    ----------
    rule : Decide
        The rule to copy.

    Returns
    -------
    Decide
        ``rule``'s choice, with a pull replaced by holding on.
    """

    def decide(agent: str, sense: GripSense) -> Action:
        action = rule(agent, sense)
        return Action("hold") if action.kind == "pull" else action

    return decide


def mixed_batch(batch: DecideBatch, rule_agents: set[str], rule: Decide) -> DecideBatch:
    """
    Ask a turn's model agents through ``batch`` and let the rule agents decide by ``rule``.

    Parameters
    ----------
    batch : DecideBatch
        Asks model agents together (:meth:`piano_movers.model_ants.ModelAnts.decide_batch`).
    rule_agents : set[str]
        The agents that play the rule.
    rule : Decide
        Their decision.

    Returns
    -------
    DecideBatch
        Answers in the order asked. The model is not called on a turn with
        no model agent holding.
    """

    def decide(asks: list[tuple[str, GripSense]]) -> list[Action | None]:
        model_asks = [ask for ask in asks if ask[0] not in rule_agents]
        model_answers = iter(batch(model_asks) if model_asks else [])
        return [rule(agent, sense) if agent in rule_agents else next(model_answers) for agent, sense in asks]

    return decide


def colony_agents(agents: int, rule_ants: int) -> list[str]:
    """
    Name a colony's agents, with the rule agents spread evenly among them.

    The turn runner hands open grips to idle agents in turn, starting at
    agent 1 on the first turn, so rule agents at the front of the list would
    take the run's first grips. Spread out at 0, agents/rule_ants, ..., they
    take their share and nothing more, and agent 1 is a model agent as in
    a colony with none.

    Parameters
    ----------
    agents : int
        How many agents in all.
    rule_ants : int
        How many of them play the rule; 0 to ``agents``.

    Returns
    -------
    list[str]
        ``rule-NNN`` for a rule agent and ``ant-NNN`` for a model agent, where
        NNN is its position.
    """
    if not 0 <= rule_ants <= agents:
        raise ValueError("rule_ants must be between 0 and agents")
    rule = {i * agents // rule_ants for i in range(rule_ants)} if rule_ants else set()
    return [f"rule-{i:03d}" if i in rule else f"ant-{i:03d}" for i in range(agents)]
