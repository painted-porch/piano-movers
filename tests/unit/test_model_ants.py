"""
Unit tests for AI ants asked through a model, with a fake client (no network, no spend).
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from piano_movers.model_ants import MEMORY_HEADING, BudgetSpent, ModelAnts
from piano_movers.world import Action, GripSense

pytestmark = pytest.mark.unit

SENSE = GripSense("one side of the long bar", 0.0, 1.0, 2.0, False, None, 20.0, None)


class FakeClient:
    """A stand-in for the provider client that returns a fixed answer."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.messages = SimpleNamespace(create=self.create)
        self.calls = 0

    def create(self, **_: object) -> SimpleNamespace:
        self.calls += 1
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.text)],
                               usage=SimpleNamespace(input_tokens=700, output_tokens=100), stop_reason="end_turn")


def ants(tmp_path: Path, text: str = "ACTION: PULL 10", cap: float = 1.0) -> ModelAnts:
    """Return model ants with a fake client and a record file."""
    return ModelAnts(FakeClient(text), model="m", price=(2.0, 10.0), max_tokens=1024, cap_usd=cap,
                     record=tmp_path / "calls.jsonl")


class TestModelAnts:
    """Test suite for ModelAnts."""

    def test_answers_become_actions(self, tmp_path: Path) -> None:
        """Each readable answer becomes that agent's action."""
        assert ants(tmp_path).decide_batch([("a", SENSE), ("b", SENSE)]) == [Action("pull", 10.0)] * 2

    def test_unreadable_answer_is_none(self, tmp_path: Path) -> None:
        """An answer with no ACTION line gives no action."""
        assert ants(tmp_path, text="hmm").decide_batch([("a", SENSE)]) == [None]

    def test_spend_is_counted_from_usage(self, tmp_path: Path) -> None:
        """Spend adds each call's real cost: 700 in and 100 out at $2 and $10 per million is $0.0024."""
        brain = ants(tmp_path)
        brain.decide_batch([("a", SENSE)])
        assert brain.spent == pytest.approx(0.0024)

    def test_stops_before_a_call_that_could_pass_the_cap(self, tmp_path: Path) -> None:
        """When the worst case of the next calls would pass the cap, no call is made and the run is told to stop."""
        brain = ants(tmp_path, cap=0.005)
        with pytest.raises(BudgetSpent):
            brain.decide_batch([("a", SENSE)] * 3)

    def test_every_call_is_recorded(self, tmp_path: Path) -> None:
        """Every decision is written to the record with what was asked and answered."""
        brain = ants(tmp_path)
        brain.decide_batch([("a", SENSE)])
        row = json.loads((tmp_path / "calls.jsonl").read_text().splitlines()[0])
        assert row["agent"] == "a" and row["action"] == ["pull", 10.0] and "prompt" in row


class TestVisionInstructions:
    """Test suite for the instructions model ants are given at each vision setting."""

    def test_model_ants_use_the_setting_instructions(self, tmp_path: Path) -> None:
        """Model ants at the board setting are given the board instructions."""
        from piano_movers.ant_brain import system_prompt

        brain = ModelAnts(FakeClient("ACTION: HOLD"), model="m", price=(2.0, 10.0), max_tokens=1024, cap_usd=1.0,
                          record=tmp_path / "c.jsonl", vision="board")
        assert brain.system == system_prompt("board")

    def test_model_ants_can_be_given_reworded_instructions(self, tmp_path: Path) -> None:
        """With a wording, model ants get that wording's instructions for their vision."""
        from piano_movers.robust_probe import instructions

        brain = ModelAnts(FakeClient("ACTION: HOLD"), model="m", price=(2.0, 10.0), max_tokens=1024, cap_usd=1.0,
                          record=tmp_path / "c.jsonl", vision="load", wording="reworded-b")
        assert brain.system == instructions("load", "reworded-b")

    def test_original_wording_keeps_the_step7_instructions(self, tmp_path: Path) -> None:
        """The default wording leaves the colonies' instructions exactly as they were."""
        from piano_movers.ant_brain import system_prompt

        brain = ModelAnts(FakeClient("ACTION: HOLD"), model="m", price=(2.0, 10.0), max_tokens=1024, cap_usd=1.0,
                          record=tmp_path / "c.jsonl", vision="grip", wording="original")
        assert brain.system == system_prompt("grip")

    def test_a_wording_that_changes_the_messages_is_refused(self, tmp_path: Path) -> None:
        """Goal-free also changes the board messages, which colonies do not do, so it is refused."""
        with pytest.raises(ValueError):
            ModelAnts(FakeClient("ACTION: HOLD"), model="m", price=(2.0, 10.0), max_tokens=1024, cap_usd=1.0,
                      record=tmp_path / "c.jsonl", vision="grip", wording="goal-free")


class TestThinking:
    """Test suite for asking the model with its thinking turned off."""

    def test_thinking_off_is_sent(self, tmp_path: Path) -> None:
        """With thinking off, each request asks for no thinking before answering (between tool calls only)."""
        sent: list[dict[str, object]] = []
        client = FakeClient("ACTION: HOLD")

        def create(**kwargs: object) -> SimpleNamespace:
            sent.append(kwargs)
            return client.create(**kwargs)

        client.messages = SimpleNamespace(create=create)
        brain = ModelAnts(client, model="claude-sonnet-5-5", price=(2.0, 10.0), max_tokens=4096, cap_usd=1.0,
                          record=tmp_path / "c.jsonl", thinking="disabled")
        brain.decide_batch([("a", SENSE)])
        assert sent[0]["thinking"] == {"type": "between_tools"} and sent[0]["max_tokens"] == 4096

    def test_thinking_off_on_haiku_is_disabled(self, tmp_path: Path) -> None:
        """On Haiku 5.5, thinking off is sent as the plain disabled setting, which that model accepts."""
        sent: list[dict[str, object]] = []
        client = FakeClient("ACTION: HOLD")

        def create(**kwargs: object) -> SimpleNamespace:
            sent.append(kwargs)
            return client.create(**kwargs)

        client.messages = SimpleNamespace(create=create)
        brain = ModelAnts(client, model="claude-haiku-5-5", price=(0.10, 0.50), max_tokens=4096, cap_usd=1.0,
                          record=tmp_path / "c.jsonl", thinking="disabled")
        brain.decide_batch([("a", SENSE)])
        assert sent[0]["thinking"] == {"type": "disabled"}

    def test_prices_are_known_for_both_models(self) -> None:
        """The price table holds the per-million-token prices the runs charge against their caps."""
        from piano_movers.model_ants import MODELS

        assert MODELS == {"claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50),
                          "claude-opus-5-5": (4.0, 20.0), "claude-fable-5-2": (8.0, 40.0)}

    def test_default_thinking_sends_no_setting(self, tmp_path: Path) -> None:
        """By default no thinking setting is sent, so the model does as shipped."""
        sent: list[dict[str, object]] = []
        client = FakeClient("ACTION: HOLD")

        def create(**kwargs: object) -> SimpleNamespace:
            sent.append(kwargs)
            return client.create(**kwargs)

        client.messages = SimpleNamespace(create=create)
        ModelAnts(client, model="m", price=(2.0, 10.0), max_tokens=1024, cap_usd=1.0,
                  record=tmp_path / "c.jsonl").decide_batch([("a", SENSE)])
        assert "thinking" not in sent[0]


class TestThinkingHigh:
    """Test suite for asking the model to think at high effort before answering."""

    @staticmethod
    def sent_with(tmp_path: Path, thinking: str) -> tuple[dict[str, object], dict[str, object]]:
        """Ask one agent with the given thinking setting; return the request sent and the call recorded."""
        sent: list[dict[str, object]] = []
        client = FakeClient("ACTION: HOLD")

        def create(**kwargs: object) -> SimpleNamespace:
            sent.append(kwargs)
            reply = client.create(**kwargs)
            reply.content.insert(0, SimpleNamespace(type="thinking", thinking=""))
            return reply

        client.messages = SimpleNamespace(create=create)
        ModelAnts(client, model="claude-haiku-5-5", price=(0.10, 0.50), max_tokens=16000, cap_usd=1.0,
                  record=tmp_path / "c.jsonl", thinking=thinking).decide_batch([("a", SENSE)])
        return sent[0], json.loads((tmp_path / "c.jsonl").read_text().splitlines()[0])

    def test_high_sends_high_effort(self, tmp_path: Path) -> None:
        """Thinking 'high' asks for high effort and leaves Haiku's adaptive thinking on."""
        request, _ = self.sent_with(tmp_path, "high")
        assert (request.get("output_config"), "thinking" in request) == ({"effort": "high"}, False)

    def test_each_call_records_how_many_thinking_blocks_came_back(self, tmp_path: Path) -> None:
        """The call record counts the reply's thinking blocks, so a run shows the model really thought."""
        _, row = self.sent_with(tmp_path, "high")
        assert row["thinking_blocks"] == 1

    def test_unknown_thinking_setting_is_refused(self, tmp_path: Path) -> None:
        """A misspelt setting fails at once rather than running a colony at the wrong effort."""
        with pytest.raises(ValueError):
            ModelAnts(FakeClient("x"), model="m", price=(1.0, 1.0), max_tokens=1, cap_usd=1.0,
                      record=tmp_path / "c.jsonl", thinking="hihg")


class RecordingClient(FakeClient):
    """A fake client that keeps every message it was sent."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.sent: list[str] = []

    def create(self, **request: object) -> SimpleNamespace:
        messages = request["messages"]
        assert isinstance(messages, list)
        self.sent.append(str(messages[0]["content"]))
        return super().create()


class TestMemory:
    """Test suite for an agent's memory of its own last seconds."""

    @staticmethod
    def brain(tmp_path: Path, seconds: int) -> tuple[ModelAnts, RecordingClient]:
        """Return model ants with the given memory and the client that records what they were sent."""
        client = RecordingClient("I pull.\nACTION: PULL 10")
        return ModelAnts(client, model="m", price=(0.1, 0.5), max_tokens=64, cap_usd=1.0,
                         record=tmp_path / "calls.jsonl", memory_seconds=seconds), client

    def test_without_memory_the_message_is_the_turn_message(self, tmp_path: Path) -> None:
        """The default is the counted runs' agent: each call is the present second alone."""
        ants_, client = self.brain(tmp_path, 0)
        ants_.decide_batch([("a", SENSE)])
        ants_.decide_batch([("a", SENSE)])

        assert MEMORY_HEADING not in client.sent[1]

    def test_the_second_call_remembers_the_first(self, tmp_path: Path) -> None:
        """One second later the agent is shown what it felt and what it answered."""
        ants_, client = self.brain(tmp_path, 10)
        ants_.decide_batch([("a", SENSE)])
        ants_.decide_batch([("a", SENSE)])

        assert ("1 second ago you were told:" in client.sent[1]) and ("You answered: I pull." in client.sent[1])

    def test_an_agent_remembers_only_itself(self, tmp_path: Path) -> None:
        """An agent asked for the first time remembers nothing, whatever the others did."""
        ants_, client = self.brain(tmp_path, 10)
        ants_.decide_batch([("a", SENSE)])
        ants_.decide_batch([("b", SENSE)])

        assert MEMORY_HEADING not in client.sent[1]

    def test_memories_older_than_the_window_are_forgotten(self, tmp_path: Path) -> None:
        """With a 2-second memory, the fourth second remembers the second and third only."""
        ants_, client = self.brain(tmp_path, 2)
        for _ in range(4):
            ants_.decide_batch([("a", SENSE)])

        assert (client.sent[3].count("you were told:"), "3 seconds ago" in client.sent[3]) == (2, False)

    def test_the_call_record_keeps_the_whole_message(self, tmp_path: Path) -> None:
        """The record holds exactly what the agent was sent, memory included."""
        ants_, client = self.brain(tmp_path, 10)
        ants_.decide_batch([("a", SENSE)])
        ants_.decide_batch([("a", SENSE)])
        rows = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]

        assert rows[1]["prompt"] == client.sent[1]
