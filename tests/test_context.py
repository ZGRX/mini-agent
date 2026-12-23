import json

import pytest

from mini_agent.agent import Agent
from mini_agent.context import ContextSteward, estimate
from mini_agent.llm import Reply, ScriptedModel, ToolCall
from mini_agent.tools import Tool, Toolbox

SWITCH, COMPACT = Reply('{"action": "switch"}'), Reply('{"action": "compact"}')


def make(replies, window=4_000, output="长" * 1_000):
    model = ScriptedModel(replies)
    toolbox = Toolbox([Tool("look", "", {"n": ""}, lambda n: n + output)], lambda name, args: True)
    events = []
    agent = Agent(model, toolbox, on_event=lambda kind, data: events.append(data["text"]) if kind == "context" else None,
                  steward=ContextSteward(model, window, reserve=0))
    return agent, model, events


def look(n):
    return Reply(tool_calls=[ToolCall(f"c{n}", "look", json.dumps({"n": str(n)}))])


def assert_pairs(messages):
    asked = [c["id"] for m in messages for c in m.get("tool_calls", [])]
    assert asked == [m["tool_call_id"] for m in messages if m["role"] == "tool"]


def test_lines_match_the_documented_example():
    steward = ContextSteward(None, window=128_000, reserve=8_000)
    assert (steward.check, steward.hard) == (96_000, 114_000)


def test_compacts_in_the_middle_of_work_and_keeps_request():
    agent, model, events = make([look(1), look(2), look(3), Reply("摘要甲"), Reply("完成")])
    assert agent.run("查三样东西，不许删文件").status == "done"
    assert events == ["已压缩旧对话"]
    sent = model.requests[-1]
    assert "摘要甲" in sent[1]["content"] and "不许删文件" in sent[1]["content"]
    assert_pairs(sent)


def test_recent_messages_stay_word_for_word():
    agent, model, _ = make([look(i) for i in range(12)] + [Reply("摘要"), Reply("完成")], output="长" * 200)
    agent.run("查")
    sent = model.requests[-1]
    assert sent[-1]["content"] == "11" + "长" * 200 and len(sent) > 3
    assert_pairs(sent)


@pytest.mark.parametrize("answer, event", [
    (SWITCH, "已换到新的一段"),
    (COMPACT, "已压缩旧对话"),
    (Reply("我觉得都行"), "已换到新的一段"),
])
def test_after_finished_work_the_model_chooses(answer, event):
    agent, model, events = make([Reply("答" * 3_300), answer, Reply("摘要乙"), Reply("好")])
    agent.run("第一件事")
    assert agent.run("第二件事").text == "好"
    assert events == [event]
    assert "摘要乙" in model.requests[-1][1]["content"] and model.requests[-1][-1]["content"] == "第二件事"


def test_paused_work_is_compacted_without_asking():
    agent, _, events = make([look(1), look(2), look(3), Reply("摘要"), Reply("完成")])
    agent.max_steps = 3
    assert agent.run("查").status == "paused"
    assert agent.run("继续").status == "done"
    assert events == ["已压缩旧对话"]


def test_failed_summary_keeps_history_and_goes_on():
    agent, model, events = make([look(1), look(2), look(3), Reply(""), Reply("完成")])
    assert agent.run("查").status == "done"
    assert events[0].startswith("整理失败") and len(model.requests[-1]) == 8


def test_never_sends_past_the_hard_line():
    agent, model, _ = make([look(1), look(2), look(3), Reply("")], output="长" * 1_250)
    result = agent.run("查")
    assert result.status == "paused" and "已满" in result.text
    assert model.replies == []


def test_huge_message_does_not_get_stuck():
    agent, _, _ = make([Reply("摘要"), Reply("看到了")])
    assert agent.run("字" * 9_000).status == "done"
    assert estimate(agent.messages) < agent.steward.check


def test_repeated_compaction_stays_bounded():
    agent, model, events = make([], output="长" * 900)

    class Endless:
        n = 0

        def complete(self, messages, tools):
            assert estimate(messages) < agent.steward.hard
            assert_pairs(messages)
            if not tools:
                return Reply("摘" * 5_000)
            self.n += 1
            return look(self.n)

    agent.model = agent.steward.model = Endless()
    assert agent.run("一直查").steps == 30
    assert len(events) > 3 and all("压缩" in e for e in events)
