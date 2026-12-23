import json

import pytest

from mini_agent.agent import Agent
from mini_agent.llm import Reply, ScriptedModel, ToolCall
from mini_agent.tools import Tool, Toolbox, workspace_tools


def call(name, _id="c1", **arguments):
    return ToolCall(_id, name, json.dumps(arguments))


def make(tmp_path, replies, confirm=lambda name, args: True, **kwargs):
    model = ScriptedModel(replies)
    return Agent(model, Toolbox(workspace_tools(tmp_path), confirm), **kwargs), model


def assert_every_call_answered(messages):
    asked = [c["id"] for m in messages for c in m.get("tool_calls", [])]
    answered = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
    assert asked == answered


def test_tool_result_goes_back_to_model(tmp_path):
    (tmp_path / "a.txt").write_text("你好", encoding="utf-8")
    agent, model = make(tmp_path, [Reply(tool_calls=[call("read_file", path="a.txt")]), Reply("读完了")])
    result = agent.run("读一下")
    assert (result.status, result.text, result.steps) == ("done", "读完了", 2)
    assert model.requests[1][-1] == {"role": "tool", "tool_call_id": "c1", "content": "你好"}


def test_history_kept_between_messages(tmp_path):
    agent, model = make(tmp_path, [Reply("一"), Reply("二")])
    agent.run("第一句")
    agent.run("第二句")
    assert [m["role"] for m in model.requests[1]] == ["system", "user", "assistant", "user"]


def test_error_is_returned_so_model_can_recover(tmp_path):
    agent, model = make(tmp_path, [Reply(tool_calls=[call("read_file", path="没有.txt")]), Reply("文件不存在")])
    assert agent.run("读").status == "done"
    assert model.requests[1][-1]["content"].startswith("错误：")


def test_repeated_call_pauses_and_can_continue(tmp_path):
    same = [Reply(tool_calls=[call("list_files", f"c{i}", path=".")]) for i in range(3)]
    agent, _ = make(tmp_path, same + [Reply("换个办法")])
    result = agent.run("看看")
    assert result.status == "paused" and result.steps == 3
    assert_every_call_answered(agent.messages)
    assert agent.run("继续").status == "done"


def test_step_limit(tmp_path):
    replies = [Reply(tool_calls=[call("write_file", f"c{i}", path=f"{i}", content="x")]) for i in range(5)]
    agent, _ = make(tmp_path, replies, max_steps=4)
    result = agent.run("写")
    assert (result.status, result.steps) == ("paused", 4)


def test_interrupt_leaves_valid_history(tmp_path):
    def interrupted():
        raise KeyboardInterrupt

    model = ScriptedModel([Reply(tool_calls=[ToolCall("a", "stop", "{}"), ToolCall("b", "stop", "{}")]), Reply("好")])
    agent = Agent(model, Toolbox([Tool("stop", "", {}, interrupted)], lambda n, a: True))
    with pytest.raises(KeyboardInterrupt):
        agent.run("做")
    assert_every_call_answered(agent.messages)
    assert agent.run("继续").status == "done"
