import json
import time

import pytest

from mini_agent.tools import MAX_OUTPUT, Toolbox, workspace_tools


@pytest.fixture
def box(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    return Toolbox(workspace_tools(root, command_timeout=1), lambda name, args: True)


def run(box, name, **arguments):
    return box.execute(name, json.dumps(arguments))


def test_write_then_read(box):
    assert run(box, "write_file", path="子目录/a.txt", content="内容").ok
    assert run(box, "read_file", path="子目录/a.txt").text == "内容"


def test_paths_cannot_escape(box, tmp_path):
    (tmp_path / "secret").write_text("x")
    (tmp_path / "work" / "link").symlink_to(tmp_path / "secret")
    (tmp_path / "work-evil").mkdir()
    for path in ["../secret", str(tmp_path / "secret"), "link", "../work-evil"]:
        result = run(box, "read_file", path=path)
        assert not result.ok and "超出工作目录" in result.text


def test_rejected_action_does_not_happen(tmp_path):
    box = Toolbox(workspace_tools(tmp_path), lambda name, args: False)
    assert not run(box, "write_file", path="a", content="x").ok
    assert not run(box, "run_command", command="touch b").ok
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("raw", ["{坏的", "[]", "{}", '{"path": 1}', '{"path": ".", "more": "x"}'])
def test_bad_arguments(box, raw):
    assert not box.execute("list_files", raw).ok


def test_unknown_tool(box):
    assert "可用" in box.execute("nope", "{}").text


def test_command_failure_keeps_output(box):
    result = run(box, "run_command", command="echo 原因; exit 3")
    assert not result.ok and "退出码 3" in result.text and "原因" in result.text


def test_timeout_kills_child_processes(box, tmp_path):
    started = time.monotonic()
    result = run(box, "run_command", command="(sleep 2; touch leaked) & wait")
    assert not result.ok and "已终止" in result.text
    assert time.monotonic() - started < 1.9
    time.sleep(1.5)
    assert not (tmp_path / "work" / "leaked").exists()


def test_api_key_hidden_from_commands(box, monkeypatch):
    monkeypatch.setenv("MINI_AGENT_API_KEY", "test-value")
    assert "test-value" not in run(box, "run_command", command="env").text


def test_long_output_keeps_both_ends(box):
    text = run(box, "run_command", command="echo START; seq 1 9999; echo END").text
    assert text.startswith("START") and text.endswith("END") and len(text) < MAX_OUTPUT + 100
