import json

import pytest

from mini_agent.risk import CRITICAL, HIGH, LOW, MEDIUM, RiskPolicy
from mini_agent.tools import Tool, Toolbox, workspace_tools


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    (root / "old.txt").write_text("旧内容")
    (root / ".env").write_text("KEY=x")
    (root / "link.txt").symlink_to(root / ".env")
    return root


@pytest.mark.parametrize("name, path, level", [
    ("list_files", ".", LOW),
    ("read_file", "old.txt", LOW),
    ("read_file", ".env", HIGH),
    ("read_file", ".ENV", HIGH),
    ("read_file", "link.txt", HIGH),
    ("read_file", "server.pem", HIGH),
    ("read_file", "../x", CRITICAL),
    ("write_file", "new.txt", MEDIUM),
    ("write_file", "old.txt", HIGH),
    ("append_file", "old.txt", HIGH),
    ("write_file", ".git/hooks/pre-commit", HIGH),
])
def test_file_risk(root, name, path, level):
    assert RiskPolicy(root)(name, {"path": path}).level == level


@pytest.mark.parametrize("command, level", [
    ("pwd", LOW),
    ("pwd; rm -rf old.txt", HIGH),
    ("cat old.txt", HIGH),
    ("rm -rf /tmp/abc", HIGH),
    ("find . -delete", HIGH),
    ("rm -rf /", CRITICAL),
    ("sudo rm -fr ~", CRITICAL),
    ("rm -rf /*; echo ok", CRITICAL),
])
def test_command_risk(root, command, level):
    # 只评级，不执行
    assert RiskPolicy(root)("run_command", {"command": command}).level == level


def make_box(root, answer, extra=()):
    asked = []

    def confirm(name, arguments):
        asked.append(name)
        return answer

    return Toolbox(workspace_tools(root) + list(extra), confirm, RiskPolicy(root)), asked


def run(box, name, **arguments):
    return box.execute(name, json.dumps(arguments))


def test_low_and_medium_do_not_ask(root):
    box, asked = make_box(root, False)
    assert run(box, "read_file", path="old.txt").ok
    assert run(box, "write_file", path="new.txt", content="x").ok
    assert asked == []


def test_high_asks_and_respects_no(root):
    box, asked = make_box(root, False)
    assert not run(box, "write_file", path="old.txt", content="x").ok
    assert asked == ["write_file"] and (root / "old.txt").read_text() == "旧内容"


def test_critical_is_denied_without_asking(root):
    ran = []
    fake = Tool("run_command", "", {"command": ""}, lambda command: ran.append(command) or "")
    box, asked = make_box(root, True, [fake])  # 用假工具顶替，规则失效时也不会真的执行
    assert not run(box, "run_command", command="rm -rf /").ok
    assert asked == [] and ran == []


def test_unknown_tool_asks_by_default(root):
    box, asked = make_box(root, False, [Tool("send_email", "", {}, lambda: "已发送")])
    assert not run(box, "send_email").ok
    assert asked == ["send_email"]
