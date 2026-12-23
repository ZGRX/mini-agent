"""命令行入口：python -m mini_agent.cli [--demo] [--workspace 目录]"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .agent import Agent
from .context import ContextSteward
from .llm import LLMError, OpenAICompatibleModel, Reply, ScriptedModel, ToolCall
from .risk import Risk, RiskPolicy
from .tools import Toolbox, workspace_tools


def ask_user(name: str, arguments: dict) -> bool:
    print(f"\n需要确认 {name}：")
    for key, value in arguments.items():
        # repr 会转义控制字符，防止参数里藏终端指令伪造显示内容
        print(f"  {key} = {value!r}")
    try:
        return input("允许吗？[y/N] ").strip().lower() == "y"
    except EOFError:
        return False


def show(kind: str, data: dict) -> None:
    if kind == "tool_call":
        print(f"  -> {data['name']} {data['arguments'][:200]!r}")
    elif kind == "context":
        print(f"  [上下文] {data['text'][:200]!r}")
    else:
        print(f"  <- {'成功' if data['ok'] else '失败'} {data['text'][:200]!r}")


def show_risk(name: str, risk: Risk) -> None:
    print(f"  [{risk.level}风险] {name}：{risk.reason!r}")


def demo_model() -> ScriptedModel:
    code = "print(sum(range(1, 101)))\n"
    return ScriptedModel([
        Reply(tool_calls=[ToolCall("1", "write_file", json.dumps({"path": "sum.py", "content": code}))]),
        Reply(tool_calls=[ToolCall("2", "run_command", json.dumps({"command": "python3 sum.py"}))]),
        Reply("演示结束：写了 sum.py 并运行。（离线剧本，不是真实模型的回答）"),
    ])


def real_model() -> OpenAICompatibleModel:
    names = ["MINI_AGENT_BASE_URL", "MINI_AGENT_MODEL", "MINI_AGENT_API_KEY"]
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        sys.exit(f"缺少环境变量：{', '.join(missing)}。见 .env.example，或先用 --demo 离线体验。")
    return OpenAICompatibleModel(*(os.environ[name] for name in names))


def context_window() -> int:
    raw = os.environ.get("MINI_AGENT_CONTEXT_WINDOW") or "128000"
    if not raw.isdecimal() or int(raw) < 8_000:
        sys.exit("MINI_AGENT_CONTEXT_WINDOW 必须是不小于 8000 的整数")
    return int(raw)


def main() -> None:
    parser = argparse.ArgumentParser(prog="mini-agent")
    parser.add_argument("--demo", action="store_true", help="用离线剧本演示，不需要密钥")
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    args = parser.parse_args()

    model = demo_model() if args.demo else real_model()
    args.workspace.mkdir(parents=True, exist_ok=True)
    toolbox = Toolbox(workspace_tools(args.workspace), ask_user, RiskPolicy(args.workspace), show_risk)
    agent = Agent(model, toolbox, on_event=show, steward=ContextSteward(model, context_window()))

    if args.demo:
        print_result(agent, "写个脚本计算 1 到 100 的和，并运行它")
        return
    print("输入消息开始，Ctrl+D 退出，Ctrl+C 打断当前任务。")
    while True:
        try:
            text = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text:
            print_result(agent, text)


def print_result(agent: Agent, text: str) -> None:
    try:
        result = agent.run(text)
    except LLMError as error:
        print(f"\n[出错] {error}")
    except KeyboardInterrupt:
        print("\n[已打断]")
    else:
        print(f"\n助手：{result.text}" if result.status == "done" else f"\n[已暂停] {result.text}。可以补充说明后继续。")


if __name__ == "__main__":
    main()
