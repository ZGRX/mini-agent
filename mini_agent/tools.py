"""工具定义和执行。出错时把原因作为结果还给模型，让它自己改正，而不是让程序崩溃。"""
from __future__ import annotations

import json
import os
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

MAX_OUTPUT = 8_000

Confirm = Callable[[str, dict], bool]


class ToolError(Exception):
    """可以直接告诉模型的错误。"""


@dataclass
class ToolResult:
    text: str
    ok: bool = True


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, str]  # 参数名 -> 说明。这一阶段的参数都是必填字符串
    run: Callable[..., str]
    needs_confirm: bool = False

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {k: {"type": "string", "description": v} for k, v in self.parameters.items()},
                    "required": list(self.parameters),
                    "additionalProperties": False,
                },
            },
        }


def clip(text: str, limit: int = MAX_OUTPUT) -> str:
    """留头留尾：命令的报错通常在最后。"""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... 省略 {len(text) - 2 * half} 个字符 ...]\n{text[-half:]}"


class Toolbox:
    def __init__(self, tools: list[Tool], confirm: Confirm, assess=None, on_risk=None):
        self.tools = {tool.name: tool for tool in tools}
        self.confirm = confirm
        self.assess = assess  # 风险规则，见 risk.py。没有规则时按 needs_confirm 决定
        self.on_risk = on_risk or (lambda name, risk: None)

    def schemas(self) -> list[dict]:
        return [tool.schema() for tool in self.tools.values()]

    def execute(self, name: str, raw_arguments: str) -> ToolResult:
        try:
            tool = self.tools.get(name)
            if tool is None:
                raise ToolError(f"没有名为 {name} 的工具，可用：{', '.join(self.tools)}")
            arguments = self._parse(tool, raw_arguments)
            self._approve(tool, arguments)
            return ToolResult(clip(tool.run(**arguments)))
        except ToolError as error:
            return ToolResult(clip(f"错误：{error}"), ok=False)
        except (OSError, ValueError) as error:
            return ToolResult(clip(f"错误：{type(error).__name__}: {error}"), ok=False)

    def _approve(self, tool: Tool, arguments: dict) -> None:
        """不允许执行时抛出 ToolError。"""
        ask = tool.needs_confirm
        if self.assess:
            risk = self.assess(tool.name, arguments)
            self.on_risk(tool.name, risk)
            if risk.level == "严重":
                raise ToolError(f"操作被安全规则拒绝：{risk.reason}。不要换写法重试。")
            # 只有明确的低、中风险才放行，其他等级都要问
            ask = risk.level not in ("低", "中")
        if ask and not self.confirm(tool.name, arguments):
            raise ToolError("用户拒绝了这次操作。不要重试，换个办法或询问用户。")

    @staticmethod
    def _parse(tool: Tool, raw: str) -> dict[str, str]:
        try:
            arguments = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ToolError(f"参数不是合法 JSON：{error}") from error
        if not isinstance(arguments, dict) or set(arguments) != set(tool.parameters):
            raise ToolError(f"参数必须正好是：{', '.join(tool.parameters)}")
        if not all(isinstance(value, str) for value in arguments.values()):
            raise ToolError("所有参数都必须是字符串")
        return arguments


def resolve_inside(root: Path, path: str) -> Path:
    # resolve() 会展开 .. 和符号链接，展开后再判断才防得住越界
    target = (root / path).resolve()
    if target != root and root not in target.parents:
        raise ToolError(f"路径超出工作目录：{path}")
    return target


def workspace_tools(root: Path, command_timeout: float = 60) -> list[Tool]:
    root = root.resolve()

    def inside(path: str) -> Path:
        return resolve_inside(root, path)

    def list_files(path: str) -> str:
        entries = sorted(inside(path).iterdir())
        return "\n".join(e.name + ("/" if e.is_dir() else "") for e in entries) or "（空目录）"

    def read_file(path: str) -> str:
        return inside(path).read_text(encoding="utf-8")

    def write_file(path: str, content: str) -> str:
        target = inside(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"已写入 {path}（{len(content)} 个字符）"
        
    def append_file(path: str, content: str) -> str:
        target = inside(path)
        with target.open("a", encoding="utf-8") as file:#"a" 追加模式
            file.write(content)
        return f"已追加到 {path}"

    def run_command(command: str) -> str:
        # 不把模型密钥传给子进程，避免被命令读走
        env = {k: v for k, v in os.environ.items() if not k.startswith("MINI_AGENT_")}
        process = subprocess.Popen(
            command, shell=True, cwd=root, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            output, _ = process.communicate(timeout=command_timeout)
        except BaseException as error:
            # 只杀 shell 会留下它启动的子进程，所以杀整个进程组
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            if isinstance(error, subprocess.TimeoutExpired):
                raise ToolError(f"命令超过 {command_timeout:g} 秒，已终止") from error
            raise
        text = clip(output.decode("utf-8", "replace").strip() or "（没有输出）")
        if process.returncode != 0:
            raise ToolError(f"命令退出码 {process.returncode}\n{text}")
        return text

    return [
        Tool("list_files", "列出工作目录下某个文件夹的内容。", {"path": "相对路径，根目录用 ."}, list_files),
        Tool("read_file", "读取工作目录里的文本文件。", {"path": "相对路径"}, read_file),
        Tool("write_file", "写入文本文件，已存在则覆盖。", {"path": "相对路径", "content": "完整内容"}, write_file, True),
        Tool("append_file", "在文本文件末尾追加内容。", {"path": "相对路径", "content": "要追加的内容"}, append_file, True),
        Tool("run_command", "在工作目录执行 shell 命令。", {"command": "要执行的命令"}, run_command, True),
        
    ]
