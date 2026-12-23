"""给每次工具调用评风险。原则：认不出来的一律算高风险，交给用户决定。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .tools import ToolError, resolve_inside

LOW = "低"            # 直接放行
MEDIUM = "中"         # 放行，但要让用户看到
HIGH = "高"           # 问用户
CRITICAL = "严重"     # 直接拒绝，不问

# 白名单：整条命令必须完全一样，否则 "pwd; rm -rf x" 也能混进来
SAFE_COMMANDS = {"pwd", "ls", "ls -la", "whoami", "date"}

# 黑名单永远列不全，只是额外保险：没匹配到的仍然要问用户
FATAL_COMMANDS = [
    re.compile(r"\brm\b[^;&|\n]*\s(/|~|\$HOME)/?\*?\s*($|[;&|\n])"),  # 删除根目录或主目录
    re.compile(r"\bmkfs"),                                          # 格式化磁盘
    re.compile(r"\bdd\b[^;&|\n]*\bof=/dev/(sd|nvme|r?disk)"),       # 直接覆写磁盘
]

SENSITIVE_WORDS = ("id_rsa", "id_ed25519", "credential", "secret", "password", "token")
SENSITIVE_SUFFIXES = (".pem", ".key", ".p12")


@dataclass
class Risk:
    level: str
    reason: str


def is_sensitive(relative: Path) -> bool:
    # 统一成小写：macOS 上 .ENV 和 .env 是同一个文件
    parts = [part.lower() for part in relative.parts]
    return any(
        part.startswith(".") or part.endswith(SENSITIVE_SUFFIXES) or any(word in part for word in SENSITIVE_WORDS)
        for part in parts
    )


class RiskPolicy:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def __call__(self, name: str, arguments: dict) -> Risk:
        if name == "run_command":
            return self._command(arguments["command"])
        if name in ("list_files", "read_file", "write_file", "append_file"):
            return self._file(name, arguments["path"])
        return Risk(HIGH, "没有为这个工具定义规则")

    def _command(self, command: str) -> Risk:
        if any(pattern.search(command) for pattern in FATAL_COMMANDS):
            return Risk(CRITICAL, "可能造成无法恢复的破坏")
        if command.strip() in SAFE_COMMANDS:
            return Risk(LOW, "白名单里的只读命令")
        return Risk(HIGH, "命令不在白名单里")

    def _file(self, name: str, path: str) -> Risk:
        try:
            target = resolve_inside(self.root, path)
        except ToolError as error:
            return Risk(CRITICAL, str(error))
        # 用展开后的真实路径判断，否则可以用符号链接给 .env 换个普通名字
        if is_sensitive(target.relative_to(self.root)):
            return Risk(HIGH, "隐藏文件或可能含有密钥的文件")
        if name in ("list_files", "read_file"):
            return Risk(LOW, "只读取工作目录")
        if target.exists():
            return Risk(HIGH, "会改动已有文件")
        return Risk(MEDIUM, "在工作目录里新建文件")
