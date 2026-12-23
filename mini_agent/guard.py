"""防空转：只看确定的信号，不让模型自己判断有没有卡住。"""
from __future__ import annotations

import hashlib
import json
from collections import deque


def signature(name: str, arguments: str, result: str) -> str:
    """把结果也算进来：反复查询一个正在变化的状态，不算空转。"""
    try:
        arguments = json.dumps(json.loads(arguments), sort_keys=True)  # 忽略空格和键的顺序
    except ValueError:
        pass
    return hashlib.sha256(json.dumps([name, arguments, result]).encode()).hexdigest()


class LoopGuard:
    def __init__(self, repeat: int = 3, cycle: int = 3, errors: int = 5):
        self.repeat = repeat
        self.cycle = cycle
        self.errors = errors
        self.recent: deque[str] = deque(maxlen=max(repeat, cycle * 2))
        self.error_steps = 0

    def record_call(self, name: str, arguments: str, result: str) -> None:
        self.recent.append(signature(name, arguments, result))

    def end_step(self, all_failed: bool) -> str | None:
        """一步结束后调用。返回暂停原因，没问题则返回 None。"""
        self.error_steps = self.error_steps + 1 if all_failed else 0
        calls = list(self.recent)
        tail = calls[-self.repeat:]
        if len(tail) == self.repeat and len(set(tail)) == 1:
            return f"同一个工具调用连续 {self.repeat} 次得到相同结果"
        tail = calls[-self.cycle * 2:]
        if len(tail) == self.cycle * 2 and len(set(tail[::2])) == 1 and len(set(tail[1::2])) == 1:
            return f"两个工具调用来回循环了 {self.cycle} 轮"
        if self.error_steps >= self.errors:
            return f"连续 {self.errors} 步工具全部出错"
        return None
