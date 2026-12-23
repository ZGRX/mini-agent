# mini-agent-team

从零实现的精简多 Agent 系统，不使用 agent 框架。设计参考开源项目 [DS-Bot](https://github.com/Fei-Craft/DS-Bot)，代码为独立实现。

## 运行

需要 Python 3.9 以上，macOS 或 Linux。

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
```

离线演示，不需要密钥：

```bash
.venv/bin/python -m mini_agent.cli --demo
```

接真实模型：把 `.env.example` 复制为 `.env` 并填写，然后：

```bash
set -a; source .env; set +a; .venv/bin/python -m mini_agent.cli
```

测试：

```bash
.venv/bin/pytest
```

## 结构

| 文件 | 职责 |
|---|---|
| `mini_agent/agent.py` | Agent 循环 |
| `mini_agent/tools.py` | 工具定义、参数校验、执行 |
| `mini_agent/risk.py` | 工具风险分级 |
| `mini_agent/context.py` | 上下文管家：压缩或换段 |
| `mini_agent/guard.py` | 防空转检测 |
| `mini_agent/llm.py` | 模型接口，含测试用假模型 |
| `mini_agent/cli.py` | 命令行 |

## 上下文管理

先给回答留 8000 token，剩下的是可用空间：到 80% 开始整理，到 95% 还没腾出地方就暂停。

- 活没干完：**压缩**。旧消息变成摘要，最近的消息和用户当前的要求保留原文。
- 上一件事做完了：单独问一次模型，由它选**压缩**或**换段**（只带摘要重新开始）；没答好就换段。

token 数是按字符估算的。整理后旧消息不再保留，也还没有存盘。

## 安全边界

文件工具只能访问工作目录。`run_command` **没有沙箱**，命令能做当前用户能做的任何事，审批只能降低风险，不能代替沙箱。

| 风险 | 情况 | 处理 |
|---|---|---|
| 低 | 读工作目录里的普通文件、白名单命令 | 放行 |
| 中 | 新建普通文件 | 放行并显示 |
| 高 | 改动已有文件、碰敏感文件、其他命令、未知工具 | 问用户 |
| 严重 | 路径越界、少数明显的灾难命令 | 拒绝 |

敏感文件按文件名判断，列不全，所以不要把密钥放进工作目录。

## 进度

- [x] 1. Agent 循环、工具、防空转
- [x] 2. 工具风险分级和审批
- [x] 3. 上下文管家：压缩或换段
- [ ] 4. 长期记忆和 BM25 检索
- [ ] 5. 多 Bot 派活、持久化、崩溃恢复
- [ ] 6. 评测集和执行日志
