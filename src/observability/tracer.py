"""模块四 · 推理轨迹记录（方案 5.4.2「推理轨迹记录」）。

Agent 每回答一次问题都会产生一条完整轨迹
（``src.agent.AgentResult``：Thought → Action → Observation → 最终答案）。
本模块负责把轨迹**持久化**下来，供三处消费：

1. 前端「历史轨迹」面板 —— 回看某次推理到底调用了哪些工具、失败了几次；
2. 评测脚本 —— 统计决策路径（工具选择、重试、死循环终止）；
3. 交付报告 —— 轨迹截图素材（``AgentResult.trace_text()`` 已提供可读文本）。

存储：内存环形缓冲（默认 500 条）+ 可选 JSONL 文件追加，两者互相独立，
离线、无依赖、可单测。**不依赖 Streamlit**，因此也能被 CLI / 评测脚本复用。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.agent import AgentResult
from src.text_utils import best_effort_call, best_effort_write


class TraceRecorder:
    """按时间顺序记录 Agent 推理轨迹。

    用法::

        from src.observability import TraceRecorder

        recorder = TraceRecorder("data/logs/agent_traces.jsonl")
        result = agent.run("ViT 用了多大的 patch？")
        recorder.record(result)
        recorder.recent(3)          # 最近 3 条轨迹
        recorder.get(result.trace_id)
    """

    def __init__(self, path: Optional[str | Path] = None, *, max_records: int = 500) -> None:
        self.path = Path(path) if path else None
        self.max_records = max(1, int(max_records))
        self._records: List[Dict[str, Any]] = []
        if self.path is not None:
            best_effort_call(
                lambda: self.path.parent.mkdir(parents=True, exist_ok=True),
                label="轨迹目录",
            )

    # ------------------------------------------------------------------ #
    # 写入
    # ------------------------------------------------------------------ #
    def record(self, result: AgentResult) -> Dict[str, Any]:
        """记录一条轨迹，返回可 JSON 序列化的字典。"""
        data = result.to_dict() if isinstance(result, AgentResult) else dict(result)
        self._append(data)
        self._persist(data)
        return data

    def _append(self, data: Dict[str, Any]) -> None:
        self._records.append(data)
        if len(self._records) > self.max_records:
            self._records = self._records[-self.max_records:]

    def _persist(self, data: Dict[str, Any]) -> None:
        """尽力追加到 JSONL；不可写时只保留内存记录（**不抛异常**）。

        实测：容器把 data 目录挂成只读（`-v data:/app/data:ro`）时，这里抛出的
        OSError 会冒泡打断调用方（例如前端的一轮问答）。
        """
        if self.path is None:
            return
        best_effort_write(self.path, json.dumps(data, ensure_ascii=False) + "\n",
                          mode="a", label="推理轨迹")

    # ------------------------------------------------------------------ #
    # 读取
    # ------------------------------------------------------------------ #
    def recent(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """返回最近 ``limit`` 条轨迹（默认全部）。"""
        if limit is None:
            return list(self._records)
        return self._records[-max(0, int(limit)):]

    def get(self, trace_id: str) -> Optional[Dict[str, Any]]:
        """按 trace_id 查轨迹（无则返回 None）。"""
        for record in reversed(self._records):
            if record.get("trace_id") == trace_id:
                return record
        return None

    def clear(self) -> None:
        """清空内存缓冲（文件里的历史记录不受影响）。"""
        self._records.clear()

    def reset(self) -> None:
        """清空内存缓冲并删除持久化文件。"""
        self._records.clear()
        if self.path is not None and self.path.exists():
            self.path.unlink()

    # ------------------------------------------------------------------ #
    # 汇总
    # ------------------------------------------------------------------ #
    def count(self) -> int:
        return len(self._records)

    def stats(self) -> Dict[str, Any]:
        """轨迹记录器的自身状态（供前端状态面板展示）。"""
        return {
            "records": self.count(),
            "max_records": self.max_records,
            "path": str(self.path) if self.path else None,
            "trace_ids": [r.get("trace_id") for r in self._records[-20:]],
        }

    def to_dict(self) -> Dict[str, Any]:
        return {"records": list(self._records)}

    def export_json(self, path: str | Path) -> None:
        """把当前内存中的全部轨迹导出为 JSON 文件。"""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
