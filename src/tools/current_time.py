"""当前时间工具（方案 5.3.2 第 6 项）。

看起来很"没用"，但在 Agent 里它是**最容易暴露两个工程问题**的工具：

1. **路由**：问"今天几号"时走检索纯属浪费 —— 这类问题应被
   :class:`~src.agent.router.ToolRouter` 直接路由到本工具，不消耗检索与生成开销。
2. **可测试性**：时间带来的不确定性会让单测在跨日/跨时区时随机失败，
   因此这里允许注入 ``now_provider``，测试可固定时间。
"""

from __future__ import annotations

import datetime as _dt
from typing import Any, Callable, Dict, Optional

from src.tools.base import BaseTool, ToolResult

_WEEKDAYS_CN = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]


def _local_now() -> _dt.datetime:
    return _dt.datetime.now().astimezone()


class CurrentTimeTool(BaseTool):
    """返回系统当前日期与时间。"""

    name = "current_time"
    description = (
        "获取系统当前日期与时间（含星期）。"
        "回答「今天几号」「现在几点」「今年是哪一年」这类问题时使用本工具，不要检索知识库。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "format": {
                "type": "string",
                "enum": ["full", "date", "time"],
                "description": "full=日期+时间（默认）；date=只要日期；time=只要时间。",
            },
            "offset_hours": {
                "type": "number",
                "description": "相对本机时区的偏移小时数（例如 0=本机，8=东八区）。默认本机时区。",
            },
        },
        "required": [],
    }
    aliases = {"fmt": "format", "timezone": "offset_hours", "tz": "offset_hours"}

    def __init__(self, now_provider: Optional[Callable[[], _dt.datetime]] = None) -> None:
        self._now_provider = now_provider or _local_now

    def run(self, format: str = "full", offset_hours: Optional[float] = None, **kwargs: Any) -> ToolResult:
        mode = (format or "full").strip().lower()
        if mode not in {"full", "date", "time"}:
            mode = "full"

        now = self._now_provider()
        if now.tzinfo is None:
            # 无时区的时间按"本机本地时间"解释（astimezone() 对 naive 时间的语义），
            # 这样注入固定时间的测试与真实调用行为一致
            now = now.astimezone()
        if offset_hours is not None:
            now = now.astimezone(_dt.timezone(_dt.timedelta(hours=float(offset_hours))))

        date_text = now.strftime("%Y-%m-%d")
        time_text = now.strftime("%H:%M:%S")
        weekday = _WEEKDAYS_CN[now.weekday()]

        if mode == "date":
            content = f"今天是 {date_text}（{weekday}）。"
        elif mode == "time":
            content = f"现在时间是 {time_text}（{date_text} {weekday}）。"
        else:
            content = f"当前时间：{date_text} {time_text}（{weekday}，时区 {now.strftime('%z')}）。"

        return ToolResult(
            ok=True,
            content=content,
            metadata={
                "iso": now.isoformat(),
                "date": date_text,
                "time": time_text,
                "weekday": weekday,
                "weekday_index": now.weekday(),
                "timestamp": now.timestamp(),
                "timezone": now.strftime("%z"),
                "format": mode,
            },
        )
