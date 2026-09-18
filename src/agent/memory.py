"""模块三 · 多轮对话记忆管理（方案 5.3.4）。

三个必须实现的能力：

1. **会话隔离** —— 按 ``session_id`` 分桶，不同用户/会话的上下文互不可见；
2. **滑动窗口 Token 管理** —— 按 :func:`src.text_utils.estimate_tokens` 估算，
   超出 ``window_tokens`` 时从最旧的消息开始丢弃，保证 Prompt 不会无限增长；
3. **对话摘要压缩** —— 轮次超过 ``summarize_threshold`` 时，把"较老的历史"
   交给 LLM 压成一段摘要（``keep_recent_turns`` 轮仍保留原文），
   之后每轮用「摘要 + 最近原文」组装上下文。

没有 LLM 时摘要走**确定性的离线路径**（抽取式压缩），保证离线环境与单测
也能完整跑通 —— 与模块二"降级不静默"的做法一致：摘要来源会在
``summary_source`` 里标明是 ``llm`` 还是 ``extractive``。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from src.config import MemoryConfig
from src.text_utils import estimate_tokens, truncate_by_tokens

#: 角色取值
ROLES = ("system", "user", "assistant", "tool")


@dataclass
class Turn:
    """一轮消息（用户提问、助手回答或工具观察）。"""

    role: str
    content: str
    timestamp: float = field(default_factory=time.time)
    tokens: int = 0
    kind: str = ""            # question | answer | observation | summary
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            self.role = "user"
        if not self.tokens:
            self.tokens = estimate_tokens(self.content)

    def to_message(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "tokens": self.tokens,
            "kind": self.kind,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


@dataclass
class SessionState:
    """单个会话的全部状态（会话隔离的最小单位）。"""

    session_id: str
    turns: List[Turn] = field(default_factory=list)
    summary: str = ""
    summary_source: str = ""      # llm | extractive
    summarized_turns: int = 0     # 已被摘要覆盖的历史轮次数量
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    summarize_calls: int = 0
    dropped_turns: int = 0

    def total_tokens(self) -> int:
        return sum(turn.tokens for turn in self.turns) + estimate_tokens(self.summary)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn_count": len(self.turns),
            "summary": self.summary,
            "summary_source": self.summary_source,
            "summarized_turns": self.summarized_turns,
            "dropped_turns": self.dropped_turns,
            "total_tokens": self.total_tokens(),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class ConversationMemory:
    """按会话隔离的对话记忆。"""

    def __init__(
        self,
        *,
        llm: Optional[Any] = None,
        config: Optional[MemoryConfig] = None,
        default_session: str = "default",
    ) -> None:
        self.llm = llm
        self.config = config or MemoryConfig()
        self.default_session = default_session
        self._sessions: Dict[str, SessionState] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ #
    # 会话管理
    # ------------------------------------------------------------------ #
    def session(self, session_id: str = "") -> SessionState:
        key = session_id or self.default_session
        with self._lock:
            state = self._sessions.get(key)
            if state is None:
                state = SessionState(session_id=key)
                self._sessions[key] = state
            return state

    def session_ids(self) -> List[str]:
        with self._lock:
            return list(self._sessions.keys())

    def clear(self, session_id: str = "") -> None:
        """清空某个会话（不影响其他会话）。"""
        with self._lock:
            self._sessions.pop(session_id or self.default_session, None)

    def reset(self) -> None:
        with self._lock:
            self._sessions.clear()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "sessions": len(self._sessions),
                "window_tokens": self.config.window_tokens,
                "summarize_threshold": self.config.summarize_threshold,
                "keep_recent_turns": self.config.keep_recent_turns,
                "llm": getattr(self.llm, "name", "") if self.llm else "",
                "details": [state.to_dict() for state in self._sessions.values()],
            }

    # ------------------------------------------------------------------ #
    # 写入
    # ------------------------------------------------------------------ #
    def add_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        kind: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Turn:
        turn = Turn(
            role=role,
            content=content or "",
            kind=kind,
            metadata=dict(metadata or {}),
        )
        with self._lock:
            state = self.session(session_id)
            state.turns.append(turn)
            state.updated_at = time.time()
            overflow = len(state.turns) - max(self.config.max_turns, 1)
            if overflow > 0:
                # 超上限时先压缩再丢弃，避免"静默丢历史"
                self._summarize_locked(state, force=True)
                if len(state.turns) > self.config.max_turns:
                    dropped = len(state.turns) - self.config.max_turns
                    del state.turns[:dropped]
                    state.dropped_turns += dropped
                    state.summarized_turns = max(state.summarized_turns - dropped, 0)
        return turn

    def add_question(self, session_id: str, question: str, **metadata: Any) -> Turn:
        return self.add_turn(session_id, "user", question, kind="question", metadata=metadata)

    def add_answer(self, session_id: str, answer: str, **metadata: Any) -> Turn:
        return self.add_turn(session_id, "assistant", answer, kind="answer", metadata=metadata)

    def add_exchange(
        self, session_id: str, question: str, answer: str, **metadata: Any
    ) -> None:
        """一次问答一起写入（Agent 一轮结束后调用）。"""
        self.add_question(session_id, question, **metadata)
        self.add_answer(session_id, answer, **metadata)

    # ------------------------------------------------------------------ #
    # 读取
    # ------------------------------------------------------------------ #
    def history(self, session_id: str = "", *, limit: Optional[int] = None) -> List[Turn]:
        turns = list(self.session(session_id).turns)
        if limit is not None and limit >= 0:
            return turns[-limit:] if limit else []
        return turns

    def context_tokens(self, session_id: str = "") -> int:
        return self.session(session_id).total_tokens()

    def get_context(
        self,
        session_id: str = "",
        *,
        window_tokens: Optional[int] = None,
        include_summary: bool = True,
    ) -> List[Dict[str, str]]:
        """返回给模型的上下文消息列表。

        组装规则（顺序固定）：

        1. 若存在摘要且 ``include_summary`` → 第一条是 ``system`` 角色的历史摘要；
        2. 摘要覆盖之后的历史按时间顺序追加；
        3. 从最旧开始丢弃，直到估算 Token 不超过 ``window_tokens``（至少保留最近 2 条）。
        """
        state = self.session(session_id)
        budget = int(window_tokens or self.config.window_tokens)
        with self._lock:
            turns = list(state.turns[state.summarized_turns:])
            summary = state.summary

        messages: List[Dict[str, str]] = []
        if include_summary and summary:
            messages.append({
                "role": "system",
                "content": f"【此前对话摘要（压缩自更早的 {state.summarized_turns} 条消息）】{summary}",
            })

        selected: List[Turn] = []
        used = sum(estimate_tokens(m["content"]) for m in messages)
        # 从最新往旧取，保证最近的对话一定在内
        for turn in reversed(turns):
            if selected and used + turn.tokens > budget:
                break
            selected.append(turn)
            used += turn.tokens
        selected.reverse()

        messages.extend(turn.to_message() for turn in selected)
        return messages

    def last_question(self, session_id: str = "") -> str:
        for turn in reversed(self.history(session_id)):
            if turn.kind == "question" or turn.role == "user":
                return turn.content
        return ""

    # ------------------------------------------------------------------ #
    # 摘要压缩
    # ------------------------------------------------------------------ #
    def should_summarize(self, session_id: str = "") -> bool:
        state = self.session(session_id)
        pending = len(state.turns) - state.summarized_turns
        return pending > self.config.summarize_threshold

    def summarize(self, session_id: str = "", *, force: bool = False) -> str:
        """压缩较老的历史，返回摘要文本（空串表示暂不需要压缩）。"""
        with self._lock:
            state = self.session(session_id)
            return self._summarize_locked(state, force=force)

    def _summarize_locked(self, state: SessionState, *, force: bool) -> str:
        keep = max(0, int(self.config.keep_recent_turns))
        pending = len(state.turns) - state.summarized_turns
        if not force and pending <= self.config.summarize_threshold:
            return state.summary
        cutoff = max(len(state.turns) - keep, 0)
        if cutoff <= state.summarized_turns:
            return state.summary

        older = state.turns[state.summarized_turns:cutoff]
        if not older:
            return state.summary

        transcript = "\n".join(
            f"{'用户' if turn.role == 'user' else '助手'}：{turn.content}" for turn in older
        )
        summary, source = self._compress(transcript, state.summary)

        state.summary = truncate_by_tokens(summary, max(self.config.summary_max_chars // 2, 120))
        state.summary_source = source
        state.summarized_turns = cutoff
        state.summarize_calls += 1
        state.updated_at = time.time()
        return state.summary

    def _compress(self, transcript: str, previous_summary: str) -> tuple[str, str]:
        """把历史压成摘要：优先 LLM，不可用时退化到离线抽取式。"""
        if self.llm is not None:
            prompt = (
                "请把下面的多轮对话压缩成不超过 200 字的要点摘要，"
                "保留用户的研究主题、已确认的事实与待办问题，不要编造内容。\n\n"
            )
            if previous_summary:
                prompt += f"【已有摘要】{previous_summary}\n\n"
            prompt += f"【新增对话】\n{transcript}\n\n摘要："
            try:
                output = self.llm.generate(
                    [{"role": "user", "content": prompt}], temperature=0.1, max_tokens=300
                )
                text = (getattr(output, "text", "") or "").strip()
                if text:
                    return text, "llm"
            except Exception:                        # noqa: BLE001 - 摘要失败必须可降级
                pass

        # 离线抽取式：保留更早的摘要 + 每条消息的首句，顺序不变
        parts: List[str] = []
        if previous_summary:
            parts.append(previous_summary.strip())
        for line in transcript.split("\n"):
            line = line.strip()
            if not line:
                continue
            head = line.split("。")[0]
            parts.append(head[:60])
        return "；".join(parts)[: self.config.summary_max_chars], "extractive"

    # ------------------------------------------------------------------ #
    # 便于序列化 / 前端调试
    # ------------------------------------------------------------------ #
    def export(self, session_id: str = "") -> Dict[str, Any]:
        state = self.session(session_id)
        return {
            **state.to_dict(),
            "turns": [turn.to_dict() for turn in state.turns],
            "context": self.get_context(session_id),
        }
