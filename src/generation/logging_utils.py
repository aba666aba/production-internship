"""模块二 5.2.4 · 日志与可观测性（生成侧）。

对应方案要求：

- 记录每次 RAG 请求的完整日志：用户问题、检索到的 Top-k 文档、生成回答、
  响应耗时、Token 消耗
- 实现简单的检索质量自评：记录每次检索的 Top-1 置信度分数分布

存储为 JSONL（每行一条 JSON），便于前端直接读取、也便于用 pandas 做统计。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from src.models import Citation, GenerationMetrics, RagAnswer, RetrievalResult
from src.text_utils import best_effort_call, best_effort_write


@dataclass
class RequestLog:
    """单次 RAG 请求的完整记录。"""

    request_id: str
    question: str
    answer: str
    session_id: str = ""
    citations: List[Dict[str, Any]] = field(default_factory=list)
    retrieved: List[Dict[str, Any]] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    degraded: bool = False
    notices: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    timestamp: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RequestLog":
        known = {f for f in cls.__dataclass_fields__}          # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})

    @property
    def top_score(self) -> float:
        return float(self.metrics.get("top_score") or 0.0)

    @property
    def total_tokens(self) -> int:
        return int(self.metrics.get("total_tokens") or 0)


def make_request_id(question: str) -> str:
    import hashlib

    raw = f"{question}{time.time()}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


class RequestLogger:
    """请求日志记录器（JSONL 追加写）。"""

    def __init__(self, path: str | Path = "data/logs/rag_requests.jsonl",
                 *, enabled: bool = True, max_records: int = 200) -> None:
        self.path = Path(path)
        self.enabled = enabled
        self.max_records = max(1, int(max_records))
        #: 内存中的最近若干条日志 —— 文件不可写时仍然可用（评测与前端读的是内存列表）
        self._memory: List[RequestLog] = []
        if self.enabled:
            best_effort_call(
                lambda: self.path.parent.mkdir(parents=True, exist_ok=True),
                label="请求日志目录",
            )

    def log_answer(
        self,
        answer: RagAnswer,
        *,
        session_id: str = "",
        request_id: Optional[str] = None,
    ) -> RequestLog:
        """记录一次完整问答。"""
        retrieval = answer.retrieval
        record = RequestLog(
            request_id=request_id or make_request_id(answer.question),
            question=answer.question,
            answer=answer.answer,
            session_id=session_id,
            citations=[c.to_dict() for c in answer.citations],
            retrieved=[
                {
                    "rank": hit.rank,
                    "score": round(hit.score, 6),
                    "origin": hit.origin,
                    "source": hit.chunk.source,
                    "page": hit.chunk.page,
                    "chunk_id": hit.chunk.chunk_id,
                    "preview": hit.chunk.text[:120].replace("\n", " "),
                }
                for hit in (retrieval.hits if retrieval else [])
            ],
            metrics=answer.metrics.to_dict(),
            degraded=answer.degraded,
            notices=list(answer.notices),
        )
        self.append(record)
        return record

    def append(self, record: RequestLog) -> None:
        """写一条日志：按 FIFO 记入内存，并**尽力**追加到文件。

        文件写不进去（只读挂载 / 磁盘满 / 权限不足）时只警告一次并继续 ——
        实测：容器把 data 挂成 :ro 时，这里抛出的 OSError 会冒泡把整个
        `kb_search` 检索链路打挂，而"写不进日志"不该让问答失败。
        """
        if not self.enabled:
            return
        self._memory.append(record)
        if self.max_records and len(self._memory) > self.max_records:
            self._memory = self._memory[-self.max_records:]
        best_effort_write(self.path, record.to_json() + "\n", mode="a", label="请求日志")

    def read_all(self, *, limit: Optional[int] = None) -> List[RequestLog]:
        """读取日志：文件里的 + **仅存在于内存**的（文件不可写时也能读到最近记录）。"""
        records: List[RequestLog] = []
        if self.path.exists():
            try:
                with self.path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            records.append(RequestLog.from_dict(json.loads(line)))
                        except Exception:
                            continue
            except OSError:
                records = []
        seen = {record.request_id for record in records}
        for record in self._memory:
            if record.request_id not in seen:      # 文件写不进去时才补
                records.append(record)
        return records[-limit:] if limit else records

    def clear(self) -> None:
        self._memory.clear()
        if self.path.exists():
            try:
                self.path.unlink()
            except OSError:
                pass


# --------------------------------------------------------------------------- #
# 检索质量自评
# --------------------------------------------------------------------------- #
@dataclass
class QualityReport:
    """检索质量自评报告（对应"记录 Top-1 置信度分数分布"）。"""

    requests: int = 0
    empty_retrieval: int = 0
    degraded: int = 0
    cache_hits: int = 0
    top_score_mean: float = 0.0
    top_score_median: float = 0.0
    top_score_p10: float = 0.0
    top_score_p90: float = 0.0
    avg_latency_ms: float = 0.0
    avg_total_tokens: float = 0.0
    total_tokens: int = 0
    low_confidence_ratio: float = 0.0
    histogram: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"请求 {self.requests} 次：空检索 {self.empty_retrieval} 次，"
            f"降级 {self.degraded} 次，缓存命中 {self.cache_hits} 次\n"
            f"Top-1 分数：均值 {self.top_score_mean:.4f} / 中位数 {self.top_score_median:.4f} "
            f"/ P10 {self.top_score_p10:.4f} / P90 {self.top_score_p90:.4f}\n"
            f"低置信度（Top-1 低于阈值）占比：{self.low_confidence_ratio:.1%}\n"
            f"平均延迟 {self.avg_latency_ms:.0f} ms，平均 Token {self.avg_total_tokens:.0f}，"
            f"累计 Token {self.total_tokens}"
        )


def summarize_logs(
    records: Sequence[RequestLog],
    *,
    low_confidence_threshold: float = 0.3,
    bins: int = 10,
) -> QualityReport:
    """把请求日志汇总为质量报告。"""
    report = QualityReport(requests=len(records))
    if not records:
        return report

    top_scores = [r.top_score for r in records if r.retrieved]
    latencies = [float(r.metrics.get("total_ms") or 0.0) for r in records]
    tokens = [r.total_tokens for r in records]

    report.empty_retrieval = sum(1 for r in records if not r.retrieved)
    report.degraded = sum(1 for r in records if r.degraded)
    report.cache_hits = sum(1 for r in records if r.metrics.get("cached"))
    report.total_tokens = int(sum(tokens))
    report.avg_latency_ms = mean(latencies) if latencies else 0.0
    report.avg_total_tokens = mean(tokens) if tokens else 0.0

    if top_scores:
        array = np.asarray(top_scores, dtype="float32")
        report.top_score_mean = float(array.mean())
        report.top_score_median = float(np.median(array))
        report.top_score_p10 = float(np.percentile(array, 10))
        report.top_score_p90 = float(np.percentile(array, 90))
        report.low_confidence_ratio = float(
            (array < low_confidence_threshold).sum() / len(array)
        )

        counts, edges = np.histogram(array, bins=bins)
        report.histogram = [
            {
                "range": f"{edges[i]:.2f}~{edges[i + 1]:.2f}",
                "count": int(counts[i]),
            }
            for i in range(len(counts))
        ]
    return report


def export_report(report: QualityReport, path: str | Path) -> None:
    """把质量报告写入 JSON（供前端与评测报告引用）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
