"""模块四 · 健康检查接口（方案 5.4.3「健康检查」）。

前端启动时与运行中都会调 :func:`health_check`，把「设备 / 模型 / Agent /
向量库」四类状态汇总成一张可读的表，避免"界面能打开但实际一问就报错"
的黑盒体验。数据源全部来自后端已提供的探测函数，本模块只做**聚合与判定**。

判定规则（``status`` 字段）：

- ``ok``       —— 关键链路可用（至少能离线跑通检索/工具）
- ``degraded`` —— 有降级但可运行（例如无 GPU、无语义模型、Ollama 未启动）
- ``error``    —— 向量库缺失等阻断性故障（此时问答必然失败）

不依赖 Streamlit，可单测。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from src.config import settings
from src.retrieval import (
    device_report,
    model_available_locally,
    ollama_available,
)


def vectorstore_status() -> Dict[str, Any]:
    """检查 ``data/vectorstore`` 的索引状态（轻量，不加载向量）。"""
    directory = Path(settings.vector_store_dir)
    manifest = directory / "documents.json"
    documents: Dict[str, str] = {}
    if manifest.exists():
        try:
            import json

            payload = json.loads(manifest.read_text(encoding="utf-8"))
            documents = dict(payload.get("documents") or {})
        except Exception:
            documents = {}

    files = sorted(p.name for p in directory.glob("*") if p.is_file()) if directory.is_dir() else []
    return {
        "exists": directory.is_dir(),
        "directory": str(directory),
        "documents": len(documents),
        "document_sources": list(documents.keys()),
        "index_files": files,
        "ready": directory.is_dir() and bool(files),
    }


def health_check(agent: Optional[Any] = None, *, llm_model: str = "") -> Dict[str, Any]:
    """汇总系统健康状态。

    Args:
        agent: 可选的 ``ReActAgent`` 实例（前端会传入，拿工具/记忆自检信息）。
        llm_model: LLM 模型名（缺省取全局配置）。
    """
    device = device_report()
    ollama = ollama_available(base_url=settings.model.ollama_base_url)

    embedder_model = settings.model.embedding_model
    embedder_local = model_available_locally(embedder_model)
    semantic_embedding = embedder_local or ollama

    store = vectorstore_status()

    agent_info: Dict[str, Any] = {}
    if agent is not None and hasattr(agent, "describe"):
        try:
            agent_info = agent.describe()
        except Exception:
            agent_info = {"error": "describe() 调用失败"}

    llm = llm_model or settings.model.llm_model

    checks = {
        "device": device,
        "ollama": {
            "available": ollama,
            "base_url": settings.model.ollama_base_url,
            "llm_model": llm,
            "llm_provider": settings.model.llm_provider,
        },
        "embedding": {
            "model": embedder_model,
            "local_cached": embedder_local,
            "semantic_ready": semantic_embedding,
            "note": "已缓存语义模型" if embedder_local
            else ("Ollama 可用（可做语义 Embedding）" if ollama
                  else "未检测到语义模型，检索将退化为离线哈希（词形匹配）"),
        },
        "vectorstore": store,
        "agent": agent_info,
    }

    # 阻断性故障：向量库为空（问答必然无依据）
    if not store["ready"]:
        status = "error"
    # 降级可运行：无 GPU / 无语义模型 / Ollama 未启动
    elif device.get("gpu") is None or not semantic_embedding or not ollama:
        status = "degraded"
    else:
        status = "ok"

    checks["status"] = status
    return checks


def health_summary_text(health: Optional[Dict[str, Any]] = None) -> str:
    """把 health_check 结果渲染成一段可读文本（CLI / 日志用）。"""
    data = health or health_check()
    status = data.get("status", "unknown")
    device = data.get("device", {})
    ollama = data.get("ollama", {})
    embedding = data.get("embedding", {})
    store = data.get("vectorstore", {})

    lines = [
        f"健康状态：{status}",
        f"设备：{device.get('device', '?')}"
        + (f"（GPU: {device['gpu']} / {device.get('vram_gb')}GB）" if device.get("gpu") else "（无 GPU）"),
        f"Ollama：{'可用' if ollama.get('available') else '未启动'}（模型 {ollama.get('llm_model', '?')}）",
        f"语义 Embedding：{'可用' if embedding.get('semantic_ready') else '降级'}（{embedding.get('model', '?')}）",
        f"向量库：{store.get('documents', 0)} 篇文档 / {'就绪' if store.get('ready') else '缺失'}",
    ]
    return "\n".join(lines)
