"""模块四 · 健康检查接口（方案 5.4.3「健康检查」）。

前端启动时与运行中都会调 :func:`health_check`，把「设备 / 模型 / Agent /
向量库」四类状态汇总成一张可读的表，避免"界面能打开但实际一问就报错"
的黑盒体验。数据源全部来自后端已提供的探测函数，本模块只做**聚合与判定**。

判定规则（``status`` 字段）：

- ``ok``       —— 关键链路可用：向量库就绪 + 语义 Embedding 真正可用
- ``degraded`` —— 有降级但可运行（语义 Embedding 不可用 → 检索退化为词形匹配；
                 或配置的 LLM 模型未 pull）。**无 GPU 不再算降级** ——
                 纯 CPU 是文档明确支持的运行方式，不是缺陷
- ``error``    —— 向量库缺失等阻断性故障（此时问答必然无依据）

「Ollama 服务活着」与「要用的模型装过」必须分开判断：``/api/embed`` 对未安装的
模型返回 HTTP 404，只看服务可用会把"检索必然失败"误报成 ok（实测踩坑）。

不依赖 Streamlit，可单测。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from src.config import settings
from src.retrieval import (
    device_report,
    known_embedding_dimension,
    model_available_locally,
    ollama_available,
    ollama_model_installed,
    sentence_transformers_available,
    transformers_available,
)


def vectorstore_status(expected_dimension: int = 0) -> Dict[str, Any]:
    """检查 ``data/vectorstore`` 的索引状态（轻量，不加载向量）。

    Args:
        expected_dimension: 当前 Embedding 后端产出的向量维度。>0 时会与索引里
            记录的 ``meta.json.dimension`` 比对 —— 维度不一致意味着"索引能用、
            但查不出结果"，属于必须显式暴露的故障（换模型或降级后最容易踩）。
    """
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

    index_meta: Dict[str, Any] = {}
    meta_file = directory / "meta.json"
    if meta_file.exists():
        try:
            import json

            index_meta = dict(json.loads(meta_file.read_text(encoding="utf-8")))
        except Exception:
            index_meta = {}

    dimension = int(index_meta.get("dimension") or 0)
    compatible: Optional[bool] = None
    if expected_dimension and dimension:
        compatible = expected_dimension == dimension

    files = sorted(p.name for p in directory.glob("*") if p.is_file()) if directory.is_dir() else []
    return {
        "exists": directory.is_dir(),
        "directory": str(directory),
        "documents": len(documents),
        "document_sources": list(documents.keys()),
        "index_files": files,
        "chunks": int(index_meta.get("count") or 0),
        "dimension": dimension,
        "expected_dimension": int(expected_dimension or 0),
        "compatible": compatible,
        "saved_at": index_meta.get("saved_at", ""),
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
    # 关键区分：Ollama「服务活着」不等于「要用的模型装过」。
    # /api/embed 对未安装的模型返回 404，只看服务可用会把"检索必然失败"
    # 误报成 ok（本项目实测踩过：本机只有 qwen2.5，却配置了 bge-large-zh）。
    ollama_model = ollama_model_installed(embedder_model, settings.model.ollama_base_url)
    loaders = transformers_available() or sentence_transformers_available()
    semantic_embedding = (embedder_local and loaders) or ollama_model
    # 当前环境实际会选中的 Embedding 后端，以及它的向量维度（不加载权重，只读 config）
    if semantic_embedding:
        expected_dim = known_embedding_dimension(embedder_model)
    else:
        # 降级时 get_embedder 返回的是 HashEmbedder，默认维度 1024
        expected_dim = 1024

    store = vectorstore_status(expected_dimension=expected_dim)

    if embedder_local and loaders:
        embedder_reason = f"本地已缓存语义模型 {embedder_model}，可直接加载"
    elif ollama_model:
        embedder_reason = f"Ollama 中已安装 {embedder_model}，可用作语义 Embedding"
    elif embedder_local and not loaders:
        embedder_reason = (
            f"本地已缓存 {embedder_model}，但未安装 transformers / sentence-transformers，"
            "本进程无法加载"
        )
    elif ollama:
        embedder_reason = (
            f"Ollama 服务可用，但其中没有模型 {embedder_model}"
            f"（可执行 `ollama pull {embedder_model}`）；检索将退化为离线哈希（词形匹配）"
        )
    else:
        embedder_reason = (
            f"未检测到可用的语义 Embedding 后端（模型 {embedder_model}）；"
            "检索将退化为离线哈希（词形匹配）"
        )

    agent_info: Dict[str, Any] = {}
    if agent is not None and hasattr(agent, "describe"):
        try:
            agent_info = agent.describe()
        except Exception:
            agent_info = {"error": "describe() 调用失败"}

    llm = llm_model or settings.model.llm_model
    llm_ready = ollama_model_installed(llm, settings.model.ollama_base_url) or not ollama

    # 索引维度与当前 Embedding 维度不兼容 → 向量检索查不出结果（必须显式暴露）
    index_mismatch = store.get("compatible") is False
    rebuild_hint = ""
    if index_mismatch:
        rebuild_hint = (
            f"索引维度 {store.get('dimension')} ≠ 当前 Embedding 维度 "
            f"{store.get('expected_dimension')}：向量检索不可用。"
            "请用当前环境重建索引：python scripts/build_index.py --rebuild"
        )
        embedder_reason = f"{embedder_reason}；{rebuild_hint}"

    checks = {
        "device": device,
        "ollama": {
            "available": ollama,
            "base_url": settings.model.ollama_base_url,
            "llm_model": llm,
            "llm_model_installed": ollama_model_installed(llm, settings.model.ollama_base_url),
            "llm_provider": settings.model.llm_provider,
        },
        "embedding": {
            "model": embedder_model,
            "local_cached": embedder_local,
            "loaders_available": loaders,
            "ollama_model_installed": ollama_model,
            "semantic_ready": semantic_embedding,
            "expected_dimension": expected_dim,
            "reason": embedder_reason,
            "note": embedder_reason,
        },
        "index_compatible": not index_mismatch,
        "rebuild_hint": rebuild_hint,
        "vectorstore": store,
        "agent": agent_info,
    }

    # 阻断性故障：向量库为空（问答必然无依据）；索引维度不兼容同样阻断向量检索
    if not store["ready"] or index_mismatch:
        status = "error"
    # 降级可运行：语义 Embedding 缺失（检索退化为词形匹配）/ LLM 模型未 pull
    elif not semantic_embedding or not llm_ready:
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
        f"Ollama：{'可用' if ollama.get('available') else '未启动'}（模型 {ollama.get('llm_model', '?')}"
        f"{'，已安装' if ollama.get('llm_model_installed') else '，未安装'}）",
        f"语义 Embedding：{'可用' if embedding.get('semantic_ready') else '降级'}（{embedding.get('model', '?')}）",
        f"  ↳ {embedding.get('reason', '')}",
        f"向量库：{store.get('documents', 0)} 篇文档 / {'就绪' if store.get('ready') else '缺失'}"
        + (f"（维度 {store.get('dimension')}）" if store.get("dimension") else ""),
    ]
    if data.get("index_compatible") is False:
        lines.append(f"⚠ 索引不兼容：{data.get('rebuild_hint', '')}")
    return "\n".join(lines)
