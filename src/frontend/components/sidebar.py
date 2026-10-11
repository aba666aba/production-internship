"""模块四 · 左侧面板组件（文档管理 + 系统状态）。

- :func:`render_documents` —— 文档上传 / 已索引列表 / 删除 / 重建索引
- :func:`render_health`   —— 健康检查（设备 / 模型 / Agent / 向量库）

索引构建复用后端 :func:`src.retrieval.build_index`，Embedding 后端用
``st.cache_resource`` 缓存，避免每次重建都重新加载语义模型。
"""

from __future__ import annotations

import shutil
import urllib.error
import urllib.request
import json as _json
from pathlib import Path
from typing import Any, Optional

import streamlit as st

from src.config import settings
from src.observability import health_check, vectorstore_status

# 支持上传的文档扩展名
_ALLOWED_TYPES = ["pdf", "docx", "txt", "md"]

#: 文档列表滚动区高度（px）。只在这个局部用固定高度，避免整栏变滚动容器。
DOC_LIST_HEIGHT = 260

#: 模型选择器的取值前缀：`ollama:` 走本地 Ollama 服务，`local:` 走 transformers 直载。
OLLAMA_PREFIX = "ollama:"
LOCAL_PREFIX = "local:"
#: 选择器里"自动"这一项的取值（沿用 settings 的 auto 逻辑）
AUTO_CHOICE = "auto"


@st.cache_resource
def cached_embedder(model: str = ""):
    """缓存的 Embedding 后端（含自动降级），跨 rerun 复用。"""
    from src.retrieval import get_embedder

    return get_embedder(model or settings.model.embedding_model)


# --------------------------------------------------------------------------- #
# 生成模型列表（供侧边栏模型选择器使用）
# --------------------------------------------------------------------------- #
def _ollama_models(base_url: str, timeout: float = 2.0) -> list[str]:
    """列出本机 Ollama 已安装的模型；服务未启动或超时则返回空列表。

    为什么要单独探测：`auto` 只看"服务是否可用 + 配置里的那个模型在不在"，
    界面上无法知道还有哪些模型可选。这里直接问 Ollama 的 `/api/tags`，
    超时取得很短（2 秒）—— 服务没起时不能让界面卡住。
    """
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=timeout) as response:
            payload = _json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return []
    names = [
        str(item.get("name", "")).strip()
        for item in (payload.get("models") or [])
        if isinstance(item, dict)
    ]
    return sorted(name for name in names if name)


def _local_models() -> list[str]:
    """本机已缓存的 transformers 生成模型（取不到就退回配置里的默认值）。"""
    from src.retrieval.embeddings import model_available_locally

    candidates = [settings.model.local_model]
    # 常见的同族权重：用户手动下过 7B 也能在这里出现
    for extra in ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"):
        if extra not in candidates:
            candidates.append(extra)
    available = []
    for name in candidates:
        try:
            if model_available_locally(name):
                available.append(name)
        except Exception:                          # noqa: BLE001 - 探测失败不应影响界面
            continue
    return available or [settings.model.local_model]


@st.cache_resource
def cached_llm_choices(ollama_base_url: str) -> tuple[str, ...]:
    """模型选择器的候选项。缓存起来 —— 每次 rerun 都探测会让界面变卡。"""
    choices: list[str] = []
    # 1) Ollama 在用/或已配置的那个模型排最前（默认就是它，符合预期）
    preferred = settings.model.llm_model
    ollama = _ollama_models(ollama_base_url)
    if preferred and preferred not in ollama:
        ollama = [preferred, *ollama]
    choices.extend(f"{OLLAMA_PREFIX}{name}" for name in ollama)
    # 2) 本地 transformers 权重
    choices.extend(f"{LOCAL_PREFIX}{name}" for name in _local_models())
    # 3) 兜底：只有离线抽取式可用时也得有得选
    if not choices:
        choices.append(f"{LOCAL_PREFIX}{settings.model.local_model}")
    return tuple(choices)


def default_llm_choice(choices: tuple[str, ...]) -> str:
    """选择器默认项：优先 Ollama 的服务清单，其次本地缓存，最后取第一项。"""
    if f"{OLLAMA_PREFIX}{settings.model.llm_model}" in choices:
        return f"{OLLAMA_PREFIX}{settings.model.llm_model}"
    for choice in choices:
        if choice.startswith(OLLAMA_PREFIX):
            return choice
    return choices[0] if choices else AUTO_CHOICE


def split_llm_choice(choice: str) -> dict[str, str]:
    """把选择器的取值拆成 ``build_llm_client`` 能用的参数。

    - `ollama:qwen2.5:7b`  → provider=ollama, model=qwen2.5:7b
    - `local:Qwen/Qwen2.5-1.5B-Instruct` → provider=local, local_model=...
    - `auto` → 交给 settings 的自动选择逻辑
    """
    if choice.startswith(OLLAMA_PREFIX):
        return {"provider": "ollama", "model": choice[len(OLLAMA_PREFIX):]}
    if choice.startswith(LOCAL_PREFIX):
        return {"provider": "local", "local_model": choice[len(LOCAL_PREFIX):]}
    return {"provider": "auto"}


def render_model_selector() -> dict[str, str]:
    """侧边栏「生成模型」选择器，返回给 `build_llm_client` 的参数。

    切换模型时清掉 Agent 缓存并 rerun —— Agent 与它持有的 LLM 客户端是一体的，
    不重建的话界面选了也没用（这也是"改了没反应"最常见的坑）。
    """
    choices = cached_llm_choices(settings.model.ollama_base_url)
    default = default_llm_choice(choices)

    st.subheader("🧠 生成模型")
    selected = st.selectbox(
        "生成模型",
        options=list(choices),
        index=list(choices).index(default) if default in choices else 0,
        key="llm_choice",
        label_visibility="collapsed",
        help=(
            "Ollama 走本地模型服务（推荐，质量更好）；local: 前缀是 transformers 直载权重"
            "（无需服务，但首次加载较慢）。切换后会自动重建 Agent。"
        ),
    )

    params = split_llm_choice(selected)
    if params.get("provider") == "local":
        st.caption("⚠️ transformers 直载：首次推理需加载权重，等待较久")
    elif params.get("provider") == "ollama":
        st.caption(f"Ollama 服务：`{settings.model.ollama_base_url}`")
    return params



def _raw_dir() -> Path:
    from src.config import RAW_DIR

    return Path(RAW_DIR)


def _incremental_rebuild() -> Optional[Any]:
    """增量建索引（只处理新增/变化的文档）。"""
    from src.retrieval import build_index

    raw = _raw_dir()
    if not raw.exists() or not any(raw.iterdir()):
        return None
    embedder = cached_embedder()
    _, stats = build_index(
        [raw],
        embedder=embedder,
        strategy=settings.chunk.strategy,
        chunk_size=settings.chunk.chunk_size,
        store_backend=settings.vector_store_backend,
        store_directory=settings.vector_store_dir,
        incremental=True,
    )
    return stats


def _full_rebuild() -> Optional[Any]:
    """全量重建索引（清空向量库后重新入库，用于删除文档后的清理）。"""
    from src.retrieval import Indexer

    raw = _raw_dir()
    if not raw.exists() or not any(raw.iterdir()):
        # 没有语料：清空向量库即可
        store = Path(settings.vector_store_dir)
        if store.exists():
            shutil.rmtree(store)
        store.mkdir(parents=True, exist_ok=True)
        return None
    embedder = cached_embedder()
    indexer = Indexer(
        embedder=embedder,
        strategy=settings.chunk.strategy,
        chunk_size=settings.chunk.chunk_size,
        store_directory=settings.vector_store_dir,
    )
    indexer.reset()
    return indexer.index_paths([raw])


def render_documents() -> None:
    """渲染文档管理面板。"""
    st.subheader("📚 文档管理")

    raw = _raw_dir()
    status = vectorstore_status()

    # ---- 上传 ----
    uploaded = st.file_uploader(
        "上传文档（PDF / Word / TXT / Markdown）",
        type=_ALLOWED_TYPES,
        accept_multiple_files=True,
        key="doc_uploader",
    )
    if uploaded:
        raw.mkdir(parents=True, exist_ok=True)
        saved = 0
        for file in uploaded:
            target = raw / file.name
            target.write_bytes(file.getbuffer())
            saved += 1
        with st.spinner(f"已保存 {saved} 个文件，正在增量建索引…"):
            stats = _incremental_rebuild()
        if stats is not None:
            st.success(stats.summary())
        else:
            st.success(f"已保存 {saved} 个文件（语料目录为空，未建索引）")
        st.rerun()

    # ---- 文档列表 + 删除 ----
    sources = status.get("document_sources", [])
    st.markdown(f"**已索引文档**（{status.get('documents', 0)} 篇）")
    if sources:
        # 列表放在固定高度的容器里：15 篇文档不会把页面撑长，滚这里即可。
        # 注意只在**栏内**用容器（不要包住整栏），否则会破坏列布局。
        with st.container(height=DOC_LIST_HEIGHT):
            for index, source in enumerate(sources):
                name = Path(source).name or source
                col_name, col_del = st.columns([5, 1])
                col_name.write(name)
                if col_del.button("🗑", key=f"del_doc_{index}", help=f"删除 {name}"):
                    path = Path(source)
                    if path.exists():
                        path.unlink()
                    with st.spinner("已删除，正在重建索引…"):
                        _full_rebuild()
                    st.warning(f"已删除 {name} 并重建索引")
                    st.rerun()
    else:
        st.caption("（暂无已索引文档，请上传语料后建索引）")

    # ---- 索引操作 ----
    st.markdown("---")
    col_inc, col_full = st.columns(2)
    if col_inc.button("🔄 增量建索引", use_container_width=True):
        with st.spinner("增量建索引中…"):
            stats = _incremental_rebuild()
        st.success(stats.summary() if stats else "语料目录为空")
        st.rerun()
    if col_full.button("🧹 全量重建", use_container_width=True, help="清空向量库后重建"):
        with st.spinner("全量重建中（耗时较长）…"):
            stats = _full_rebuild()
        st.success(stats.summary() if stats else "已清空向量库")
        st.rerun()


def render_health(agent: Optional[Any] = None) -> None:
    """渲染系统健康状态面板。"""
    st.subheader("🩺 系统状态")
    with st.spinner("探测中…"):
        health = health_check(agent)
    status = health.get("status", "unknown")
    status_icon = {"ok": "✅", "degraded": "🟡", "error": "❌"}.get(status, "❓")
    st.markdown(f"{status_icon} **总体状态**：`{status}`")

    device = health.get("device", {})
    gpu = device.get("gpu")
    device_line = f"设备：`{device.get('device', '?')}`"
    if gpu:
        device_line += f"（GPU: {gpu} / {device.get('vram_gb')} GB）"
    else:
        device_line += "（无 GPU）"
    st.caption(device_line)

    ollama = health.get("ollama", {})
    llm_installed = ollama.get("llm_model_installed")
    st.caption(
        f"Ollama：{'✅ 可用' if ollama.get('available') else '❌ 未启动'}"
        f"（模型 `{ollama.get('llm_model', '?')}`"
        f"{'，已安装' if llm_installed else '，⚠️ 未安装'}；"
        f"后端 `{ollama.get('llm_provider', 'auto')}`）"
    )

    embedding = health.get("embedding", {})
    semantic_ok = bool(embedding.get("semantic_ready"))
    st.caption(
        f"语义 Embedding：{'✅ 可用' if semantic_ok else '🟡 降级为离线哈希'}"
        f"（`{embedding.get('model', '?')}`）"
    )
    # 降级原因必须显式展示：否则「界面能打开、检索其实不可用」仍是黑盒
    reason = embedding.get("reason") or embedding.get("note") or ""
    if reason and not semantic_ok:
        st.warning(f"　↳ {reason}")

    store = health.get("vectorstore", {})
    dim_note = ""
    if store.get("dimension"):
        dim_note = f"（{store['dimension']} 维 / {store.get('chunks', 0)} 块）"
    st.caption(f"向量库：`{store.get('documents', 0)}` 篇文档{dim_note} / "
               f"{'就绪' if store.get('ready') else '缺失'}")
    if health.get("index_compatible") is False:
        st.error(f"　↳ 索引与当前 Embedding 维度不兼容：{health.get('rebuild_hint', '')}")

    agent_info = health.get("agent", {})
    if agent_info:
        st.caption(
            f"Agent 工具：{len(agent_info.get('tools_available') or agent_info.get('tools') or [])} 个可用"
            f"（LLM：{agent_info.get('llm', '?')}）"
        )
