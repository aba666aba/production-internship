"""全局配置。

所有可调参数集中在此，实际取值优先从环境变量（``.env``）读取，缺省时使用默认值。

本模块同时提供各层配置对象的**转换函数**，避免参数散落在多个类里：
- ``RetrievalConfig.to_dict()``  / ``RetrievalConfig.from_settings()``
- ``RagConfig.to_dict()``        / ``RagConfig.from_settings()``

用法::

    from src.config import settings
    from src.retrieval import RetrievalConfig

    config = settings.retrieval_config()      # 已按 settings 填充
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict

# ---- 路径 ----
BASE_DIR = Path(__file__).resolve().parent.parent

#: 数据目录的环境变量名。**容器与正式部署应显式设置它** —— 容器里布局是固定的
#: （`/app` + `/app/data` 挂载），显式指定既准确又能表达意图，不必依赖"猜目录"。
DATA_DIR_ENV = "SR_DATA_DIR"


def _resolve_data_dir() -> Path:
    """数据目录：**环境变量优先，其次按布局探测**。

    优先级：

    1. ``SR_DATA_DIR``（或 ``DSH_DATA_DIR``）环境变量 —— 部署时显式指定，最可靠；
       容器里应设为 ``/app/data``（Dockerfile 已建好该目录，compose 再把 volume 挂上去）。
    2. 仓库内的 ``<仓库>/data``（本地开发的常见情形，索引就在仓库里）。
    3. 包内其他历史候选位置（``<包根>/data``、交付子目录下的 ``data``）。

    探测阶段**按"像不像数据目录"打分**，而不是只判目录是否存在。实测踩坑：本机残留过
    一个空的 ``<包根>/data/``，只判存在会把它选中，于是仓库里真实的 895 块索引被整片
    忽略 —— 界面显示"向量库：0 篇文档 / 缺失"，而索引其实好好的。
    打分：含 ``vectorstore`` 得 3 分、含 ``raw`` 得 2 分、目录内有任何文件得 1 分。
    """
    import os

    for name in (DATA_DIR_ENV, "DSH_DATA_DIR"):
        raw = os.environ.get(name)
        if raw and raw.strip():
            return Path(raw.strip()).expanduser()

    candidates = (
        BASE_DIR / "data",                    # 仓库内（本地开发布局）
        BASE_DIR.parent / "data",             # 与仓库同级
        BASE_DIR.parent.parent / "data",      # 仓库在交付子目录内 → 包根上移
        BASE_DIR.parent / "新建文件夹" / "data",
    )

    def score(path: Path) -> int:
        if not path.is_dir():
            return -1
        points = 0
        if (path / "vectorstore").is_dir():
            points += 3
        if (path / "raw").is_dir():
            points += 2
        try:
            if any(path.iterdir()):
                points += 1
        except OSError:
            pass
        return points

    best = max(candidates, key=score)
    if score(best) > 0:
        return best
    # 所有候选都为空（首次运行、还没放语料）：退回**仓库内**的 data/，让后续
    # 建索引/上传语料都落在仓库里 —— 而不是落到某个历史遗留的空目录去。
    return BASE_DIR / "data"


DATA_DIR = _resolve_data_dir()
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"
CACHE_DIR = DATA_DIR / "cache"
LOG_DIR = DATA_DIR / "logs"
#: 评测目录：提交包里 eval/ 在仓库同级；旧布局下在仓库内
_parallel_eval = BASE_DIR.parent / "eval"
EVAL_DIR = _parallel_eval if _parallel_eval.is_dir() else BASE_DIR / "eval"


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    try:
        return int(raw) if raw is not None else default
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    try:
        return float(raw) if raw is not None else default
    except ValueError:
        return default


@dataclass
class ModelConfig:
    """模型配置。默认走 Ollama 本地部署，保障数据不出本地。"""

    llm_model: str = "qwen2.5:7b"
    # Embedding 模型：**用 HuggingFace 仓库全名**（BAAI/bge-large-zh-v1.5），不要写
    # Ollama 的短名（bge-large-zh）。原因：本机这类模型是从 HF 缓存加载的，缓存目录名
    # 是 `models--BAAI--bge-large-zh-v1.5`，只有全名才能被 model_available_locally() 命中。
    # 写短名会导致"本地明明有模型却判定为没有 → 去问 Ollama → 也没有 → 静默降级为
    # 离线哈希"，实测踩过这个坑（回归测试见 tests/unit/test_index_embedder_consistency.py）。
    # 若确实要用 Ollama 提供的 Embedding，把它改成 Ollama 里已 pull 的模型名即可。
    embedding_model: str = "BAAI/bge-large-zh-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    ollama_base_url: str = "http://localhost:11434"
    # 生成后端选择（对应 build_llm_client 的 provider 参数）：
    # auto | ollama | local | remote | extractive | noop
    llm_provider: str = "auto"
    # provider=local 时 transformers 直接加载的模型：HF 模型名或**本地目录**
    # （无 GPU 或离线环境可指向已下载的权重目录，环境变量 LLM_LOCAL_MODEL 亦可覆盖）
    local_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    # 降级备用：云端 OpenAI 兼容接口（如阿里云 DashScope）
    # ⚠️ 开启后问题与检索到的文献片段会离开本机，涉密文档请保持关闭
    use_remote_fallback: bool = False
    remote_base_url: str = ""
    remote_api_key: str = ""
    remote_model: str = "qwen-plus"

    # 生成参数（对应 5.2.1 对比实验）
    temperature: float = 0.1
    top_p: float = 0.9
    top_k: int = 40
    max_tokens: int = 2048

    @classmethod
    def from_env(cls) -> "ModelConfig":
        defaults = cls()
        return cls(
            llm_model=_env("LLM_MODEL", defaults.llm_model),
            embedding_model=_env("EMBEDDING_MODEL", defaults.embedding_model),
            reranker_model=_env("RERANKER_MODEL", defaults.reranker_model),
            ollama_base_url=_env("OLLAMA_BASE_URL", defaults.ollama_base_url),
            llm_provider=_env("LLM_PROVIDER", defaults.llm_provider),
            local_model=_env("LLM_LOCAL_MODEL", defaults.local_model),
            use_remote_fallback=_env_bool("USE_REMOTE_FALLBACK", False),
            remote_base_url=_env("REMOTE_BASE_URL", ""),
            remote_api_key=_env("REMOTE_API_KEY", ""),
            remote_model=_env("REMOTE_MODEL", defaults.remote_model),
            temperature=_env_float("TEMPERATURE", defaults.temperature),
            top_p=_env_float("TOP_P", defaults.top_p),
            top_k=_env_int("TOP_K_GEN", defaults.top_k),
            max_tokens=_env_int("MAX_TOKENS", defaults.max_tokens),
        )


@dataclass
class ChunkConfig:
    """分块配置（对应 5.1.2 对比实验）。"""

    strategy: str = "recursive"  # fixed | recursive | semantic
    chunk_size: int = 512        # 对比：256 / 512 / 1024
    chunk_overlap: int = 50      # 旧名 chunk_overlap（保留兼容）
    overlap: int = 50            # 与 chunk_overlap 同义，供切分器直接使用
    semantic_split_uses_embedder: bool = False

    @classmethod
    def from_env(cls) -> "ChunkConfig":
        defaults = cls()
        size = _env_int("CHUNK_SIZE", defaults.chunk_size)
        overlap = _env_int("CHUNK_OVERLAP", defaults.chunk_overlap)
        return cls(
            strategy=_env("CHUNK_STRATEGY", defaults.strategy),
            chunk_size=size,
            chunk_overlap=overlap,
            overlap=overlap,
            semantic_split_uses_embedder=_env_bool("SEMANTIC_SPLIT_EMBEDDER", False),
        )


@dataclass
class RetrievalConfig:
    """检索配置（对应 5.1.4 三档对比实验）。"""

    top_k: int = 20              # 初检候选数（重排前）
    top_n: int = 5               # 重排后返回数
    use_bm25: bool = True        # 是否启用 BM25 混合检索
    use_reranker: bool = True    # 是否启用重排序
    rrf_k: int = 60              # RRF 平滑常数
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_weight: float = 1.0
    vector_weight: float = 1.0
    min_score: float = 0.0       # 低于该分数直接丢弃（0 表示不过滤）
    preset: str = "hybrid_rerank"

    @classmethod
    def from_env(cls) -> "RetrievalConfig":
        defaults = cls()
        return cls(
            top_k=_env_int("TOP_K", defaults.top_k),
            top_n=_env_int("TOP_N", defaults.top_n),
            use_bm25=_env_bool("USE_BM25", defaults.use_bm25),
            use_reranker=_env_bool("USE_RERANKER", defaults.use_reranker),
            rrf_k=_env_int("RRF_K", defaults.rrf_k),
            bm25_weight=_env_float("BM25_WEIGHT", defaults.bm25_weight),
            vector_weight=_env_float("VECTOR_WEIGHT", defaults.vector_weight),
            min_score=_env_float("MIN_SCORE", defaults.min_score),
            preset=_env("RETRIEVAL_PRESET", defaults.preset),
        )


@dataclass
class AgentConfig:
    """Agent 决策配置（对应 5.3.1 / 5.3.3）。

    这里同时是 ReAct 循环、工具路由与执行器的**唯一参数来源**，
    避免阈值散落在各模块里（8.1 节「参数集中管理」）。
    """

    max_iterations: int = 5      # ReAct 循环最大迭代次数
    tool_timeout: int = 30       # 单次工具调用超时（秒）
    max_retries: int = 2         # 工具调用失败重试次数
    parallel_tools: bool = True  # 是否允许并行工具调用
    max_parallel: int = 3        # 单轮最多并行执行的工具数
    temperature: float = 0.1     # Agent 推理温度（要确定性，不宜高）
    max_tokens: int = 1024       # 单次推理的最大生成长度
    # 死循环防护：同一「工具名 + 参数」重复出现达到该次数即强制终止
    max_repeat_calls: int = 2
    # 单个问题的工具调用**总次数**上限（含不同参数的多次检索）。
    # 为什么需要：小模型在"检索结果不对口"时会不断换关键词重试（实测：
    # 问"局限性"这类宽泛问题时 query 从「局限性」→「局限性综述」→ 再重复），
    # 即使每次参数不同，重复调用防护也拦不住。达到上限即强制收尾作答。
    max_tool_calls: int = 6
    scratchpad_max_chars: int = 6000   # 拼进 Prompt 的历史步骤上限
    observation_max_chars: int = 1500  # 单条 Observation 回填上限
    force_final_on_max_iterations: bool = True   # 达上限时再要一次最终答案
    enable_routing: bool = True         # 是否启用工具选择路由
    routing_shortcut_confidence: float = 0.8     # 达到该置信度才允许跳过推理
    #: 高置信度"不需要工具"的意图（如闲聊命中 0.90）——达到该阈值时禁止调用任何工具，
    #: 直接作答。为什么需要：这类意图不参与路由短路，是否检索原先由模型自行决定，
    #: 小模型会拿**上一轮的查询词**去检索（实测："你好"被答成"神经网络主要有…"）。
    tool_free_intent_confidence: float = 0.85
    fallback_tools: Dict[str, str] = field(default_factory=lambda: {
        # 工具失败时的替代工具（5.3.3「异常时切换替代工具」）
        "kb_search": "keyword_extract",
        "web_search": "kb_search",
        "paper_meta": "kb_search",
        "paper_compare": "kb_search",
        "summarizer": "kb_search",
    })

    @classmethod
    def from_env(cls) -> "AgentConfig":
        defaults = cls()
        return cls(
            max_iterations=_env_int("AGENT_MAX_ITERATIONS", defaults.max_iterations),
            tool_timeout=_env_int("AGENT_TOOL_TIMEOUT", defaults.tool_timeout),
            max_retries=_env_int("AGENT_MAX_RETRIES", defaults.max_retries),
            parallel_tools=_env_bool("AGENT_PARALLEL_TOOLS", defaults.parallel_tools),
            max_parallel=_env_int("AGENT_MAX_PARALLEL", defaults.max_parallel),
            temperature=_env_float("AGENT_TEMPERATURE", defaults.temperature),
            max_tokens=_env_int("AGENT_MAX_TOKENS", defaults.max_tokens),
            max_repeat_calls=_env_int("AGENT_MAX_REPEAT_CALLS", defaults.max_repeat_calls),
            max_tool_calls=_env_int("AGENT_MAX_TOOL_CALLS", defaults.max_tool_calls),
            scratchpad_max_chars=_env_int("AGENT_SCRATCHPAD_CHARS", defaults.scratchpad_max_chars),
            observation_max_chars=_env_int("AGENT_OBSERVATION_CHARS", defaults.observation_max_chars),
            force_final_on_max_iterations=_env_bool(
                "AGENT_FORCE_FINAL", defaults.force_final_on_max_iterations
            ),
            enable_routing=_env_bool("AGENT_ENABLE_ROUTING", defaults.enable_routing),
            tool_free_intent_confidence=_env_float(
                "AGENT_TOOL_FREE_CONFIDENCE", defaults.tool_free_intent_confidence
            ),
            routing_shortcut_confidence=_env_float(
                "AGENT_ROUTING_CONFIDENCE", defaults.routing_shortcut_confidence
            ),
        )


@dataclass
class MemoryConfig:
    """对话记忆配置（对应 5.3.4）。"""

    window_tokens: int = 4000    # 滑动窗口上限
    summarize_threshold: int = 8 # 超过该轮次触发摘要压缩
    keep_recent_turns: int = 3   # 摘要后保留的最近原始轮次
    max_turns: int = 50          # 单会话最多保留的轮次（防止内存无限增长）
    summary_max_chars: int = 800 # 单会话摘要文本上限

    @classmethod
    def from_env(cls) -> "MemoryConfig":
        defaults = cls()
        return cls(
            window_tokens=_env_int("MEMORY_WINDOW_TOKENS", defaults.window_tokens),
            summarize_threshold=_env_int("MEMORY_SUMMARIZE_THRESHOLD", defaults.summarize_threshold),
            keep_recent_turns=_env_int("MEMORY_KEEP_RECENT_TURNS", defaults.keep_recent_turns),
            max_turns=_env_int("MEMORY_MAX_TURNS", defaults.max_turns),
            summary_max_chars=_env_int("MEMORY_SUMMARY_MAX_CHARS", defaults.summary_max_chars),
        )


@dataclass
class CacheConfig:
    """语义缓存配置（对应 5.2.3）。"""

    enabled: bool = True
    similarity_threshold: float = 0.92
    max_entries: int = 1000
    ttl_seconds: float = 0.0     # 0 表示不过期
    path: Path = CACHE_DIR / "semantic_cache.json"


@dataclass
class RagConfigGlobal:
    """RAG 生成层配置（与 ``src.generation.RagConfig`` 字段一致）。"""

    max_context_tokens: int = 3000
    max_chunks: int = 5
    context_order: str = "relevance"
    validate_citations: bool = True
    retry_with_fallback: bool = True
    citation_min_score: float = 0.05     # 引用列表展示下限（0 表示不过滤）


@dataclass
class Settings:
    model: ModelConfig = field(default_factory=ModelConfig)
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    rag: RagConfigGlobal = field(default_factory=RagConfigGlobal)
    vector_store_backend: str = "auto"     # auto | faiss | numpy | chroma
    vector_store_dir: Path = VECTORSTORE_DIR
    log_path: Path = LOG_DIR / "rag_requests.jsonl"
    log_enabled: bool = True

    # ------------------------------------------------------------------ #
    # 转换：供各层直接使用，避免参数定义重复
    # ------------------------------------------------------------------ #
    def retrieval_config(self) -> Any:
        """构造 ``src.retrieval.RetrievalConfig``。"""
        from src.retrieval.hybrid import RetrievalConfig as RuntimeRetrievalConfig

        return RuntimeRetrievalConfig(
            top_k=self.retrieval.top_k,
            top_n=self.retrieval.top_n,
            use_bm25=self.retrieval.use_bm25,
            use_reranker=self.retrieval.use_reranker,
            rrf_k=self.retrieval.rrf_k,
            bm25_k1=self.retrieval.bm25_k1,
            bm25_b=self.retrieval.bm25_b,
            bm25_weight=self.retrieval.bm25_weight,
            vector_weight=self.retrieval.vector_weight,
            min_score=self.retrieval.min_score,
        )

    def rag_config(self) -> Any:
        """构造 ``src.generation.RagConfig``。"""
        from src.generation.rag_chain import RagConfig as RuntimeRagConfig

        return RuntimeRagConfig(
            max_context_tokens=self.rag.max_context_tokens,
            max_chunks=self.rag.max_chunks,
            context_order=self.rag.context_order,
            temperature=self.model.temperature,
            max_tokens=self.model.max_tokens,
            use_cache=self.cache.enabled,
            cache_threshold=self.cache.similarity_threshold,
            validate_citations=self.rag.validate_citations,
            retry_with_fallback=self.rag.retry_with_fallback,
            citation_min_score=self.rag.citation_min_score,
        )

    def to_dict(self) -> Dict[str, Any]:
        """导出全部配置（供前端"配置参数说明"面板与实验记录使用）。"""
        from dataclasses import asdict

        payload = asdict(self)
        payload["vector_store_dir"] = str(self.vector_store_dir)
        payload["log_path"] = str(self.log_path)
        payload["cache"]["path"] = str(self.cache.path)
        return payload


def load_settings() -> Settings:
    """从环境变量装载配置（缺省值来自各 dataclass 默认值）。"""
    defaults = Settings()
    return Settings(
        model=ModelConfig.from_env(),
        chunk=ChunkConfig.from_env(),
        retrieval=RetrievalConfig.from_env(),
        agent=defaults.agent,
        memory=defaults.memory,
        cache=CacheConfig(
            enabled=_env_bool("CACHE_ENABLED", defaults.cache.enabled),
            similarity_threshold=_env_float("CACHE_THRESHOLD",
                                            defaults.cache.similarity_threshold),
            max_entries=_env_int("CACHE_MAX_ENTRIES", defaults.cache.max_entries),
            ttl_seconds=_env_float("CACHE_TTL", defaults.cache.ttl_seconds),
            path=Path(_env("CACHE_PATH", str(defaults.cache.path))),
        ),
        rag=RagConfigGlobal(
            max_context_tokens=_env_int("MAX_CONTEXT_TOKENS",
                                        defaults.rag.max_context_tokens),
            max_chunks=_env_int("MAX_CONTEXT_CHUNKS", defaults.rag.max_chunks),
            context_order=_env("CONTEXT_ORDER", defaults.rag.context_order),
            citation_min_score=_env_float("CITATION_MIN_SCORE",
                                          defaults.rag.citation_min_score),
        ),
        vector_store_backend=_env("VECTOR_STORE_BACKEND", defaults.vector_store_backend),
        vector_store_dir=Path(_env("VECTOR_STORE_DIR", str(defaults.vector_store_dir))),
        log_path=Path(_env("LOG_PATH", str(defaults.log_path))),
        log_enabled=_env_bool("LOG_ENABLED", True),
    )


settings = load_settings()
