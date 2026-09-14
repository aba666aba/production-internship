"""全局配置。

所有可调参数集中在此，禁止在业务代码中硬编码模型名与路径。
实际取值优先从环境变量（.env）读取，缺省时使用此处默认值。
"""

from dataclasses import dataclass, field
from pathlib import Path

# ---- 路径 ----
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"
EVAL_DIR = BASE_DIR / "eval"


@dataclass
class ModelConfig:
    """模型配置。默认走 Ollama 本地部署，保障数据不出本地。"""

    llm_model: str = "qwen2.5:7b"
    embedding_model: str = "bge-large-zh"      # 对比选择：bge-large-zh / m3e-base
    reranker_model: str = "bge-reranker-base"  # v2 可选
    ollama_base_url: str = "http://localhost:11434"
    # 降级备用：云端 OpenAI 兼容接口（如阿里云 DashScope）
    use_remote_fallback: bool = False
    remote_base_url: str = ""
    remote_api_key: str = ""

    # 生成参数（对应 5.2.1 实验）
    temperature: float = 0.1
    top_p: float = 0.9
    top_k: int = 40
    max_tokens: int = 2048


@dataclass
class ChunkConfig:
    """分块配置（对应 5.1.2 对比实验）。"""

    strategy: str = "recursive"  # fixed | recursive | semantic
    chunk_size: int = 512        # 对比：256 / 512 / 1024
    chunk_overlap: int = 50


@dataclass
class RetrievalConfig:
    """检索配置（对应 5.1.4 三档对比实验）。"""

    top_k: int = 20              # 初检候选数（重排前）
    top_n: int = 5               # 重排后返回数
    use_bm25: bool = True        # 是否启用 BM25 混合检索
    use_reranker: bool = True    # 是否启用重排序
    rrf_k: int = 60              # RRF 平滑常数
    min_score: float = 0.3       # 低于该分数触发"相关性低"降级提示


@dataclass
class AgentConfig:
    """Agent 决策配置（对应 5.3.1 / 5.3.3）。"""

    max_iterations: int = 5      # ReAct 循环最大迭代次数
    tool_timeout: int = 30       # 单次工具调用超时（秒）
    max_retries: int = 2         # 工具调用失败重试次数
    parallel_tools: bool = True  # 是否允许并行工具调用


@dataclass
class MemoryConfig:
    """对话记忆配置（对应 5.3.4）。"""

    window_tokens: int = 4000    # 滑动窗口上限
    summarize_threshold: int = 8 # 超过该轮次触发摘要压缩
    keep_recent_turns: int = 3   # 摘要后保留的最近原始轮次


@dataclass
class CacheConfig:
    """语义缓存配置（对应 5.2.3）。"""

    enabled: bool = True
    similarity_threshold: float = 0.92
    max_entries: int = 1000


@dataclass
class Settings:
    model: ModelConfig = field(default_factory=ModelConfig)
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)


settings = Settings()
