# 智能科研助理 —— 基于 RAG + Agent 的论文知识库问答系统

> 生产实习课程实践项目 · 3 人小组分工协作 · 当前语料批次：15 篇 CNKI 期刊论文

## 一、项目简介

面向科研文献场景的私有知识库问答系统。以 **Agent 为大脑中枢、RAG 为核心知识工具** 深度融合：

- **检索层** —— 混合检索（向量 + BM25，RRF 融合）+ Reranker 精排，实测 Hit@5 从 93.0% 提升到 **98.3%**、MRR 从 0.731 提升到 **0.890**
- **生成层** —— 带引用溯源（文档名 + 页码）的流式 RAG 问答，含语义缓存与三级降级策略
- **决策层** —— 手写 ReAct 循环（约 200 行核心代码），8 个可调用工具，支持工具路由、并行调用、错误恢复
- **记忆层** —— 会话隔离 + 滑动窗口 Token 控制 + 对话摘要压缩
- **可观测层** —— Thought → Action → Observation 全链路轨迹可视化，Token 消耗与工具成功率统计
- **前端层** —— Streamlit 三栏布局（文档管理 / 对话窗口 / 推理轨迹树）

**核心特性**：全链路本地化部署（Ollama + Qwen2.5），数据不出本地；单次问答边际成本约 0.002 元；硬件门槛 8GB 内存 + 4GB 显存。

## 二、目录结构

```text
code/                              # 本仓库（交付物 1）：能跑起来的全部内容
├── README.md                      # 项目总览（本文件，唯一 README）
├── requirements.txt               # Python 依赖
├── pytest.ini                     # pytest 配置（testpaths = tests）
├── .gitignore / .gitattributes
├── src/                           # 全部源码（模块一~四）
│   ├── config.py                  #   全局配置：模型、检索参数、阈值、数据目录解析
│   ├── models.py                  #   跨模块统一数据结构（Document/Chunk/Citation/RagAnswer…）
│   ├── text_utils.py              #   中英混排分词、归一化、句子切分、Token 估算
│   ├── ingestion/                 #   模块一 · 文档加载与切分
│   │   ├── loaders/base.py        #     PDF 三后端 / Word / TXT·MD + 批量导入（进度、重试）
│   │   ├── ocr.py                 #     图片型 PDF 的 OCR（RapidOCR，纯 CPU）
│   │   └── splitters/strategies.py  #  固定 / 递归 / 语义三种分块策略
│   ├── retrieval/                 #   模块一 · 混合检索与重排序
│   │   ├── embeddings.py          #     Embedding 适配层（四种后端自动降级）
│   │   ├── vector_store.py        #     FAISS / numpy / Chroma 同接口
│   │   ├── indexer.py             #     索引器（批量向量化 + 增量更新）
│   │   ├── bm25.py / rrf.py       #     手写 BM25（倒排表）/ 手写 RRF 融合
│   │   ├── reranker.py            #     交叉编码器 / 启发式重排
│   │   ├── mmr.py                 #     MMR 多样性重排（可选，默认关闭）
│   │   ├── hybrid.py              #     混合检索管道（四档预设）
│   │   └── metrics.py             #     Hit@k / MRR / Recall / Precision / NDCG
│   ├── generation/                #   模块二 · RAG 生成
│   │   ├── prompts/templates.py   #     四段式 Prompt 与上下文动态拼接
│   │   ├── llm_client.py          #     五种生成后端（Ollama / transformers / OpenAI 兼容 / 抽取式 / 失败桩）
│   │   ├── citation.py            #     `[n]` 引用解析、重定位与可疑引用筛查
│   │   ├── cache.py               #     语义缓存（相似度匹配 + LRU + 索引指纹失效）
│   │   ├── logging_utils.py       #     JSONL 请求日志 + 质量自评
│   │   └── rag_chain.py           #     主链路与三级降级、流式事件
│   ├── agent/                     #   模块三 · Agent 决策
│   │   ├── react_loop.py          #     手写 ReAct 核心循环（解析容错 + 四种终止条件）
│   │   ├── router.py              #     工具选择路由（规则表 / 单意图短路）
│   │   ├── executor.py            #     并行调用、超时、重试、替代工具、死循环检测
│   │   └── memory.py              #     会话隔离 / 滑动窗口 / 摘要压缩
│   ├── tools/                     #   模块三 · 工具集（8 个）
│   │   ├── base.py / _corpus.py   #     工具基类与 JSON Schema 校验 / 语料访问层
│   │   ├── kb_search.py           #     知识库检索（answer / context 双模式）
│   │   ├── paper_meta.py          #     论文元信息（标题/作者/年份/DOI/摘要/关键词）
│   │   ├── paper_compare.py       #     论文对比（维度化对照表 + 页码溯源）
│   │   ├── keyword_extract.py     #     关键词提取（离线 tf×词长×位置算法）
│   │   ├── summarizer.py          #     结构化摘要（背景-方法-结果-结论）
│   │   ├── current_time.py        #     当前时间
│   │   ├── calculator.py          #     计算器（ast 白名单求值，支持中文算式）
│   │   └── web_search.py          #     联网搜索（离线自动禁用）
│   ├── observability/             #   模块四 · 可观测性
│   │   ├── tracer.py              #     推理轨迹记录（环形缓冲 + JSONL 持久化）
│   │   ├── metrics.py             #     Token / 延迟 / 工具成功率 / 停止原因聚合
│   │   └── health.py              #     健康检查（设备 / Ollama / Embedding / 向量库 / Agent）
│   └── frontend/                  #   模块四 · Streamlit 前端
│       ├── app.py                 #     三栏编排 + 会话管理 + Agent 装配
│       └── components/            #     chat.py 流式对话 / sidebar.py 文档管理+健康 / trace.py 轨迹树
├── eval/                          # 模块五 · 评测与交付（结果对照见 9.3 节）
│   ├── dataset/                   #   58 条问答对（含人工复核 gold_ids）+ 语料清单
│   ├── scripts/                   #   评测脚本：检索/Embedding/生成/Agent/答案质量/并发/图表
│   ├── results/                   #   评测结果：JSON / Markdown / 人工评分表 / 4 张图表
│   └── bad_cases/                 #   Bad Case 分析报告
├── tests/                         # 476 项测试（unit + e2e）
├── scripts/                       # 运维与验证脚本（一键验证 / 建索引 / 语料指纹 / 模型下载）
├── deploy/                        # Docker 一键部署（Dockerfile / compose / .env.example）
└── data/                          # 语料与运行产物（PDF / 索引 / 缓存均不入库）
    ├── raw/                       #   15 篇 CNKI 论文 + MANIFEST.md（文件名/大小/SHA256）
    ├── vectorstore/               #   索引：index.faiss / chunks.json / documents.json
    ├── processed/                 #   切分中间产物（可重建）
    ├── cache/                     #   语义缓存 + 模型权重缓存
    └── logs/                      #   RAG 请求日志与 Agent 轨迹
```bash

> `data/` 各子目录的入库策略：**语料 PDF 不入库**（第三方版权材料，见 `.gitignore`），
> 入库的只有 `raw/MANIFEST.md`（文件名 + 大小 + SHA256，用于校验语料同一性）；
> 索引、切分产物、缓存、日志都不入库（可由语料重建）。
> 因此 `git clone` 后需要自备语料，再执行
> `python scripts/build_index.py --rebuild` 建立索引。
```

## 三、快速开始

```bash
# 1. 安装依赖（在仓库根目录 code/ 下执行）
pip install -r requirements.txt

# 2. 语料放入 data/raw/（支持 PDF / Word / TXT / Markdown；语料自带与否都可）
#    也可直接用前端上传自己的 PDF，无需这批语料

# 3. 建索引（约 30 秒；无模型时自动降级为离线哈希 Embedding）
python -c "from src.retrieval import build_index; build_index(['data/raw'], strategy='recursive', chunk_size=512, \
            store_directory='data/vectorstore')"

# 4. 可选：确认五类环境状态（设备 / Ollama / Embedding / 向量库 / Agent）
python -c "from src.agent import build_agent; \
from src.observability import health_check; print(health_check(build_agent()))"

# 5. 启动前端三栏界面
streamlit run src/frontend/app.py        # http://localhost:8501

# 6. 命令行体验 Agent
python -c "from src.agent import build_agent; print(build_agent().run('EFFNet 的 mAP50 是多少？').trace_text())"
```bash

### 环境变量（可选，建议放非系统盘）

```powershell
[Environment]::SetEnvironmentVariable("OLLAMA_MODELS", "D:\OllamaModels", "User")
[Environment]::SetEnvironmentVariable("HF_HOME", "D:\HuggingFace", "User")
```

### 生成模型的选择

后端选择顺序为 **Ollama（服务可用时）→ 本地 transformers（权重已缓存）→ 云端（配了 Key）
→ 离线抽取式**，由 `settings.model.llm_provider = "auto"` 统一决策。三种指定方式：

```powershell
# 界面：左栏顶部「生成模型」下拉框（ollama: / local: 前缀区分后端），切换即重建 Agent
# 环境变量（启动前设置，前端与命令行都生效）
$env:LLM_MODEL = "qwen2.5:1.5b"                     # Ollama 模型名
$env:LLM_PROVIDER = "ollama"                        # ollama | local | remote | extractive | noop
$env:LLM_LOCAL_MODEL = "Qwen/Qwen2.5-7B-Instruct"   # transformers 直载用哪个权重
# 脚本参数
python scripts/verify_agent.py --llm ollama --model qwen2.5:1.5b
```text

> 4GB 显存下实测：`qwen2.5:7b` 约 9 token/s（单轮 20~35 秒），`qwen2.5:1.5b` 约 74 token/s
> （单轮 5~10 秒）但中文理解明显更弱。演示求快用 1.5B，求质量用 7B。

### 语义模型获取（首次运行需要，约 2 GB）
代码默认**不联网下载权重**（`allow_download=False`），缺模型时自动降级为离线哈希；
要跑真实语义检索，按下面任一方式取回模型：

```python
# 方式一：让框架按需下载（把 allow_download 打开，权重落到 HF_HOME）
from src.retrieval import get_embedder
embedder = get_embedder("BAAI/bge-large-zh-v1.5", allow_download=True)
print(embedder.is_semantic, embedder.dimension)      # 语义后端为 True，维度 1024

# 方式二：离线取回后放到 data/cache/models/<模型名>/，代码会自动发现本地权重
```

> 权重目录可用环境变量 `HF_HOME` 指定（见上一节），默认落在 `data/cache/models/`。
> 说明：m3e-base 在 HuggingFace 上的权重不完整，需从魔搭社区（ModelScope）取回后
> 按同样方式放进 `data/cache/models/m3e-base/`。

> 选型对比（同语料：`bge-large-zh` vs `m3e-base` vs `bge-small-zh` vs 离线哈希）
> 完整数据见 `eval/results/embedding_comparison.md`（结论同步写入《系统评测报告》3.2 节）：
> 4GB 显存下 m3e-base 编码快 3.5 倍、参数显存只占 1/3，而 Rerank 档 MRR 仅差 0.0044。

### Docker 一键部署

适合不想在本机装 Python 依赖的场景（镜像内已装好全部依赖）：

```bash
cd deploy
cp .env.example .env
docker compose up -d --build        # 首次构建约 7 分钟（主要是装依赖）
# 若容器内还没有模型：进容器拉一次（约 5 GB）
docker compose exec ollama ollama pull qwen2.5:7b
```

打开 <http://localhost:8501>。两个容器都带健康检查，`docker compose ps` 显示 `healthy` 即就绪。

**复用本机已下载的模型**（省 5~6 GB 重复下载，宿主机已有模型时推荐）：

```powershell
$env:SR_OLLAMA_MODELS = "D:\OllamaModels"   # → 容器 /root/.ollama/models
$env:SR_HF_HOME       = "D:\HuggingFace"    # → 容器 /hf-cache（语义 Embedding 与重排）
cd deploy; docker compose up -d --build
```

| 要点 | 说明 |
| --- | --- |
| 目录布局 | `deploy/` 与 `code/` 同级时开箱即用；`deploy/` 位于仓库内部时用 `bash deploy/run.sh`（自动识别两种布局并注入所需变量） |
| 数据卷 | 语料与向量库挂载到容器 `/app/data`，数据不出本机；`SR_DATA_DIR=/app/data` 由 compose 固定 |
| GPU 加速 | 默认容器内为 CPU 推理（较慢）。NVIDIA 环境取消 `docker-compose.yml` 中 `deploy.resources` 一段注释即可启用显卡 |
| 自检 | `docker compose config` 打印展开后的真实路径；`docker compose logs -f app` 看运行日志 |
| 模型目录挂载点 | Ollama 镜像的模型目录是 `/root/.ollama/models`（多挂一层会看不到已有模型） |

## 四、小组角色与模块对应

| 角色 | 姓名 | 代号 | 核心职责 | 主目录 |
| --- | --- | --- | --- | --- |
| 后端开发工程师 | **李俊贤** | `Backend` | RAG 检索层 + 生成层 + 向量数据库 | `src/ingestion`、`src/retrieval`、`src/generation` |
| Agent 开发工程师 | **王子璇** | `Agent Dev` | Agent 决策层 + 工具集 + 记忆管理 | `src/agent`、`src/tools` |
| 前端开发工程师 | **刘丁夺** | `Frontend` | Web 界面 + 可视化 + 系统集成联调 | `src/frontend`、`src/observability` |
| 测试与质量保证 | **李俊贤** | `QA` | 评测集 + 性能评估 + Bad Case 分析 + 文档 | `eval/`、`tests/`、交付文档 |

## 五、任务书模块 × 代码落点

课程方案分五个模块推进，各模块在本仓库的落点与规模如下（对应关系供查阅代码时定位）：

| 模块 | 要求要点 | 代码落点 | 规模 | 验证入口 |
| --- | --- | --- | --- | --- |
| 模块一 · 文档处理与检索 | 多格式加载、分块策略对比、向量化存储、混合检索与重排序 | `src/ingestion/`、`src/retrieval/` | 1,345 + 2,910 行 | `pytest tests/unit/test_ingestion.py tests/unit/test_retrieval.py` |
| 模块二 · RAG 生成 | Prompt 工程、流式输出、引用溯源、缓存与降级、请求日志 | `src/generation/` | 2,749 行 | `pytest tests/unit/test_generation.py tests/unit/test_citation_realign.py` |
| 模块三 · Agent 决策 | 手写 ReAct、8 个工具、路由与错误恢复、记忆管理 | `src/agent/`、`src/tools/` | 2,450 + 2,977 行 | `pytest tests/unit/test_agent.py tests/unit/test_tools.py` |
| 模块四 · 系统集成与前端 | RAG+Agent 融合、可观测性、Streamlit 三栏界面、端到端联调 | `src/frontend/`、`src/observability/`、`src/models.py` | 679 + 474 + 873 行 | `pytest tests/e2e` |
| 模块五 · 评测与交付 | 评测集、性能评估、Bad Case 与迭代优化、部署 | `eval/`、`deploy/` | 评测脚本 3,156 行 | `python scripts/verify_all.py` |

> 另有 `src/text_utils.py`（中英混排分词、归一化、Token 估算）与 `src/config.py`
> （全局配置）作为公共支撑，被上述模块共用。

## 六、已实现的能力

| 层 | 能力 |
| --- | --- |
| 文档加载 | PDF 三后端可切换（pymupdf 最快 / pdfplumber 能提表格 / pypdf 最简）、Word（python-docx，含表格）、TXT/Markdown；批量导入带进度回调与失败重试 |
| **OCR** | 图片型 PDF 补 OCR（RapidOCR，纯 CPU 不占显存）：逐页判断、保留页码、单页失败不影响整体 |
| 分块 | 固定大小 / 递归字符 / 语义切分三策略；双栏按列排序、跨页表格与公式原子保护、页码溯源 |
| 向量化 | 四种 Embedding 后端自动降级（sentence-transformers → transformers → Ollama → 离线哈希） |
| 向量库 | FAISS（默认，精确 `IndexFlatIP`）/ numpy / Chroma 三后端同接口，支持增量更新与持久化 |
| 检索 | 手写 BM25（含倒排表）+ 手写 RRF 融合 + 交叉编码器 / 启发式重排，三档预设可对比 |
| 生成 | 四段式 Prompt、`[n]` 引用溯源、流式输出、语义缓存、三级降级、JSONL 请求日志 |
| **引用质量** | 低相似度与同页重复条目过滤（阈值 `CITATION_MIN_SCORE`）、可疑引用明细贯通到工具 metadata 与前端 |
| 生成后端 | 五种可插拔：Ollama / transformers 直载 / OpenAI 兼容 / 离线抽取式 / 始终失败（用于验证降级） |
| **Agent 决策** | 手写 ReAct 循环（JSON 协议 + 文本格式兜底 + 解析失败自愈）、工具路由（算术/时间类问题推理 Token = 0）、并行工具调用、错误恢复（超时/重试/替代工具/死循环终止） |
| **工具集** | 8 个工具：知识库检索、论文元信息、论文对比、关键词提取、结构化摘要、当前时间、计算器、联网搜索 |
| **记忆管理** | 会话隔离、滑动窗口 Token 裁剪、对话摘要压缩（LLM / 离线抽取式双路径，来源可查） |
| **前端界面** | Streamlit 三栏（文档管理 + 健康状态 / 流式对话 + 引用 / 推理轨迹树 + Token 指标）、会话新建切换清空、文档上传删除与增量·全量重建索引 |
| **可观测层** | `TraceRecorder`（环形缓冲 + JSONL 持久化）、`MetricsCollector`（Token / 延迟 / 工具成功率 / 停止原因）、`health_check`（设备 / Ollama 模型 / Embedding / 向量库维度兼容性 / Agent 工具），不依赖 Streamlit |
| 评测 | Hit@k / MRR / Recall / Precision / NDCG、引用准确性筛查、忠实度粗筛、人工评分表导出 |

## 七、模块接口与用法

### 7.1 模块一 · 文档加载与切分（`src/ingestion/`）

```python
from src.ingestion import discover_files, load_batch, load_file
from src.ingestion.splitters import split_documents

report = load_batch(discover_files(["data/raw"]))     # 批量导入 + 状态追踪
print(report.summary())                                # 成功/失败/跳过/耗时
chunks, stats = split_documents(report.documents, strategy="recursive", chunk_size=512)
```text

- **PDF 三后端对比**：`compare_pdf_backends(path)` 返回三后端在同一文件上的文本量、页数、耗时与中文保真度，用于选优（实测 pymupdf 最快且中文正常，pypdf 在中文 PDF 上会乱码）
- **Word 加载**：`load_docx()` 提取正文段落 + 表格；旧版 `.doc` 明确拒绝并提示另存为 `.docx`
- **OCR**：`ocr_pdf()` 对"每页字符数低于阈值"的页面补 OCR，页码与文本层保持一致

### 7.2 模块一 · 混合检索与重排（`src/retrieval/`）

```python
from src.retrieval import build_index, build_retriever

indexer, stats = build_index(["data/raw"], strategy="recursive", chunk_size=512)
retriever = build_retriever(preset="hybrid_rerank", store_directory="data/vectorstore")
retriever.load("data/vectorstore")
result = retriever.retrieve("EFFNet 的 mAP50 是多少？")
```

检索链路：

```text
query
  ├─ 向量检索 ─┐
  │            ├─ RRF 融合 ─→ Top-20 候选 ─→ Reranker 精排 ─→ Top-5
  └─ BM25 检索 ┘
```text

三档预设（`PRESETS`）：

| 预设名 | 配置 | 用途 |
| --- | --- | --- |
| `vector_only` | `use_bm25=False, use_reranker=False` | ① 对照基线 |
| `hybrid` | `use_bm25=True, use_reranker=False` | ② 验证 BM25 的增量价值 |
| `hybrid_rerank` | 全部开启 | ③ 生产配置 |

实现要点：

- **RRF 而非加权求和**：向量相似度（0~1）与 BM25 分数（0~∞）量纲不同，加权求和必须先归一化并引入超参；RRF 只用排名，从根上回避该问题。融合结果保留各路贡献（`rrf_vector` / `rrf_bm25`），便于归因。
- **增量更新**：`Indexer` 先比对文档正文指纹短路未变化的文档，再按 `chunk_id`（内容稳定哈希）去重；BM25 的 DF 统计按新增文档累加，结果与全量重建完全一致。
- **FAISS 用精确索引**：`IndexFlatIP` 而非 IVF 近似，避免近似误差污染评测结论。
- **降级如实标注**：无语义模型时 `HashEmbedder.is_semantic=False`，只做词形匹配，不冒充语义检索。

### 7.3 模块二 · RAG 生成（`src/generation/`）

```python
from src.generation import build_pipeline

pipeline = build_pipeline(store_directory="data/vectorstore")
answer = pipeline.ask("EFFNet 的 mAP50 是多少？")
print(answer.answer)
for c in answer.citations:
    print(f"  [{c.index}] {c.label()}")        # 文档名 + 页码

# 流式（打字机效果）
for event in pipeline.stream("论文A和论文B的方法有什么区别？"):
    if event.kind == "chunk":
        print(event.text, end="", flush=True)
    elif event.kind == "done":
        print("\n引用：", [c.label() for c in event.answer.citations])
```

三级降级策略：

| 级别 | 触发条件 | 行为 |
| --- | --- | --- |
| 一级 | 检索结果为空 | 改用降级 Prompt，明确告知"未找到相关文档"，要求标注回答未经验证 |
| 二级 | Top-1 分数低于阈值 | 正常生成，附加提示并把检索到的内容展示给用户确认 |
| 三级 | 模型调用失败 | 不抛异常，返回友好说明与重试建议；配置了备用客户端时自动切换重试 |

> "低相关"阈值按检索档位自动推断：重排分约 0~1，而 RRF 融合分上限仅约 0.033，用同一阈值会把混合检索误判为"全部低相关"。

实现要点：

- **引用从答案反向解析**：编号由程序在拼接上下文时生成，模型只在答案里标注 `[n]`；解析时剔除模型编造的编号并提示。
- **缓存随知识库失效**：缓存条目记录索引指纹，知识库变化后旧答案自动失效，避免"新文档已入库但缓存仍答旧内容"。
- **流式与引用分离**：先流式输出正文，引用列表在生成结束后统一返回。

### 7.4 模块三 · Agent 决策（`src/agent/`）

```python
from src.agent import build_agent

agent = build_agent()                                  # 工具 + 模型 + 记忆 + 路由
result = agent.run("对比 Pipe-YOLO 与排水管道量化研究", session_id="user-1")

result.answer           # 最终回答
result.steps            # 轨迹步骤（前端轨迹树用）
result.citations        # 引用（来源 + 页码）
result.stopped_reason   # done | routed | max_iterations | loop_detected | error | empty_question
result.total_tokens     # 累计 Token（路由短路时为 0）
result.trace_text()     # 人类可读的完整轨迹

# 流式：route → thought/action/observation → notice → done
for event in agent.stream("现在几点？顺便提取关键词"):
    ...
```text

ReAct 循环与输出协议：

```jsonc
// 调用单个工具
{"thought": "推理过程", "action": "kb_search", "action_input": {"query": "EFFNet mAP50"}}

// 并行调用多个互不依赖的工具
{"thought": "两个独立子问题", "actions": [
  {"action": "current_time", "action_input": {}},
  {"action": "keyword_extract", "action_input": {"question": "..."}}
]}

// 结束并回答
{"thought": "资料已足够", "final_answer": "…[1]"}
```

解析层三层容错：JSON（含 Markdown 代码块与前后夹带文字）→ 经典文本 `Thought/Action/Action Input` → 纯文本直接当答案；解析失败不中断流程，而是把错误说明作为一次 Observation 回填给模型自我修正。

### 7.5 模块三 · 工具集（`src/tools/`，8 个）

| # | 工具 | 说明 |
| --- | --- | --- |
| 1 | `kb_search` | 封装模块二 RAG；`mode=answer` 返回带 `[n]` 引用的答案，`mode=context` 只返回原文片段（更省 Token） |
| 2 | `paper_meta` | 标题 / 作者 / 年份 / DOI / 摘要 / 关键词 / 页数；带证据行与 `missing` 清单 |
| 3 | `paper_compare` | 两篇论文按维度（研究方法 / 数据集 / 实验结果）输出带页码溯源的对照表 |
| 4 | `keyword_extract` | 离线算法：切段 → 段内 n-gram → 词频×词长×位置×边缘×类型打分 → 重叠去重 |
| 5 | `summarizer` | 背景-方法-结果-结论 四段式结构化摘要 |
| 6 | `current_time` | 系统时间（含星期/时区）；路由实验中"不该走检索"的典型用例 |
| 7 | `calculator` | 四则运算与常用数学函数，`ast` 白名单求值（不用 `eval`），支持中文算式 |
| 8 | `web_search` | DuckDuckGo（可选，需联网）；离线时自动标记不可用并从工具清单消失 |

统一约定：

| 约定 | 说明 |
| --- | --- |
| 参数 schema | JSON Schema 子集（`type`/`properties`/`required`/`enum`/`items`），既可渲染进 Prompt，也可在调用前校验 |
| 严格校验 | 默认拒绝 schema 之外的参数（`strict_parameters=True`），把"模型写了不存在的参数"如实反馈回去 |
| 容错校正 | 别名映射（`input`/`question` → `query`）、字符串数字转类型、裸字符串落到主参数 |
| 上下文注入 | 工具可声明 `context_parameters`（如 `session_id`），由执行器自动补齐 |
| 失败不抛异常 | 参数错误、依赖缺失、超时、内部异常一律转成失败的 `ToolResult`，附带用法提示，让 Agent 有机会自我修正 |
| Observation 上限 | 单条工具输出回填上限 1500 字符（`AgentConfig.observation_max_chars`） |

### 7.6 模块四 · 可观测性（`src/observability/`）

```python
from src.observability import TraceRecorder, MetricsCollector, health_check

recorder = TraceRecorder("data/logs/agent_traces.jsonl")
metrics = MetricsCollector()
result = agent.run("EFFNet 的 mAP50 是多少？")
recorder.record(result)        # 持久化一条轨迹
metrics.collect(result)        # 累积一次指标

print(metrics.report())        # Token / 延迟 / 工具成功率 / 停止原因
print(health_check(agent))     # 五类健康状态，含 status: ok/degraded/error
```python

### 7.7 模块四 · 前端（`src/frontend/`）

| 区域 | 内容 |
| --- | --- |
| 左侧面板 | 文档上传与管理（批量上传、增量/全量重建索引、删除）、系统健康状态 |
| 中央主区域 | 对话窗口（会话切换、流式打字机、Markdown 渲染、引用溯源） |
| 右侧面板 | Agent 推理轨迹树（Thought / Action / Observation）、本次结果指标、累计指标 |

前端直接消费 `ReActAgent.stream()` 事件流（`route` / `thought` / `action` / `observation` / `error` / `done`），因此轨迹树展示的是**真实决策过程**；`done` 事件携带完整 `AgentResult`，用于写轨迹、累积指标与渲染引用。

## 八、配置参数（`src/config.py`，禁止在业务代码里硬编码）

| 分组 | 参数 | 默认值 | 说明 |
| --- | --- | --- | --- |
| 模型 | `EMBEDDING_MODEL` | `BAAI/bge-large-zh-v1.5` | 语义 Embedding 模型（HF 全名） |
| 模型 | `RERANKER_MODEL` | `BAAI/bge-reranker-base` | 交叉编码器重排模型 |
| 模型 | `LLM_MODEL` / `LLM_PROVIDER` | `qwen2.5:7b` / `auto` | 生成模型与后端选择 |
| 生成 | `TEMPERATURE` / `TOP_P` / `TOP_K_GEN` | 0.1 / 0.9 / 40 | 采样参数 |
| 生成 | `MAX_TOKENS` | 2048 | 单次生成长度上限 |
| 检索 | `TOP_K` / `TOP_N` | 20 / 5 | 初检候选数 / 精排后保留数 |
| 检索 | `CHUNK_SIZE` / `CHUNK_OVERLAP` | 512 / 50 | 分块大小与重叠 |
| 检索 | `CITATION_MIN_SCORE` | 0.05 | 引用过滤相似度下限（置 0 关闭） |
| 检索 | `CACHE_THRESHOLD` | 0.72 | 语义缓存命中阈值 |
| Agent | `AgentConfig.max_iterations` | 5 | ReAct 最大轮次 |
| Agent | `AgentConfig.tool_timeout` | 30s | 单次工具调用超时 |
| Agent | `AgentConfig.max_retries` | 2 | 可重试失败的重试次数 |
| Agent | `AgentConfig.max_repeat_calls` | 2 | 同一「工具+参数」重复几次判死循环 |
| Agent | `AgentConfig.fallback_tools` | kb_search→keyword_extract 等 | 失败后的替代工具 |
| Agent | `AgentConfig.enable_routing` / `routing_shortcut_confidence` | True / 0.8 | 路由开关与短路阈值 |
| Agent | `AgentConfig.tool_free_intent_confidence` | 0.85 | 高置信度“无需工具”的意图（如闲聊命中 0.90）将禁止调用工具、直接作答，避免小模型拿上一轮的查询词去检索 |
| 记忆 | `MemoryConfig.window_tokens` | 4000 | 记忆滑动窗口 |
| 记忆 | `MemoryConfig.summarize_threshold` / `keep_recent_turns` | 8 / 3 | 摘要压缩触发与保留 |

## 九、自检与调试

源码自带多个不依赖外部服务的自检入口，用于交付前确认链路与排障。

### 9.1 环境与链路自检

```python
from src.agent import build_agent
from src.observability import health_check

# 五类状态一次看全，每项给出 ok / degraded / error 与可读的修复指引
print(health_check(build_agent()))
```

覆盖范围：运行设备（CPU/GPU 与显存）、Ollama 服务与模型清单、Embedding 后端是否
语义可用、向量库维度是否与当前 Embedding 一致、Agent 工具是否齐备。
**维度不一致会被直接指出**，而不是等到检索时算出错误结果。

```python
# 同一问题跑各档预设，直接比较排名与分数构成（含 rrf_vector / rrf_bm25 分路贡献）
from src.retrieval import build_retriever

for preset in ("vector_only", "hybrid", "hybrid_rerank", "hybrid_rerank_mmr"):
    retriever = build_retriever(preset=preset, store_directory="data/vectorstore")
    retriever.load("data/vectorstore")
    hits = retriever.retrieve("问题")
    print(preset, [f"{hit.chunk.chunk_id[:8]} {hit.score:.4f}" for hit in hits])
```text

```python
# 同一份 PDF 跑三种后端，比较文本量 / 页数 / 耗时 / 中文保真度，用于选后端
from src.ingestion.loaders.base import compare_pdf_backends

print(compare_pdf_backends("data/raw/某篇论文.pdf"))
```

### 9.2 增量索引与重建

```python
from src.retrieval import build_index

# 增量：内容未变的文档按正文指纹短路跳过，重复运行不会重复建索引
indexer, stats = build_index(["data/raw"], store_directory="data/vectorstore")
print(stats.summary())

# 更换 Embedding 模型（维度变化）后必须全量重建
indexer, stats = build_index(["data/raw"], store_directory="data/vectorstore",
                             incremental=False)
```bash

> 维度变了还沿用旧索引，查询向量与索引维度不一致，向量检索会直接报错或静默算错；
> 这条在代码里有专门的守卫与回归测试（维度守卫、`chunk_id` 稳定哈希）。

### 9.3 测试与自检入口

```bash
python -m pytest tests              # 单元 + 端到端测试（476 项，离线、不需要模型与网络）
python scripts/verify_backend.py    # 模块一 + 二：加载→分块→检索→重排→生成→引用
python scripts/verify_agent.py      # 模块三：ReAct / 8 工具 / 路由 / 错误恢复 / 记忆
python scripts/verify_citation_quality.py   # 引用溯源质量
python scripts/verify_backend_gpu.py        # 真实语义模型 + GPU 上的后端验证
python scripts/verify_docker.py             # 部署一致性（加 --run 做真实构建 + 健康检查）
python scripts/verify_all.py                # 以上一键跑完（24 项）
```

实测结论：`pytest tests` **476 项通过 / 0 失败**、`verify_all.py` **24 项全部通过**，
检索 Hit@5 0.9828、MRR 0.8920，Agent 工具选择准确率 94.12%。

### 9.4 评测结果与口径

`eval/` 是模块五的成果部分：`dataset/`（评测集）、`results/`（结果）、`bad_cases/`（分析报告）。

| 结果文件 | 对应实验 | 报告章节 |
| --- | --- | --- |
| `eval/results/retrieval_comparison.json` / `.md` | 检索三档 + 分块策略对比 | 3.0 检索质量、3.1 分块策略 |
| `eval/results/embedding_comparison.json` / `.md` | 四后端 Embedding 选型 | 3.2 Embedding 选型 |
| `eval/results/agent_evaluation.json` / `.md` | Agent 工具选择与推理轮次 | 4 Agent 决策层 |
| `eval/results/concurrency_evaluation.json` / `.md` | 会话隔离 + 并行加速比 | 5 端到端性能 |
| `eval/results/answer_quality_judge_7b.json` | 真实模型答案质量（LLM 裁判，58 条） | 6.1 答案质量 |
| `eval/results/answer_quality_{t01,t07,p05}.json`、`param_*.json` | 生成参数对比（4 组） | 6.3 生成参数影响 |
| `eval/results/manual_scoring_*.csv`、`人工评分清单.md` | 人工评分原始表（58 条 × 三维） | 6.4 人工评分 |
| `eval/results/mmr_comparison.json` | MMR 多样性重排增删对照 | 6.5 优化尝试 |
| `eval/results/gold_review.jsonl` / `.md` | 金标准块人工复核过程 | 3.0 金标准可信度 |
| `eval/results/gpu_verification.json` | GPU 后端验证 | 环境与性能 |
| `eval/results/chart_*.png` | 报告插图（4 张） | 报告正文引用 |
| `eval/bad_cases/分析报告.md` | Bad Case 四类归因 | 7 Bad Case 分析 |

**评测口径**（决定这些数字怎么读）：

- **金标准**：58 条问答对的 `gold_ids` 由人工逐条复核（每题候选块含随机对照，
  用于识别"标星块是否真的相关"），平均 3.53 块/题。
- **精确索引**：评测全程用 `IndexFlatIP` 精确检索而非近似索引，避免近似误差污染结论；
  各档共用同一 Embedding 实例，避免重复加载带来的抖动。
- **答案质量双轨**：LLM 裁判（同模型打分，用于横向比较配置）与人工评分
  （58 条 × 正确性 / 完整性 / 引用准确性）分开呈现，结论不一致处在报告中如实标注。
- **降级如实标注**：无语义模型 / 无重排模型 / 无本地大模型时自动降级，
  降级状态与对应指标在报告中显式标注，不冒充真实能力。

## 十、实测能力数据（当前语料：15 篇 CNKI 期刊论文）

| 项 | 结果 |
| --- | --- |
| 解析成功率 | **15/15 全部成功**，中文文件名无问题 |
| 文本提取 | 382,858 字符 → 895 个文本块（recursive/512） |
| 解析速度 | PyMuPDF 最快 |
| 中文保真度 | pymupdf / pdfplumber 正常；pypdf 在中文 PDF 上输出乱码，不作为默认后端 |
| OCR 价值 | 图片型 PDF 不 OCR 时内容完全缺失；OCR 后可检索到 `stride`、`Pooling`、`filter` 等术语 |
| GPU 加速 | 编码 **14.4×**（422 段/s vs CPU 29 段/s） |
| 检索质量（15 篇 / 895 块 / 58 问答对，金标准人工复核） | Hit@5 **0.8448 → 0.9310 → 0.9828**；MRR 0.5902 → 0.7368 → **0.8920**；Recall@5 0.4885 → 0.6299 → **0.9684**（语义 Embedding + 交叉编码器） |
| Embedding 选型对比 | `bge-large-zh` / `m3e-base`（魔搭社区）/ `bge-small-zh` / hash 同语料对比：bge-large 的 Rerank 档 MRR 0.8920 / Recall@5 0.9684 最高；m3e 编码快 3.1×、参数显存 1/3 |
| 分段策略对比 | 3 策略 × 3 档：块数 2128 / 931 / 483（256/512/1024） |
| Agent 工具选择准确率 | **94.12%（32/34）**，平均推理轮次 2.00 |
| 并行工具调用加速比 | **1.99×**（串行 1604 ms → 并行 806 ms） |
| 端到端延迟（Agent 路径，脚本化 LLM） | 均值 21.2 s ｜ 中位数 22.3 s ｜ P90 40.7 s |
| Docker | 真机构建通过，容器 HEALTHCHECK 达 healthy |

## 十一、离线可运行的原因

重型依赖（sentence-transformers、chromadb、pymupdf、pdfplumber、rapidocr）全部惰性导入，缺失时自动降级：

- 无语义模型 → 离线哈希 Embedding（`is_semantic=False`，只做词形匹配）
- Ollama 服务在、但 Embedding 模型没 pull → 同样降级为离线哈希，并把修复指引显示到前端「系统状态」面板
- 索引维度与当前 Embedding 维度不一致 → 报出可读错误并提示按 `incremental=False` 全量重建
- 无交叉编码器 → 启发式 `LexicalReranker`
- 无本地大模型 → `ExtractiveGenerator`（严格只用给定资料、如实标注引用，作为对照基线）
- 无 OCR 依赖 → 跳过图片型页面并在备注中说明

这些降级在指标与报告中均被显式标注。

## 十二、提交规范

| 前缀 | 含义 |
| --- | --- |
| `feat:` | 新增功能 |
| `fix:` | 修复缺陷 |
| `docs:` | 仅文档变更 |
| `refactor:` | 重构（不改变外部行为） |
| `chore:` | 构建、依赖、配置等杂项 |
| `test:` | 测试相关 |

```bash
git add .
git commit -m "feat(retrieval): 实现 RRF 融合算法"
git push
```bash

## 十三、仓库信息

- 远程仓库：<https://gitee.com/aba666aba/production-internship.git>
- 默认分支：`master`
- 跟踪范围：`src/` + `eval/` + `tests/` + `scripts/` + `deploy/` + `README.md` + `requirements.txt`
  + `pytest.ini` + `.gitignore` / `.gitattributes`
- 忽略规则：[`.gitignore`](.gitignore) —— 以下内容**不入库**（可重建，或不宜进公开仓库）：
  语料 PDF（第三方版权材料）、向量索引与切分产物、模型权重缓存、语义缓存与运行日志；
  语料清单 `data/raw/MANIFEST.md`（文件名 + 大小 + SHA256）**入库**，用于校验语料同一性
```
