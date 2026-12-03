# 智能科研助理

[![CI](https://github.com/aba666aba/production-internship/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/aba666aba/production-internship/actions/workflows/ci.yml)

> 基于 RAG + Agent 的论文知识库问答系统 —— 面向科研文献场景的私有化部署方案

## 一、产品概述

智能科研助理是一套面向科研文献的**私有知识库问答系统**。它以 Agent 为决策中枢、以 RAG 为知识检索工具，将文档解析、混合检索、重排序、可溯源生成、工具调用与轨迹可视化整合为一条完整链路。

系统面向三类典型场景：

| 场景 | 用户诉求 | 系统能力 |
| --- | --- | --- |
| 文献速读 | 快速定位一篇论文的核心指标与结论 | 元信息提取、结构化摘要、关键词抽取 |
| 跨文献比对 | 比较多篇论文在方法、数据、指标上的差异 | 论文对比工具，按维度生成对照表并标注页码 |
| 知识问答 | 就自有语料库提问并需要出处 | 混合检索 + 重排序 + 引用溯源（文档名 + 页码） |

**核心特征**

- **私有部署**：全链路本地运行（Ollama + Qwen2.5 + 本地 Embedding），语料与提问不离开本机
- **可溯源**：所有回答的引用编号由程序在拼接上下文时生成，并做反向校验，模型无法伪造出处
- **可观测**：Thought → Action → Observation 全链路轨迹实时可视化，附带 Token 消耗与工具成功率
- **可降级**：任一重型依赖缺失时自动降级并在界面显式标注，不静默失败、不冒充能力
- **可插拔**：Embedding 四种后端、向量库三种后端、生成五种后端均为同接口实现，按配置切换

## 二、能力清单

| 层 | 能力 |
| --- | --- |
| 文档加载 | PDF 三后端可切换（PyMuPDF / pdfplumber / pypdf）、Word（python-docx，含表格）、TXT / Markdown；批量导入带进度回调与失败重试 |
| OCR | 图片型 PDF 自动补 OCR（RapidOCR，纯 CPU）：逐页判定、保留页码、单页失败不影响整体 |
| 分块 | 固定长度 / 递归字符 / 语义切分三种策略；双栏按列排序、跨页表格与公式原子保护 |
| 向量化 | 四种 Embedding 后端自动降级（sentence-transformers → transformers → Ollama → 离线哈希） |
| 向量库 | FAISS（默认，精确 `IndexFlatIP`）/ numpy / Chroma 三后端同接口，支持增量更新与持久化 |
| 检索 | 手写 BM25（含倒排表）+ 手写 RRF 融合 + 交叉编码器精排；四档预设可对比 |
| 生成 | 四段式 Prompt、`[n]` 引用溯源、流式输出、语义缓存、三级降级、JSONL 请求日志 |
| 引用质量 | 低相似度与同页重复条目过滤；可疑引用明细贯通至工具 metadata 与前端 |
| 生成后端 | 五种可插拔：Ollama / transformers 直载 / OpenAI 兼容 / 离线抽取式 / 失败桩（用于验证降级） |
| Agent 决策 | 手写 ReAct 循环（JSON 协议 + 文本格式兜底 + 解析失败自愈）、工具路由（算术与时间类问题推理 Token 为 0）、并行工具调用、错误恢复（超时 / 重试 / 替代工具 / 死循环终止） |
| 工具集 | 8 个工具：知识库检索、论文元信息、论文对比、关键词提取、结构化摘要、当前时间、计算器、联网搜索 |
| 记忆管理 | 会话隔离、滑动窗口 Token 裁剪、对话摘要压缩（LLM / 离线抽取式双路径） |
| 前端界面 | Streamlit 三栏布局（文档管理 + 健康状态 / 流式对话 + 引用 / 推理轨迹树 + 指标）；会话新建切换清空；文档上传删除与增量·全量重建索引；一键停止系统 |
| 可观测层 | `TraceRecorder`（环形缓冲 + JSONL 持久化）、`MetricsCollector`（Token / 延迟 / 工具成功率 / 停止原因）、`health_check`（设备 / 模型 / Embedding / 向量库维度兼容性 / Agent 工具），不依赖 Streamlit |
| 评测 | Hit@k / MRR / Recall / Precision / NDCG、引用准确性筛查、忠实度粗筛、人工评分表导出 |

## 三、系统架构

### 3.1 处理链路

```text
                     ┌──────────────────────────────────────────────┐
   用户提问 ─────────▶│  Agent 决策层（ReAct 循环 + 工具路由 + 记忆）  │
                     └───────────────┬──────────────────────────────┘
                                     │ 选择工具 / 直接作答
              ┌──────────────────────┼──────────────────────┐
              ▼                      ▼                      ▼
      ┌───────────────┐    ┌─────────────────┐    ┌───────────────┐
      │ 知识检索工具   │    │ 论文分析工具     │    │ 通用工具       │
      │ kb_search     │    │ paper_meta      │    │ 计算器 / 时间  │
      │ （RAG 主链路） │    │ paper_compare   │    │ 联网搜索       │
      │               │    │ summarizer      │    │ 关键词提取     │
      └───────┬───────┘    └─────────────────┘    └───────────────┘
              ▼
      ┌───────────────────────────────────────────────────────────┐
      │ RAG 链路                                                   │
      │ 查询 ──┬─▶ 向量检索 ─┐                                    │
      │        │             ├─▶ RRF 融合 ─▶ Top-20 ─▶ 精排 ─▶ Top-5│
      │        └─▶ BM25 检索 ┘                                    │
      │                          ▼                                │
      │              四段式 Prompt ─▶ 流式生成 ─▶ 引用解析与校验    │
      └───────────────────────────────────────────────────────────┘
                                     │
                                     ▼
                          回答 + 引用（文档名 + 页码）
```

### 3.2 证据溯源机制

回答中的引用不是模型自由生成，而是由程序控制的两段式流程：

1. **上下文编号**：拼接检索片段时，程序为每个片段分配固定编号 `[n]`
2. **反向校验**：解析模型输出中的 `[n]`，剔除越界编号；再比对引用片段与答案文本的重叠度，低重叠者标为可疑引用并提示用户核对

该机制使「引用哪个文档、第几页」始终可验证。58 条评测问答共产生 181 条引用，其中可疑引用 109 条、越界编号 20 条，均在结果中显式记录（见《系统评测报告》）。

## 四、项目结构

```text
code/                              # 代码仓库：可运行的全部内容
├── README.md                      # 产品说明（本文件）
├── requirements.txt               # Python 依赖
├── pytest.ini                     # pytest 配置
├── .gitignore / .gitattributes
├── src/                           # 全部源码
│   ├── config.py                  #   全局配置：模型、检索参数、阈值、数据目录解析
│   ├── models.py                  #   跨模块统一数据结构（Document / Chunk / Citation / RagAnswer…）
│   ├── text_utils.py              #   中英混排分词、归一化、句子切分、Token 估算
│   ├── ingestion/                 #   文档加载与切分
│   │   ├── loaders/base.py        #     PDF 三后端 / Word / TXT·MD + 批量导入
│   │   ├── ocr.py                 #     图片型 PDF 的 OCR（RapidOCR，纯 CPU）
│   │   └── splitters/strategies.py  #  固定 / 递归 / 语义三种分块策略
│   ├── retrieval/                 #   混合检索与重排序
│   │   ├── embeddings.py          #     Embedding 适配层（四种后端自动降级）
│   │   ├── vector_store.py        #     FAISS / numpy / Chroma 同接口
│   │   ├── indexer.py             #     索引器（批量向量化 + 增量更新）
│   │   ├── bm25.py / rrf.py       #     手写 BM25（倒排表）/ 手写 RRF 融合
│   │   ├── reranker.py            #     交叉编码器 / 启发式重排
│   │   ├── mmr.py                 #     MMR 多样性重排
│   │   ├── hybrid.py              #     混合检索管道（四档预设）
│   │   └── metrics.py             #     Hit@k / MRR / Recall / Precision / NDCG
│   ├── generation/                #   RAG 生成
│   │   ├── prompts/templates.py   #     四段式 Prompt 与上下文动态拼接
│   │   ├── llm_client.py          #     五种生成后端
│   │   ├── citation.py            #     `[n]` 引用解析、重定位与可疑引用筛查
│   │   ├── cache.py               #     语义缓存（相似度匹配 + LRU + 索引指纹失效）
│   │   ├── logging_utils.py       #     JSONL 请求日志与质量自评
│   │   └── rag_chain.py           #     主链路与三级降级、流式事件
│   ├── agent/                     #   Agent 决策
│   │   ├── react_loop.py          #     手写 ReAct 核心循环
│   │   ├── router.py              #     工具选择路由（规则表 / 单意图短路）
│   │   ├── executor.py            #     并行调用、超时、重试、替代工具、死循环检测
│   │   └── memory.py              #     会话隔离 / 滑动窗口 / 摘要压缩
│   ├── tools/                     #   工具集（8 个）
│   │   ├── base.py / _corpus.py   #     工具基类与 JSON Schema 校验 / 语料访问层
│   │   ├── kb_search.py           #     知识库检索（answer / context 双模式）
│   │   ├── paper_meta.py          #     论文元信息（标题 / 作者 / 年份 / DOI / 摘要 / 关键词）
│   │   ├── paper_compare.py       #     论文对比（维度化对照表 + 页码溯源）
│   │   ├── keyword_extract.py     #     关键词提取（离线 tf × 词长 × 位置）
│   │   ├── summarizer.py          #     结构化摘要（背景 - 方法 - 结果 - 结论）
│   │   ├── current_time.py        #     当前时间
│   │   ├── calculator.py          #     计算器（ast 白名单求值，支持中文算式）
│   │   └── web_search.py          #     联网搜索（离线自动禁用）
│   ├── observability/             #   可观测性
│   │   ├── tracer.py              #     推理轨迹记录（环形缓冲 + JSONL 持久化）
│   │   ├── metrics.py             #     Token / 延迟 / 工具成功率 / 停止原因聚合
│   │   └── health.py              #     健康检查（设备 / 模型 / Embedding / 向量库 / Agent）
│   └── frontend/                  #   Streamlit 前端
│       ├── app.py                 #     三栏编排 + 会话管理 + Agent 装配
│       └── components/            #     chat.py / sidebar.py / trace.py / shutdown.py
├── eval/                          # 评测数据与结果
│   ├── dataset/                   #   58 条问答对（含人工复核 gold_ids）+ 论文清单
│   ├── results/                   #   评测结果：JSON / Markdown / 人工评分表 / 4 张图表
│   └── bad_cases/                 #   Bad Case 分析报告
├── tests/                         # 490 项测试（unit + e2e）
├── scripts/                       # 运维与验证脚本
├── deploy/                        # Docker 部署（Dockerfile / compose / .env.example）
└── data/                          # 语料与运行产物（不入库）
    ├── raw/                       #   语料 + MANIFEST.md（文件名 / 大小 / SHA256）
    ├── vectorstore/               #   索引：index.faiss / chunks.json / documents.json
    ├── cache/                     #   语义缓存 + 模型权重缓存
    └── logs/                      #   请求日志与 Agent 轨迹
```

### 4.1 代码规模

| 模块 | 文件 | 非空行 | 目录 |
| --- | --- | --- | --- |
| 文档加载与切分 | 6 | 1,345 | `src/ingestion/` |
| 混合检索与重排 | 10 | 2,910 | `src/retrieval/` |
| RAG 生成 | 8 | 2,749 | `src/generation/` |
| Agent 决策 | 5 | 2,529 | `src/agent/` |
| 工具集 | 11 | 2,977 | `src/tools/` |
| 前端 | 7 | 1,161 | `src/frontend/` |
| 可观测性 | 4 | 474 | `src/observability/` |
| 公共支撑 | 3 | 888 | `src/models.py`、`src/config.py`、`src/text_utils.py` |
| 子包初始化 | 8 | 511 | 各级 `__init__.py` |
| **源码合计** | **55** | **15,064** | `src/` |
| 测试 | 23 | 5,157 | `tests/` |
| 验证脚本 | 12 | 3,411 | `scripts/` |

统计口径为**非空行**（不含空行与纯注释行）。

### 4.2 数据目录解析

系统不依赖固定路径，按下述优先级定位数据目录，因此仓库可以放在任意盘符、任意层级：

1. 环境变量 `SR_DATA_DIR` / `DSH_DATA_DIR`
2. 按目录特征自动探测：含 `vectorstore/` 得 3 分、含 `raw/` 得 2 分、非空得 1 分，取最高分目录

同一机制覆盖 Docker 部署（容器内由 `SR_DATA_DIR=/app/data` 固定）与本地部署。

## 五、部署与运行

### 5.1 环境要求

| 项 | 最低配置 | 推荐配置 |
| --- | --- | --- |
| 操作系统 | Windows 10 / Ubuntu 20.04 | Windows 11 / Ubuntu 22.04 |
| Python | 3.10 | 3.12 |
| 内存 | 8 GB | 16 GB |
| 显存 | 无（CPU 推理可用） | 4 GB 及以上 |
| 磁盘 | 15 GB | 30 GB（模型权重约 25 GB） |

> 无 GPU 时系统自动使用 CPU，功能完整，仅生成速度下降。

### 5.2 本地部署

```bash
# 1. 安装依赖（在仓库根目录执行）
pip install -r requirements.txt

# 2. 语料放入 data/raw/（支持 PDF / Word / TXT / Markdown）
#    也可直接在界面中上传自己的 PDF，无需预置语料

# 3. 建立索引
python scripts/build_index.py --rebuild

# 4. 确认运行环境（设备 / 模型服务 / Embedding / 向量库 / Agent）
python -c "from src.agent import build_agent; from src.observability import health_check; print(health_check(build_agent()))"

# 5. 启动界面
streamlit run src/frontend/app.py        # http://localhost:8501
```

Windows 环境提供一键启动脚本，自动完成「探测代码目录 → 定位解释器 → 拉起模型服务 → 启动界面」：

```powershell
.\start.ps1                  # 默认 8501 端口
.\start.ps1 -Warmup 1.5b     # 启动后预热模型，首次提问无需等待加载
.\start.ps1 -Port 8600       # 指定端口
.\start.ps1 -Restart         # 端口占用时先清理再启动
```

也可直接双击 `start.bat` 启动。`.ps1` 在部分 Windows 环境中没有关联程序（双击无反应），且受执行策略限制；`start.bat` 不受这两项影响，并会把参数原样转给 `start.ps1`（如 `start.bat -Warmup 1.5b`）。

脚本不硬编码任何路径，代码目录、Python 解释器、模型服务可执行文件均在运行时探测，并支持 `SR_CODE_DIR`、`SR_PYTHON` 环境变量覆盖。

### 5.3 Docker 部署

```bash
cd deploy
cp .env.example .env
docker compose up -d --build        # 首次构建约 7 分钟
docker compose exec ollama ollama pull qwen2.5:7b    # 容器内尚无模型时执行
```

访问 <http://localhost:8501>。两个容器均配置健康检查，`docker compose ps` 显示 `healthy` 即为就绪。

复用宿主机已下载的模型可节省 5~6 GB 重复下载：

```powershell
$env:SR_OLLAMA_MODELS = "<宿主机模型目录>"     # → 容器 /root/.ollama/models
$env:SR_HF_HOME       = "<宿主机 HF 缓存>"     # → 容器 /hf-cache
cd deploy; docker compose up -d --build
```

| 配置要点 | 说明 |
| --- | --- |
| 目录布局 | `deploy/` 与 `code/` 同级时开箱即用；位于仓库内部时执行 `bash deploy/run.sh`，脚本自动识别布局并注入变量 |
| 数据卷 | 语料与向量库挂载至容器 `/app/data`，数据不出本机 |
| GPU 加速 | 默认容器内为 CPU 推理；NVIDIA 环境取消 `docker-compose.yml` 中 `deploy.resources` 段注释即可启用 |
| 模型目录挂载点 | Ollama 镜像的模型目录为 `/root/.ollama/models`，挂载层级需与之对应 |
| 自检 | `docker compose config` 打印展开后的真实路径；`docker compose logs -f app` 查看运行日志 |

### 5.4 启动与停止

浏览器标签关闭后进程仍在后台常驻（界面进程占用内存、模型服务占用显存），因此系统提供界内一键停止：

- **位置**：左栏底部「停止系统」
- **确认机制**：两次确认（勾选确认框 → 点击按钮 → 二次提示确认），默认不可点击
- **停止范围**：界面进程与模型服务进程，显存与内存一并释放
- **执行顺序**：先停模型服务、再停界面进程 —— 界面进程一旦结束页面即断开，提示信息必须先送达
- **安全兜底**：端口反查不到监听进程时直接中止，不误杀无关进程；两端解析到同一进程时同样中止
- **停止记录**：写入 `data/logs/shutdown.log`，含时间戳与各进程 PID
- **端口适配**：可通过 `SR_FRONTEND_PORT` 覆盖反查端口

```python
# 亦可编程调用
from src.frontend.components.shutdown import check_targets, shutdown_system

check_targets(8501, "http://127.0.0.1:11434")            # 只查询，不结束进程
shutdown_system(frontend_port=8501, stop_ollama=True)    # 执行停止
```

## 六、模型配置

### 6.1 生成模型

后端选择顺序为 **Ollama（服务可用时）→ 本地 transformers（权重已缓存）→ 云端（已配置 Key）→ 离线抽取式**，由 `settings.model.llm_provider = "auto"` 统一决策。

三种指定方式：

```powershell
# 方式一：界面左栏「生成模型」下拉框（ollama: / local: 前缀区分后端），切换即重建 Agent
# 方式二：环境变量（界面与命令行同时生效）
$env:LLM_MODEL = "qwen2.5:7b"                       # Ollama 模型名
$env:LLM_PROVIDER = "ollama"                        # ollama | local | remote | extractive | noop
$env:LLM_LOCAL_MODEL = "Qwen/Qwen2.5-7B-Instruct"   # transformers 直载权重
# 方式三：脚本参数
python scripts/verify_agent.py --llm ollama --model qwen2.5:7b
```

实测生成吞吐（RTX 3050 4GB Laptop）：

| 模型 | 解码速度 | 首 Token 延迟 | 单轮耗时 |
| --- | --- | --- | --- |
| `qwen2.5:7b`（Ollama） | 10.7 token/s | 107.9 ms | 约 6.6 s |
| `qwen2.5:1.5b`（Ollama） | 76.4 token/s | 19.6 ms | 约 1.2 s |

选择建议：显存充足时用 7B 以获得更好的中文理解；显存受限或追求响应速度时用 1.5B。

### 6.2 语义模型

Embedding 与 Reranker 权重合计约 2.3 GB。代码默认**不联网下载**（`allow_download=False`），缺失时自动降级为离线哈希，并提供两种获取方式：

```python
# 方式一：由框架按需下载，权重落到 HF_HOME
from src.retrieval import get_embedder
embedder = get_embedder("BAAI/bge-large-zh-v1.5", allow_download=True)
print(embedder.is_semantic, embedder.dimension)      # True 1024

# 方式二：离线取回后放入 data/cache/models/<模型名>/，代码自动发现本地权重
```

国内网络环境可通过 `HF_ENDPOINT=https://hf-mirror.com` 指定镜像源。

### 6.3 模型选型对比

同一语料（15 篇论文 / 895 块）下四种 Embedding 后端对照，完整数据见 `eval/results/embedding_comparison.md`：

| 后端 | 维度 | 池化 | 权重体积 | 建索引速度 | 语义判别通过率 |
| --- | --- | --- | --- | --- | --- |
| `BAAI/bge-large-zh-v1.5` | 1024 | cls | 620.9 MB | 28.5 块/s | 8/8 |
| `m3e-base` | 768 | mean | 195.1 MB | 86.6 块/s | 8/8 |
| `BAAI/bge-small-zh-v1.5` | 512 | cls | 45.7 MB | 323.6 块/s | 8/8 |
| 离线哈希 | 1024 | cls | — | 540.5 块/s | 5/8 |

选型结论：`bge-large-zh-v1.5` 在精排档取得最高检索质量（MRR 0.8920 / Recall@5 0.9684）；`m3e-base` 编码速度为前者的 3.0 倍、权重体积仅其三分之一，可作为显存受限场景的替代方案；离线哈希无语义能力（判别通过率 5/8），仅在无模型环境下保证系统可运行。

### 6.4 环境变量

```powershell
# 模型存放位置（建议置于非系统盘，权重合计约 25 GB）
[Environment]::SetEnvironmentVariable("OLLAMA_MODELS", "<模型目录>", "User")
[Environment]::SetEnvironmentVariable("HF_HOME", "<HF 缓存目录>", "User")
```

完整参数清单见第九章。

## 七、模块接口

### 7.1 文档加载与切分

```python
from src.ingestion import discover_files, load_batch
from src.ingestion.splitters import split_documents

report = load_batch(discover_files(["data/raw"]))     # 批量导入 + 状态追踪
print(report.summary())                                # 成功 / 失败 / 跳过 / 耗时
chunks, stats = split_documents(report.documents, strategy="recursive", chunk_size=512)
```

- **PDF 后端对比**：`compare_pdf_backends(path)` 返回三后端在同一文件上的文本量、页数与耗时，用于选型
- **Word 加载**：`load_docx()` 提取正文段落与表格；旧版 `.doc` 明确拒绝并提示另存为 `.docx`
- **OCR**：`ocr_pdf()` 对每页字符数低于阈值的页面补 OCR，页码与文本层保持一致

### 7.2 混合检索与重排

```python
from src.retrieval import build_index, build_retriever

indexer, stats = build_index(["data/raw"], strategy="recursive", chunk_size=512)
retriever = build_retriever(preset="hybrid_rerank", store_directory="data/vectorstore")
retriever.load("data/vectorstore")
result = retriever.retrieve("EFFNet 的 mAP50 是多少？")
```

四档预设（`PRESETS`）：

| 预设 | 配置 | 用途 |
| --- | --- | --- |
| `vector_only` | 仅向量检索 | 对照基线 |
| `hybrid` | 向量 + BM25 + RRF | 验证 BM25 的增量价值 |
| `hybrid_rerank` | 全部开启 | 生产配置 |
| `hybrid_rerank_mmr` | 追加 MMR 多样性重排 | 多来源场景实验 |

设计取舍：

- **采用 RRF 而非加权求和**：向量相似度（0~1）与 BM25 分数（0~∞）量纲不同，加权求和需先归一化并引入超参；RRF 仅依赖排名，从机制上回避该问题。融合结果保留各路贡献（`rrf_vector` / `rrf_bm25`），便于归因。
- **精确索引而非近似索引**：FAISS 使用 `IndexFlatIP`，避免近似误差影响评测结论的可信度。
- **增量更新**：先比对文档正文指纹短路未变化文档，再按 `chunk_id`（内容稳定哈希）去重；BM25 的 DF 统计按新增文档累加，结果与全量重建一致。
- **降级如实标注**：无语义模型时 `HashEmbedder.is_semantic=False`，仅做词形匹配。

### 7.3 RAG 生成

```python
from src.generation import build_pipeline

pipeline = build_pipeline(store_directory="data/vectorstore")
answer = pipeline.ask("EFFNet 的 mAP50 是多少？")
print(answer.answer)
for c in answer.citations:
    print(f"  [{c.index}] {c.label()}")        # 文档名 + 页码

# 流式输出
for event in pipeline.stream("论文A和论文B的方法有什么区别？"):
    if event.kind == "chunk":
        print(event.text, end="", flush=True)
    elif event.kind == "done":
        print("\n引用：", [c.label() for c in event.answer.citations])
```

三级降级策略：

| 级别 | 触发条件 | 行为 |
| --- | --- | --- |
| 一级 | 检索结果为空 | 切换降级 Prompt，明确告知未找到相关文档，并要求标注回答未经验证 |
| 二级 | Top-1 分数低于阈值 | 正常生成，附加提示并把检索内容展示给用户确认 |
| 三级 | 模型调用失败 | 不抛异常，返回说明与重试建议；配置了备用客户端时自动切换 |

实现要点：

- **引用反向解析**：编号由程序在拼接上下文时生成，模型仅在答案中标注 `[n]`；解析时剔除越界编号并提示
- **缓存随知识库失效**：缓存条目记录索引指纹，知识库变化后旧答案自动失效
- **流式与引用分离**：先流式输出正文，引用列表在生成结束后统一返回

### 7.4 Agent 决策

```python
from src.agent import build_agent

agent = build_agent()                                  # 工具 + 模型 + 记忆 + 路由
result = agent.run("对比 Pipe-YOLO 与排水管道量化研究", session_id="user-1")

result.answer           # 最终回答
result.steps            # 轨迹步骤（前端轨迹树数据源）
result.citations        # 引用（来源 + 页码）
result.stopped_reason   # done | routed | max_iterations | loop_detected | error
result.total_tokens     # 累计 Token（路由短路时为 0）
```

流式接口逐事件产出，前端据此实时渲染轨迹树：

```python
for event in agent.stream("ViT 用了多大的 patch？", session_id="user-1"):
    print(event.kind, event.text)      # route / thought / action / observation / notice / done
```

终止条件与错误恢复：

| 机制 | 说明 |
| --- | --- |
| 正常终止 | 模型输出 `final_answer` |
| 轮次上限 | 达到 `max_iterations`（默认 5）后强制收敛，复用已有观测结果作答 |
| 死循环检测 | 同一「工具 + 参数」重复调用达到 `max_repeat_calls`（默认 2）即终止 |
| 工具失败 | 超时 / 异常后按 `fallback_tools` 切换替代工具并重试 |
| 路由短路 | 单意图高置信度问题跳过模型推理，直接调用对应工具，推理 Token 为 0 |

### 7.5 工具集

| 工具 | 功能 | 关键设计 |
| --- | --- | --- |
| `kb_search` | 知识库检索 | answer / context 双模式，支持多轮改写查询 |
| `paper_meta` | 论文元信息 | 标题 / 作者 / 年份 / DOI / 摘要 / 关键词 |
| `paper_compare` | 论文对比 | 按维度生成对照表，逐项标注页码 |
| `keyword_extract` | 关键词提取 | 离线算法（tf × 词长 × 位置），不依赖模型 |
| `summarizer` | 结构化摘要 | 背景 - 方法 - 结果 - 结论四段式 |
| `current_time` | 当前时间 | 时区感知 |
| `calculator` | 计算器 | `ast` 白名单求值，支持中文算式，拒绝任意代码执行 |
| `web_search` | 联网搜索 | 离线环境自动禁用 |

### 7.6 可观测性

```python
from src.agent import build_agent
from src.observability import health_check

print(health_check(build_agent()))
```

覆盖范围：运行设备（CPU / GPU 与显存）、模型服务与模型清单、Embedding 是否语义可用、向量库维度是否与当前 Embedding 一致、Agent 工具是否齐备。维度不一致会被直接指出，而非等到检索阶段产生错误结果。

```python
# 同一问题跑各档预设，比较排名与分数构成（含 rrf_vector / rrf_bm25 分路贡献）
from src.retrieval import build_retriever

for preset in ("vector_only", "hybrid", "hybrid_rerank", "hybrid_rerank_mmr"):
    retriever = build_retriever(preset=preset, store_directory="data/vectorstore")
    retriever.load("data/vectorstore")
    hits = retriever.retrieve("问题")
    print(preset, [f"{hit.chunk.chunk_id[:8]} {hit.score:.4f}" for hit in hits])
```

```python
# 同一份 PDF 跑三种后端，比较文本量 / 页数 / 耗时，用于选型
from src.ingestion.loaders.base import compare_pdf_backends

print(compare_pdf_backends("data/raw/<论文>.pdf"))
```

### 7.7 前端界面

| 区域 | 内容 |
| --- | --- |
| 左侧面板 | 生成模型选择、系统健康状态、文档上传与管理（批量上传、增量 / 全量重建索引、删除）、一键停止系统 |
| 中央主区域 | 对话窗口（会话切换、流式输出、Markdown 渲染、引用溯源） |
| 右侧面板 | 推理轨迹树（Thought / Action / Observation）、单次结果指标、累计指标 |

前端直接消费 `ReActAgent.stream()` 事件流，因此轨迹树展示的是真实决策过程；`done` 事件携带完整 `AgentResult`，用于写入轨迹、累积指标与渲染引用。

## 八、索引维护

```python
from src.retrieval import build_index

# 增量：内容未变的文档按正文指纹短路跳过，重复执行不会重复建索引
indexer, stats = build_index(["data/raw"], store_directory="data/vectorstore")
print(stats.summary())

# 更换 Embedding 模型（维度变化）后必须全量重建
indexer, stats = build_index(["data/raw"], store_directory="data/vectorstore",
                             incremental=False)
```

索引维度与当前 Embedding 维度不一致时，代码内置守卫会给出可读错误并提示全量重建，避免出现「查询向量与索引维度不匹配」导致的静默错误结果。

## 九、配置参数

全部参数集中在 `src/config.py`，业务代码不硬编码配置。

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
| Agent | `max_iterations` | 5 | ReAct 最大轮次 |
| Agent | `tool_timeout` | 30 s | 单次工具调用超时 |
| Agent | `max_retries` | 2 | 可重试失败的重试次数 |
| Agent | `max_repeat_calls` | 2 | 同一「工具 + 参数」重复调用判定死循环的阈值 |
| Agent | `fallback_tools` | 见配置 | 工具失败后的替代工具映射 |
| Agent | `enable_routing` / `routing_shortcut_confidence` | True / 0.8 | 路由开关与短路阈值 |
| Agent | `tool_free_intent_confidence` | 0.85 | 高置信度「无需工具」意图（如闲聊）直接作答，不触发检索 |
| 记忆 | `window_tokens` | 4000 | 记忆滑动窗口 |
| 记忆 | `summarize_threshold` / `keep_recent_turns` | 8 / 3 | 摘要压缩触发阈值与保留轮次 |

## 十、质量保证

### 10.1 测试与验证入口

```bash
python -m pytest tests                      # 单元 + 端到端测试（490 项，离线运行，不需要模型与网络）
python scripts/verify_backend.py            # 加载 → 分块 → 检索 → 重排 → 生成 → 引用（10 环节）
python scripts/verify_agent.py              # ReAct / 8 工具 / 路由 / 错误恢复 / 记忆（49 项）
python scripts/verify_citation_quality.py   # 引用溯源质量（20 项）
python scripts/verify_backend_gpu.py        # 真实语义模型 + GPU 后端验证
python scripts/verify_docker.py             # 部署一致性（加 --build / --run 执行真实构建与探活）
python scripts/verify_all.py                # 一键全量验证
```

当前验证结果：

| 验证项 | 结果 |
| --- | --- |
| 全量测试 | **490 项通过 / 0 失败**（约 3.5 分钟） |
| 后端离线链路 | 10 环节通过 |
| Agent 端到端 | 49 项通过 |
| 引用质量 | 20 项通过 |
| 部署一致性 | 20 项通过 |
| 前端可渲染 | Streamlit 三栏 + 一轮问答通过 |
| **`verify_all.py` 汇总** | **19 项全部通过** |

### 10.2 检索质量

评测集：58 条问答对（人工逐条复核 `gold_ids`，平均 3.53 块/题）。语料：15 篇 CNKI 期刊论文 / 895 个文本块。

| 检索配置 | Hit@5 | MRR | Recall@5 | Precision@5 | 平均延迟 |
| --- | --- | --- | --- | --- | --- |
| ① 纯向量检索 | 0.8448 | 0.5902 | 0.4885 | 0.3414 | 69.5 ms |
| ② 混合检索（向量 + BM25 + RRF） | 0.9310 | 0.7368 | 0.6299 | 0.4207 | 125.3 ms |
| ③ 混合检索 + Rerank | **0.9828** | **0.8920** | **0.9684** | **0.6862** | 306.8 ms |

相对基线：Hit@5 提升 13.8 个百分点，MRR 提升 51.1%，Recall@5 提升 98.2%。

### 10.3 分块策略

以单篇论文为参照，三种策略在三种块大小下的块数：

| 策略 | 256 | 512 | 1024 |
| --- | --- | --- | --- |
| 固定长度 | 342 | 151 | 76 |
| 递归字符 | 276 | 142 | 76 |
| 语义切分 | 248 | — | — |

### 10.4 Agent 决策质量

| 指标 | 结果 |
| --- | --- |
| 工具选择准确率 | **100%（34/34）** —— 事实性 26/26、推理性 8/8 |
| 平均推理轮次 | 3.16（中位数 3，最大 5） |
| 单次平均延迟 | 10.67 s（中位数 8.10 s，P90 19.83 s） |
| 平均 Token 消耗 | 5,590 |
| 终止原因分布 | `done` 50 / `loop_detected` 4 / `max_iterations` 4 |
| 工具调用次数 | `kb_search` 57、`paper_compare` 5、`paper_meta` 1、`summarizer` 1 |
| 工具失败次数 | 2 |

### 10.5 并发与隔离

4 用户 × 2 轮 = 8 个请求，全部成功、无错误：

| 指标 | 结果 |
| --- | --- |
| 请求成功率 | 8/8 |
| 会话隔离 | 通过（各会话均无跨会话引用） |
| 单请求耗时 | 均值 58.3 s、中位数 52.5 s、最大 93.0 s |
| 总墙钟时间 | 130.9 s |
| 工具层并行加速比 | **1.99×**（4 工具、最多 3 并发：串行 1604 ms → 并行 808 ms） |

### 10.6 答案质量

以 `qwen2.5:7b` 为生成模型，对 58 条问答做 LLM 裁判打分（1~5 分）：

| 配置 | 正确性 | 完整性 | 平均延迟 | 平均 Token |
| --- | --- | --- | --- | --- |
| 基线（T=0.1） | 4.069 | 3.500 | 2248.4 ms | 1968.8 |
| T=0.7 | 4.103 | 3.569 | 1902.9 ms | 1973.5 |
| P=0.5 | 4.103 | 3.466 | 1760.1 ms | 1961.2 |
| K=0.5 | 4.086 | 3.534 | 2765.1 ms | 1969.9 |

按问题类型（基线配置）：

| 类型 | 题量 | 正确性 | 完整性 |
| --- | --- | --- | --- |
| 事实性 | 26 | 4.15 | 3.62 |
| 对比性 | 12 | 4.08 | 3.50 |
| 归纳性 | 12 | 3.58 | 2.75 |
| 推理性 | 8 | 4.25 | 3.62 |

结论：事实性与推理性问题表现最佳；归纳性问题（需要跨片段的要点汇总）完整性明显偏低，是当前的主要优化方向，详见《系统评测报告》Bad Case 分析。

### 10.7 评测口径

- **金标准**：58 条问答对的 `gold_ids` 由人工逐条复核，每题候选块包含随机对照，用于识别标注块是否真实相关
- **精确索引**：评测全程使用 `IndexFlatIP` 精确检索而非近似索引，避免近似误差影响结论
- **特征一致性**：各档共用同一 Embedding 实例，避免重复加载带来的指标抖动
- **双轨评分**：LLM 裁判（用于横向比较配置）与人工评分（58 条 × 正确性 / 完整性 / 引用准确性）分开呈现，结论不一致处如实标注
- **降级标注**：无语义模型 / 无重排模型 / 无本地大模型时自动降级，降级状态与对应指标均显式标注

### 10.8 评测产物索引

| 结果文件 | 对应评测 | 报告章节 |
| --- | --- | --- |
| `retrieval_comparison.json` / `.md` | 检索三档 + 分块策略对比 | 检索质量、分块策略 |
| `embedding_comparison.json` / `.md` | 四种 Embedding 后端选型 | Embedding 选型 |
| `agent_evaluation.json` / `.md` | Agent 工具选择与推理轮次 | Agent 决策层 |
| `concurrency_evaluation.json` / `.md` | 会话隔离与并行加速比 | 端到端性能 |
| `answer_quality_judge_7b.json` | 真实模型答案质量（LLM 裁判，58 条） | 答案质量 |
| `answer_quality_{t01,t07,p05}.json`、`param_*.json` | 生成参数对比（4 组） | 生成参数影响 |
| `manual_scoring_*.csv`、`人工评分清单.md` | 人工评分原始表（58 条 × 三维） | 人工评分 |
| `mmr_comparison.json` | MMR 多样性重排增删对照 | 优化尝试 |
| `gold_review.jsonl` / `.md` | 金标准块人工复核过程 | 金标准可信度 |
| `gpu_verification.json` | GPU 后端验证 | 环境与性能 |
| `chart_*.png` | 报告插图（4 张） | 报告正文引用 |
| `eval/bad_cases/分析报告.md` | Bad Case 四类归因 | Bad Case 分析 |

## 十一、运行保障

### 11.1 依赖降级矩阵

重型依赖（sentence-transformers、chromadb、pymupdf、pdfplumber、rapidocr）全部惰性导入，缺失或不可用时按下表降级，功能不中断：

| 缺失项 | 降级行为 |
| --- | --- |
| 语义 Embedding | 使用离线哈希（`is_semantic=False`，仅词形匹配） |
| 模型服务可用但 Embedding 未拉取 | 同上，并把修复指引显示到前端「系统状态」面板 |
| 交叉编码器 | 使用启发式 `LexicalReranker` |
| 本地大模型 | 使用 `ExtractiveGenerator`（严格依据给定资料作答并标注引用） |
| OCR 依赖 | 跳过图片型页面，并在备注中说明 |
| 索引维度不匹配 | 报出可读错误，提示按 `incremental=False` 全量重建 |

所有降级状态在界面、指标与报告中均被显式标注。

### 11.2 稳定性设计

| 机制 | 说明 |
| --- | --- |
| 请求日志 | 每次问答落一条 JSONL 记录（问题、答案、引用、指标、降级状态） |
| 轨迹持久化 | Agent 轨迹写入 JSONL，进程重启后仍可回溯 |
| 只读挂载容错 | `data/` 以只读方式挂载时，日志与缓存写入失败不阻断问答 |
| 自愈解析 | 模型输出解析失败时先尝试文本格式兜底，再触发重试 |
| 工具超时 | 单工具调用超时后不阻塞整条链路，按替代工具映射切换 |

## 十二、仓库信息

- **远程仓库**：<https://github.com/aba666aba/production-internship.git>
- **默认分支**：`master`
- **许可证**：[MIT](LICENSE)（Copyright © 2026 李俊贤）
- **跟踪范围**：`src/`、`eval/`、`tests/`、`scripts/`、`deploy/`、`README.md`、`requirements.txt`、`pytest.ini`、`.gitignore`、`.gitattributes`
- **忽略规则**：见 [`.gitignore`](.gitignore)。以下内容不入库（可重建或不宜托管于公开仓库）：
  - 语料 PDF（第三方版权材料）
  - 向量索引与切分产物（可由语料重建）
  - 模型权重缓存（体积大）
  - 语义缓存与运行日志
  - 语料清单 `data/raw/MANIFEST.md`（文件名 + 大小 + SHA256）**入库**，用于校验语料同一性

### 12.1 提交规范

| 前缀 | 含义 |
| --- | --- |
| `feat:` | 新增功能 |
| `fix:` | 修复缺陷 |
| `docs:` | 文档变更 |
| `refactor:` | 重构（不改变外部行为） |
| `chore:` | 构建、依赖、配置等杂项 |
| `test:` | 测试相关 |

```bash
git add .
git commit -m "feat(retrieval): 实现 RRF 融合算法"
git push
```
