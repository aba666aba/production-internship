"""为 ``data/raw`` 下的语料建立（或刷新）持久化索引。

Agent 的工具（``kb_search`` / ``paper_meta`` / ``paper_compare`` / ``summarizer``）
与前端都默认读取 ``data/vectorstore``，但 ``eval/`` 下的评测脚本用的是临时目录
（保证评测自包含、可复现）。因此日常开发/演示需要这个脚本把索引落到项目里。

用法::

    python scripts/build_index.py                     # 索引 data/raw → data/vectorstore
    python scripts/build_index.py --data data/raw --embedding bge-small-zh-v1.5
    python scripts/build_index.py --chunk-size 512 --strategy recursive
    python scripts/build_index.py --backend faiss
    python scripts/build_index.py --rebuild           # 换 Embedding 模型后必须全量重建

说明：

- Embedding 后端按 ``src.retrieval.get_embedder`` 自动降级：装了语义模型就用语义模型，
  否则退化为离线哈希 Embedding（``is_semantic=False``，只做词形匹配，脚本会明确提示）。
- 增量更新：已索引且内容未变的文档会被跳过，重复运行不会重复建索引。
- ``--rebuild``：清空索引产物后全量重建。**更换 Embedding 模型（维度变了）、
  或从语义模型降级为离线哈希之后必须用它** —— 否则查询向量与索引维度不一致，
  向量检索会直接报错或静默算错（回归测试见
  ``tests/unit/test_index_embedder_consistency.py::TestDimensionGuard``）。
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

# 提交包根 / 仓库根定位（提交包内源码在 code/ 下，脚本与测试在包根同级）
_HERE = Path(__file__).resolve().parent
PACKAGE, ROOT = _HERE.parent, None
for _candidate in (_HERE, *_HERE.parents):
    for _repo in (_candidate / 'code', _candidate):
        if (_repo / 'src' / '__init__.py').exists():
            PACKAGE, ROOT = _candidate, _repo
            break
    if ROOT is not None:
        break
if ROOT is None:                       # 兜底：避免把盘符根当成仓库
    PACKAGE, ROOT = _HERE.parent, _HERE.parent / 'code'
sys.path.insert(0, str(ROOT))

# Windows 控制台默认 GBK，避免打印非 GBK 字符时崩溃
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")     # type: ignore[union-attr]
    except (AttributeError, ValueError):                            # pragma: no cover
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="建立/刷新向量索引")
    parser.add_argument("--data", default="data/raw", help="语料目录（默认 data/raw）")
    parser.add_argument("--store", default="data/vectorstore", help="索引输出目录")
    parser.add_argument("--embedding", default=None,
                        help="Embedding 模型名（默认取配置 settings.model.embedding_model）")
    parser.add_argument("--prefer", default=None,
                        help="Embedding 后端偏好：local | ollama | hash | remote（默认自动）")
    parser.add_argument("--strategy", default="recursive", choices=["fixed", "recursive", "semantic"])
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--backend", default="auto", help="auto | faiss | numpy | chroma")
    parser.add_argument("--rebuild", action="store_true",
                        help="忽略增量状态，清空后全量重建（更换 Embedding 模型后必须重建）")
    args = parser.parse_args()

    from src.config import settings
    from src.ingestion import discover_files
    from src.retrieval import build_index, get_embedder

    data_dir = Path(args.data)
    if not data_dir.exists():
        print(f"语料目录不存在：{data_dir}")
        return 1

    # 排除说明文件与清单：README.md / MANIFEST.md 是**语料管理文档**，不是语料本身，
    # 若被当作语料入库会出现「引用来源是 README」这类脏数据（实测踩过）。
    corpus_files = [
        p for p in discover_files([data_dir])
        if p.name.lower() not in {"readme.md", "manifest.md", "index.md"}
    ]
    if not corpus_files:
        print(f"语料目录里没有可入库的文件：{data_dir}")
        return 1
    print(f"语料文件：{len(corpus_files)} 个（已排除 README.md / MANIFEST.md 等说明文件）")

    # 默认跟随全局配置，避免"配置改了、脚本还用旧默认值"导致索引与运行时后端不一致
    embedding_model = args.embedding or settings.model.embedding_model
    embedder = get_embedder(embedding_model, prefer=args.prefer)
    print(f"Embedding 后端：{embedder.name}（语义模型={embedder.is_semantic}，维度={embedder.dimension}）")
    if not embedder.is_semantic:
        print("  提示：当前是离线哈希 Embedding，只做词形匹配。"
              "安装 sentence-transformers 并下载模型（或用 EMBEDDING_MODEL 指定本地模型目录）后可切换为语义检索。")
    print(f"向量库后端：{args.backend} ｜ 切分：{args.strategy}/{args.chunk_size}")

    # 先自检一次编码，避免"模型名写错/模型没拉下来"时静默建出空索引
    try:
        probe = embedder.encode(["索引自检"])
        dimension = len(probe[0]) if len(probe) else 0
    except Exception as exc:                        # noqa: BLE001
        print(f"\nEmbedding 自检失败：{type(exc).__name__}: {exc}")
        print("常见原因：prefer=ollama 但 Ollama 里没有该模型（ollama pull <模型>），"
              "或本地未缓存该语义模型。\n可用 --prefer hash 先用离线哈希后端建索引。")
        return 1
    if dimension == 0:
        print("\nEmbedding 自检返回零向量，已中止（否则会建出空索引）。请检查模型与后端。")
        return 1
    print(f"Embedding 自检通过：维度 {dimension}")

    store_dir = Path(args.store)
    if args.rebuild and store_dir.exists():
        # 更换 Embedding 模型后维度会变，旧向量必须整体丢弃，
        # 否则 FAISS 校验维度不一致会直接报错、numpy 后端会静默算错相似度。
        # 只删索引产物，保留目录说明文件（README.md 是入库的）。
        removed = []
        for name in ("chunks.json", "documents.json", "index.faiss", "meta.json",
                     "vectors.npy"):
            target = store_dir / name
            if target.exists():
                target.unlink()
                removed.append(name)
        for name in ("chroma", "chroma.sqlite3"):
            target = store_dir / name
            if target.is_dir():
                shutil.rmtree(target)
                removed.append(name + "/")
            elif target.exists():
                target.unlink()
                removed.append(name)
        print(f"已清空旧索引（--rebuild）：{[p for p in removed] or '（无旧文件）'}")

    started = time.perf_counter()
    indexer, stats = build_index(
        corpus_files,
        embedder=embedder,
        strategy=args.strategy,
        chunk_size=args.chunk_size,
        store_backend=args.backend,
        store_directory=args.store,
        incremental=not args.rebuild,
    )
    elapsed = time.perf_counter() - started
    print(stats.summary())
    print(f"\n索引已写入：{Path(args.store).resolve()}")
    print(f"耗时：{elapsed:.1f}s ｜ 文档 {stats.documents} 篇 ｜ 文本块 {indexer.store.size} 个")
    print(f"（Agent 默认读取 {settings.vector_store_dir}，与本次输出目录应保持一致）")
    print(f"索引文件：{[p.name for p in sorted(Path(args.store).glob('*')) if p.is_file()]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
