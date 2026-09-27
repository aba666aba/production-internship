"""模块一 5.1.3 · 向量存储。

对应方案要求"向量数据库选型与操作封装（Chroma 轻量级 vs FAISS 高性能）"。

本模块提供三种可互换后端，接口完全一致：

============  ==========================================================
后端           说明
============  NumpyVectorStore    纯 numpy 暴力检索，零依赖，作为参考实现
FaissVectorStore    FAISS IndexFlatIP，规模上万块后明显更快（默认）
ChromaVectorStore   Chroma 持久化库，需 ``pip install chromadb``
============  ==========================================================

统一约定：
- 向量一律先做 L2 归一化，内积等价于余弦相似度，分数越大越相关
- 元数据（chunk 正文、来源、页码）由本模块侧存 JSON，便于导出与调试
- 持久化目录结构与 ``deploy/docker-compose.yml`` 中挂载的 ``data/vectorstore`` 一致
"""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.models import Chunk, RetrievedChunk


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2 归一化，使内积等于余弦相似度。"""
    array = np.asarray(vectors, dtype="float32")
    if array.ndim == 1:
        array = array.reshape(1, -1)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.clip(norms, 1e-8, None)


def check_query_dimension(dimension: int, query: np.ndarray, *, backend: str = "") -> None:
    """检索前校验查询向量维度与索引一致，不一致就报**可读**错误。

    为什么必须显式校验：索引是用某个 Embedding 后端建的（维度写进 ``meta.json``），
    而查询时后端按环境重新选择。换模型、或语义模型缺失降级为离线哈希之后，
    维度就会变 —— FAISS 此时只会抛一句裸的 ``AssertionError``，
    numpy 后端更糟：它会**静默**算出错误的相似度。两种表现都让人查不出原因，
    所以这里统一拦下并给出重建索引的指引。
    """
    expected = int(dimension or 0)
    actual = int(np.asarray(query).shape[-1]) if np.asarray(query).size else 0
    if expected and actual and expected != actual:
        raise ValueError(
            f"查询向量维度({actual})与向量库索引维度({expected})不一致"
            f"{f'（后端 {backend}）' if backend else ''}。"
            "通常是更换了 Embedding 模型、或语义模型缺失后降级为离线哈希所致。"
            "请用当前环境重建索引：python scripts/build_index.py --rebuild"
            "（或把 EMBEDDING_MODEL 指回建索引时用的模型）。"
        )


@dataclass
class StoreStats:
    backend: str
    count: int
    dimension: int
    doc_count: int = 0
    path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "chunks": self.count,
            "dimension": self.dimension,
            "documents": self.doc_count,
            "path": self.path,
        }


class BaseVectorStore(ABC):
    """向量库统一接口。"""

    backend = "base"

    @abstractmethod
    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> int:
        """写入文本块与向量，返回实际新增数量（已存在的 chunk_id 会被跳过）。"""

    @abstractmethod
    def search(self, vector: np.ndarray, top_k: int = 10) -> List[RetrievedChunk]:
        """按向量检索，返回按相似度降序的结果。"""

    @abstractmethod
    def all_chunks(self) -> List[Chunk]:
        """返回库内全部文本块（BM25 索引构建需要）。"""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """向量维度；空库为 0。"""

    @property
    def size(self) -> int:
        return len(self.all_chunks())

    def contains(self, chunk_id: str) -> bool:
        return chunk_id in self.ids()

    def ids(self) -> set:
        return {c.chunk_id for c in self.all_chunks()}

    def stats(self) -> StoreStats:
        chunks = self.all_chunks()
        return StoreStats(
            backend=self.backend,
            count=len(chunks),
            dimension=self.dimension,
            doc_count=len({c.doc_id for c in chunks}),
        )

    # ---- 持久化 ----
    @abstractmethod
    def save(self, directory: str | Path) -> None: ...

    @abstractmethod
    def load(self, directory: str | Path) -> None: ...

    # ---- 删除 ----
    def delete_document(self, doc_id: str) -> int:
        """删除某文档的全部块，返回删除数量。"""
        raise NotImplementedError(f"{self.backend} 未实现按文档删除")

    def reset(self) -> None:
        """清空库。"""
        raise NotImplementedError(f"{self.backend} 未实现清空")


class NumpyVectorStore(BaseVectorStore):
    """纯 numpy 实现：暴力内积检索。零依赖，便于课堂讲解与小规模数据。"""

    backend = "numpy"

    def __init__(self, dimension: Optional[int] = None) -> None:
        self._chunks: List[Chunk] = []
        self._vectors: Optional[np.ndarray] = None
        self._dimension = int(dimension or 0)
        self._id_to_row: Dict[str, int] = {}

    @property
    def dimension(self) -> int:
        return self._dimension

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> int:
        if not chunks:
            return 0
        matrix = normalize_vectors(vectors)
        if matrix.shape[0] != len(chunks):
            raise ValueError(
                f"向量数量({matrix.shape[0]})与文本块数量({len(chunks)})不匹配"
            )
        if self._dimension == 0:
            self._dimension = int(matrix.shape[1])
        elif matrix.shape[1] != self._dimension:
            raise ValueError(
                f"向量维度不一致：库为 {self._dimension}，新数据为 {matrix.shape[1]}。"
                f"更换 Embedding 模型后需重建索引。"
            )

        fresh_chunks: List[Chunk] = []
        fresh_vectors: List[np.ndarray] = []
        for i, chunk in enumerate(chunks):
            if chunk.chunk_id in self._id_to_row:
                continue
            fresh_chunks.append(chunk)
            fresh_vectors.append(matrix[i])

        if not fresh_chunks:
            return 0

        new_matrix = np.vstack(fresh_vectors).astype("float32")
        self._vectors = new_matrix if self._vectors is None else np.vstack(
            [self._vectors, new_matrix]
        )
        base_row = len(self._chunks)
        for offset, chunk in enumerate(fresh_chunks):
            self._id_to_row[chunk.chunk_id] = base_row + offset
        self._chunks.extend(fresh_chunks)
        return len(fresh_chunks)

    def search(self, vector: np.ndarray, top_k: int = 10) -> List[RetrievedChunk]:
        if self._vectors is None or not self._chunks or top_k <= 0:
            return []
        query = normalize_vectors(np.asarray(vector, dtype="float32").reshape(1, -1))[0]
        check_query_dimension(self._dimension, query, backend=self.backend)
        scores = self._vectors @ query
        k = min(top_k, len(scores))
        # argpartition 取前 k，再在候选内排序
        candidate_idx = np.argpartition(-scores, k - 1)[:k]
        ordered = candidate_idx[np.argsort(-scores[candidate_idx])]
        return [
            RetrievedChunk(
                chunk=self._chunks[int(i)],
                score=float(scores[int(i)]),
                origin="vector",
                rank=rank,
                score_detail={"vector": float(scores[int(i)])},
            )
            for rank, i in enumerate(ordered, start=1)
        ]

    def all_chunks(self) -> List[Chunk]:
        return list(self._chunks)

    def delete_document(self, doc_id: str) -> int:
        keep = [c for c in self._chunks if c.doc_id != doc_id]
        removed = len(self._chunks) - len(keep)
        if removed:
            self._rebuild(keep)
        return removed

    def reset(self) -> None:
        self._chunks = []
        self._vectors = None
        self._id_to_row = {}

    def _rebuild(self, chunks: Sequence[Chunk]) -> None:
        """按保留集合重建内部索引（删除后调用）。"""
        old_vectors = self._vectors
        old_index = dict(self._id_to_row)
        if old_vectors is None:
            self._chunks, self._vectors, self._id_to_row = list(chunks), None, {}
            return
        rows = [old_index[c.chunk_id] for c in chunks if c.chunk_id in old_index]
        self._chunks = [c for c in chunks if c.chunk_id in old_index]
        self._vectors = old_vectors[rows] if rows else None
        self._id_to_row = {c.chunk_id: i for i, c in enumerate(self._chunks)}

    # ---- 持久化 ----
    def save(self, directory: str | Path) -> None:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        (target / "vectors.npy").unlink(missing_ok=True)
        if self._vectors is not None:
            np.save(target / "vectors.npy", self._vectors)
        payload = {
            "backend": self.backend,
            "dimension": self._dimension,
            "chunks": [c.to_dict() for c in self._chunks],
        }
        (target / "chunks.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (target / "meta.json").write_text(
            json.dumps(
                {"saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "count": len(self._chunks), "dimension": self._dimension},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )

    def load(self, directory: str | Path) -> None:
        source = Path(directory)
        chunks_file = source / "chunks.json"
        if not chunks_file.exists():
            raise FileNotFoundError(f"未找到索引文件 {chunks_file}")
        payload = json.loads(chunks_file.read_text(encoding="utf-8"))
        self._chunks = [Chunk.from_dict(item) for item in payload.get("chunks", [])]
        self._dimension = int(payload.get("dimension") or 0)
        vectors_file = source / "vectors.npy"
        self._vectors = (
            np.load(vectors_file).astype("float32") if vectors_file.exists() else None
        )
        self._id_to_row = {c.chunk_id: i for i, c in enumerate(self._chunks)}


class FaissVectorStore(NumpyVectorStore):
    """FAISS 后端：使用 ``IndexFlatIP`` 做精确内积检索。

    ``IndexIDMap`` 绑定自增行号，因此删除与增量新增都不需要重排已有向量。
    数据规模超过约一万块时可换用 IVF 近似索引以进一步提速（本项目先用精确检索
    保证评测结论不被近似误差干扰）。
    """

    backend = "faiss"

    def __init__(self, dimension: Optional[int] = None) -> None:
        super().__init__(dimension)
        self._index: Any = None

    def _ensure_index(self, dimension: int) -> None:
        if self._index is not None:
            return
        try:
            import faiss
        except ImportError as exc:                       # pragma: no cover
            raise RuntimeError("未安装 faiss-cpu：pip install faiss-cpu") from exc
        self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> int:
        if not chunks:
            return 0
        matrix = normalize_vectors(vectors)
        if matrix.shape[0] != len(chunks):
            raise ValueError(
                f"向量数量({matrix.shape[0]})与文本块数量({len(chunks)})不匹配"
            )
        if self._dimension == 0:
            self._ensure_index(int(matrix.shape[1]))
        elif self._index is None:
            self._ensure_index(self._dimension)

        # 先筛出真正新增的块：FAISS 只允许追加这些向量，重复块必须跳过
        fresh_rows = [i for i, chunk in enumerate(chunks) if chunk.chunk_id not in self._id_to_row]
        if not fresh_rows:
            return 0

        fresh_chunks = [chunks[i] for i in fresh_rows]
        fresh_vectors = matrix[fresh_rows]

        added = super().add(fresh_chunks, fresh_vectors)
        if added and self._index is not None and added == len(fresh_chunks):
            offset = len(self._chunks) - added
            ids = np.arange(offset, offset + added, dtype="int64")
            self._index.add_with_ids(fresh_vectors, ids)
        return added

    def search(self, vector: np.ndarray, top_k: int = 10) -> List[RetrievedChunk]:
        if self._index is None or self._index.ntotal == 0 or top_k <= 0:
            return []
        query = normalize_vectors(np.asarray(vector, dtype="float32").reshape(1, -1))
        check_query_dimension(self._dimension, query, backend="faiss")
        scores, ids = self._index.search(query, min(top_k, self._index.ntotal))
        results: List[RetrievedChunk] = []
        for rank, (score, row) in enumerate(zip(scores[0], ids[0]), start=1):
            if row < 0 or row >= len(self._chunks):
                continue
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[int(row)],
                    score=float(score),
                    origin="vector",
                    rank=rank,
                    score_detail={"vector": float(score)},
                )
            )
        return results

    def reset(self) -> None:
        super().reset()
        self._index = None

    def _rebuild(self, chunks: Sequence[Chunk]) -> None:
        """FAISS 的 ID 映射在删除后需重建整棵索引。"""
        old_vectors = self._vectors
        old_index = dict(self._id_to_row)
        rows = [old_index[c.chunk_id] for c in chunks if c.chunk_id in old_index]
        kept_chunks = [c for c in chunks if c.chunk_id in old_index]
        kept_vectors = old_vectors[rows] if (old_vectors is not None and rows) else None

        self._chunks, self._vectors, self._id_to_row = [], None, {}
        self._index = None
        if kept_chunks and kept_vectors is not None:
            self.add(kept_chunks, kept_vectors)

    def save(self, directory: str | Path) -> None:
        super().save(directory)
        if self._index is not None:
            try:
                import faiss
                faiss.write_index(self._index, str(Path(directory) / "index.faiss"))
            except Exception:
                pass     # 索引文件可重建，失败不影响 chunks.json 的正确性

    def load(self, directory: str | Path) -> None:
        super().load(directory)
        self._index = None
        index_file = Path(directory) / "index.faiss"
        if index_file.exists() and self._vectors is not None and len(self._chunks):
            try:
                import faiss
                self._index = faiss.read_index(str(index_file))
            except Exception:
                self._index = None
        if self._index is None and self._vectors is not None and len(self._chunks):
            chunks, vectors = self._chunks, self._vectors
            self._chunks, self._vectors, self._id_to_row, self._index = [], None, {}, None
            self.add(chunks, vectors)


class ChromaVectorStore(BaseVectorStore):
    """Chroma 后端（持久化集合）。

    需 ``pip install chromadb``。Chroma 直接托管向量与元数据，
    因此本类不重复保存 chunks.json，而是把元数据写入 collection。
    """

    backend = "chroma"

    def __init__(self, collection: str = "papers", directory: str | Path = "data/vectorstore/chroma",
                 dimension: Optional[int] = None) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("未安装 chromadb：pip install chromadb") from exc

        self.collection_name = collection
        self.directory = str(directory)
        self._dimension = int(dimension or 0)
        self._client = chromadb.PersistentClient(path=self.directory)
        self._collection = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    @property
    def dimension(self) -> int:
        return self._dimension

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> int:
        if not chunks:
            return 0
        matrix = normalize_vectors(vectors)
        if self._dimension == 0:
            self._dimension = int(matrix.shape[1])

        existing = set(self._collection.get(ids=[c.chunk_id for c in chunks]).get("ids", []))
        fresh = [(i, c) for i, c in enumerate(chunks) if c.chunk_id not in existing]
        if not fresh:
            return 0

        self._collection.add(
            ids=[c.chunk_id for _, c in fresh],
            documents=[c.text for _, c in fresh],
            embeddings=[matrix[i].tolist() for i, _ in fresh],
            metadatas=[
                {"doc_id": c.doc_id, "source": c.source, "page": c.page, "index": c.index}
                for _, c in fresh
            ],
        )
        return len(fresh)

    def _to_chunks(self, payload: Dict[str, Any]) -> List[Chunk]:
        chunks: List[Chunk] = []
        for chunk_id, text, meta in zip(
            payload.get("ids", []), payload.get("documents", []), payload.get("metadatas", [])
        ):
            meta = meta or {}
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=text or "",
                    doc_id=meta.get("doc_id", ""),
                    source=meta.get("source", ""),
                    page=int(meta.get("page") or 0),
                    index=int(meta.get("index") or 0),
                )
            )
        return chunks

    def search(self, vector: np.ndarray, top_k: int = 10) -> List[RetrievedChunk]:
        if top_k <= 0 or self._collection.count() == 0:
            return []
        query = normalize_vectors(np.asarray(vector, dtype="float32").reshape(1, -1))[0]
        result = self._collection.query(
            query_embeddings=[query.tolist()],
            n_results=min(top_k, self._collection.count()),
        )
        chunks = self._to_chunks({
            "ids": result["ids"][0],
            "documents": result["documents"][0],
            "metadatas": result["metadatas"][0],
        })
        distances = (result.get("distances") or [[0.0] * len(chunks)])[0]
        hits: List[RetrievedChunk] = []
        for rank, (chunk, distance) in enumerate(zip(chunks, distances), start=1):
            score = 1.0 - float(distance)          # cosine 距离转相似度
            hits.append(
                RetrievedChunk(chunk=chunk, score=score, origin="vector", rank=rank,
                               score_detail={"vector": score})
            )
        return hits

    def all_chunks(self) -> List[Chunk]:
        if self._collection.count() == 0:
            return []
        payload = self._collection.get(include=["documents", "metadatas"])
        return self._to_chunks(payload)

    def delete_document(self, doc_id: str) -> int:
        matching = self._collection.get(where={"doc_id": doc_id})
        ids = matching.get("ids", [])
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def reset(self) -> None:
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )

    def save(self, directory: str | Path) -> None:
        """Chroma 自行持久化，此处仅导出 JSON 便于离线检查。"""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        (target / "chunks.json").write_text(
            json.dumps({"backend": self.backend, "dimension": self._dimension,
                        "chunks": [c.to_dict() for c in self.all_chunks()]},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load(self, directory: str | Path) -> None:
        """Chroma 从自身目录加载；此处仅读取维度等元信息。"""
        meta_file = Path(directory) / "chunks.json"
        if meta_file.exists():
            payload = json.loads(meta_file.read_text(encoding="utf-8"))
            self._dimension = int(payload.get("dimension") or 0)


def build_vector_store(
    backend: str = "auto",
    *,
    dimension: Optional[int] = None,
    directory: str | Path = "data/vectorstore",
    collection: str = "papers",
) -> BaseVectorStore:
    """构造向量库。

    ``backend="auto"`` 时优先 FAISS（已安装则用），否则退化为 numpy 实现。
    显式指定 ``chroma`` 时若未安装 chromadb 会抛出明确错误。
    """
    if backend == "chroma":
        return ChromaVectorStore(collection=collection, directory=Path(directory) / "chroma",
                                 dimension=dimension)
    if backend == "numpy":
        return NumpyVectorStore(dimension=dimension)
    if backend == "faiss":
        return FaissVectorStore(dimension=dimension)

    try:
        import faiss  # noqa: F401
        return FaissVectorStore(dimension=dimension)
    except ImportError:
        return NumpyVectorStore(dimension=dimension)
