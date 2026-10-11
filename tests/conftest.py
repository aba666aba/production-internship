"""pytest 共享夹具。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# 仓库根定位：源码在 src/，测试在 tests/，脚本在 scripts/，评价脚本在 eval/scripts/。
# 这些目录可以整体挪动（放包根或包内子目录），因此路径一律用共享定位器解析，
# 而不是在每处写死相对层级。
_HERE = Path(__file__).resolve()
for _candidate in (_HERE.parents[1] / "scripts", _HERE.parent, _HERE.parents[1]):
    if (_candidate / "paths.py").is_file():
        sys.path.insert(0, str(_candidate))
        break
from paths import code_root, package_root  # noqa: E402

PACKAGE = package_root(Path(__file__).resolve().parent) or Path(__file__).resolve().parent.parent
ROOT = code_root(Path(__file__).resolve().parent) or (PACKAGE / 'code')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 测试必须离线且快速：禁止任何模型下载（若代码尝试下载会直接报错而非挂起）
os.environ.setdefault("HF_HUB_OFFLINE", "1")

SAMPLE_DOCS = {
    "attention.md": """# Attention-based Image Classification

## Abstract
本文提出一种基于注意力机制的图像分类方法，在 ImageNet 数据集上达到 85.2% 的 Top-1 准确率。

## Method
我们使用 ResNet-50 作为主干网络，并在每个残差块后引入 BatchNormalization 以加速收敛。

## Experiments
实验表明，正则化策略可以有效缓解过拟合现象，Dropout 与权重衰减均有帮助。
""",
    "diffusion.md": """# Diffusion Models

## Abstract
扩散模型在图像生成任务上取得了突破，DDPM 通过逐步去噪重建图像。

## Method
The transformer architecture relies on self-attention to model long-range dependencies.
我们采用 U-Net 作为去噪网络。

## Discussion
扩散模型的主要缺点是采样速度慢，单张图像需要约 1000 步去噪。
""",
}


@pytest.fixture()
def empty_hf_cache(tmp_path, monkeypatch):
    """把 HF 缓存指向空目录，让"模型不可用"的测试不依赖机器真实状态。

    为什么需要：开发机装了真实模型（HF_HOME 指向 D 盘缓存），若测试只是删掉
    HF_HOME 环境变量，库会回退到 ``~/.cache/huggingface`` 从而**发现真实模型**，
    使"缺模型应降级"的断言失败。必须显式指向空目录。
    """
    cache = tmp_path / "empty_hf_cache"
    cache.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HF_HOME", str(cache))
    monkeypatch.setenv("HF_HUB_CACHE", str(cache / "hub"))
    return cache


@pytest.fixture(autouse=True, scope="session")
def _fast_reranker():
    """测试中默认使用启发式重排，不加载交叉编码器权重。

    原因：本机已缓存 ``bge-reranker-base``（1.1GB），若测试走默认构造，
    每次 ``build_reranker()`` 都会真实加载权重，使测试从 6 秒变成 50 秒。
    单元/端到端测试验证的是**逻辑正确性**而非模型效果，故统一改用启发式重排；
    真实模型的验证见 ``scripts/verify_backend_gpu.py``。
    显式传 ``prefer`` 的调用不受影响。
    """
    import src.retrieval.hybrid as hybrid_module
    import src.retrieval.reranker as reranker_module

    original = reranker_module.build_reranker

    def patched(model="BAAI/bge-reranker-base", *, prefer=None, **kwargs):
        if prefer is None:
            prefer = "lexical"
        return original(model, prefer=prefer, **kwargs)

    reranker_module.build_reranker = patched          # type: ignore[assignment]
    hybrid_module.build_reranker = patched            # type: ignore[assignment]
    yield
    reranker_module.build_reranker = original         # type: ignore[assignment]
    hybrid_module.build_reranker = original           # type: ignore[assignment]


@pytest.fixture()
def sample_dir(tmp_path: Path) -> Path:
    """写入两篇示例文档的临时目录。"""
    raw = tmp_path / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, text in SAMPLE_DOCS.items():
        (raw / name).write_text(text, encoding="utf-8")
    return raw


@pytest.fixture()
def sample_documents(sample_dir: Path):
    from src.ingestion import load_batch

    report = load_batch([sample_dir])
    assert report.succeeded == len(SAMPLE_DOCS)
    return report.documents


@pytest.fixture()
def sample_chunks(sample_documents):
    from src.ingestion import split_documents

    chunks, _ = split_documents(sample_documents, strategy="recursive", chunk_size=200)
    return chunks
