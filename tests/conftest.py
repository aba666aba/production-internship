"""pytest 共享夹具。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
