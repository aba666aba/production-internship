"""从魔搭社区（ModelScope）下载 m3e-base 中文 Embedding 模型权重。

用途：课程方案 5.1.3 要求"对比 bge-large-zh、m3e-base 的效果与速度"，
      本机原先只在 HuggingFace 缓存里有 bge 系列，m3e 需从魔搭取。

下载落点：``data/cache/models/m3e-base``（项目内自包含，不依赖 HF 缓存目录）。
下载完成后可被 ``src.retrieval.get_embedder`` 用**本地目录路径**直接加载：
m3e 系列使用**平均池化**，与 BGE 的 CLS 池化不同，因此必须显式传 pooling="mean"。

用法::

    python scripts/fetch_m3e.py                 # 下载（已存在则跳过）
    python scripts/fetch_m3e.py --check         # 只检查本地是否可用
    python scripts/fetch_m3e.py --model-id AI-ModelScope/m3e-base
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _find_root(start: Path) -> Path:
    """向上定位提交包根（含 code/src/__init__.py 的那一层）。"""
    for candidate in (start, *start.parents):
        if (candidate / "code" / "src" / "__init__.py").exists():
            return candidate
        if (candidate / "src" / "__init__.py").exists():
            return candidate
    return start.parent


HERE = Path(__file__).resolve().parent
PACKAGE = _find_root(HERE)
TARGET = PACKAGE / "data" / "cache" / "models" / "m3e-base"

#: 魔搭上的候选仓库 ID（按优先级）
CANDIDATES = ["AI-ModelScope/m3e-base", "m3e/m3e-base"]

WEIGHT_PATTERNS = ("*.safetensors", "*.bin", "*.pt", "*.onnx")


def usable(path: Path) -> bool:
    """目录里同时有 config.json 与权重文件才算可用。"""
    if not (path / "config.json").is_file():
        return False
    return any(next(path.rglob(p), None) is not None for p in WEIGHT_PATTERNS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从魔搭下载 m3e-base")
    parser.add_argument("--model-id", default=None, help="指定魔搭仓库 ID")
    parser.add_argument("--target", default=str(TARGET))
    parser.add_argument("--check", action="store_true", help="只检查本地状态")
    parser.add_argument("--endpoint", default=None, help="魔搭 API endpoint（默认官方）")
    args = parser.parse_args(argv)

    target = Path(args.target)
    print("=" * 78)
    print("m3e-base 权重获取（魔搭 ModelScope）")
    print("=" * 78)
    print(f"落点：{target}")

    if usable(target):
        print("已存在可用权重，跳过下载。")
        _report(target)
        return 0
    if args.check:
        print("本地尚不可用。")
        return 1

    if args.endpoint:
        os.environ["MODELSCOPE_API_ENDPOINT"] = args.endpoint

    try:
        from modelscope import snapshot_download
    except Exception as exc:            # pragma: no cover - 环境缺失时给出明确指引
        print(f"未安装 modelscope（{type(exc).__name__}: {exc}）")
        print("安装：pip install modelscope")
        return 2

    model_ids = [args.model_id] if args.model_id else list(CANDIDATES)
    last_error: Exception | None = None
    for model_id in model_ids:
        print(f"\n尝试仓库：{model_id}")
        target.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(model_id, local_dir=str(target))
        except Exception as exc:
            last_error = exc
            print(f"  失败：{type(exc).__name__}: {exc}")
            continue
        if usable(target):
            print("  下载完成。")
            _report(target)
            return 0
        print("  下载结束但缺少权重文件，继续尝试下一个仓库。")

    print(f"\n全部候选仓库失败。最后错误：{last_error}")
    print("可手动指定：python scripts/fetch_m3e.py --model-id <魔搭仓库ID>")
    return 1


def _report(target: Path) -> None:
    total = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
    print(f"  体积：{total / 1024 ** 2:.1f} MB")
    import json

    config = target / "config.json"
    if config.is_file():
        payload = json.loads(config.read_text(encoding="utf-8"))
        dim = payload.get("hidden_size") or payload.get("dim")
        print(f"  hidden_size：{dim}")
    print("\n加载示例：")
    print("  from src.retrieval import get_embedder")
    print(f"  emb = get_embedder(r'{target}', prefer='transformers', pooling='mean')")


if __name__ == "__main__":
    raise SystemExit(main())
