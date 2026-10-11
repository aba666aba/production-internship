"""模型管理：检查与下载本地语义模型（无模型 → 有模型的关键一步）。

本机具备 torch(CUDA) + transformers，但**默认不会联网下载权重**——
``get_embedder`` / ``build_reranker`` 的 ``allow_download`` 默认为 False，
以免一次普通调用意外触发数 GB 下载而卡住。因此首次使用真实语义模型时，
用本脚本显式下载。

用法::

    python -m scripts.fetch_models --check          # 只看本地是否有模型
    python -m scripts.fetch_models                  # 下载推荐组合
    python -m scripts.fetch_models --small          # 4GB 显存友好：bge-small-zh + reranker-base
    python -m scripts.fetch_models --large          # 方案默认：bge-large-zh + reranker-base
    python -m scripts.fetch_models --embedder m3e-base

模型源两条通道：

- BGE 系列走 HuggingFace（国内自动切 ``HF_ENDPOINT=https://hf-mirror.com``）；
- m3e 系列在 HF 上权重不完整，改走**魔搭社区（ModelScope）**，
  由 ``scripts/fetch_m3e.py`` 下载到 ``data/cache/models/m3e-base``。
  ``--embedder m3e-base`` 会直接转交该脚本，避免误走 HF 通道拿到残缺仓库。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: 魔搭下载的模型本地落点（与 scripts/fetch_m3e.py 保持一致）
MODELSCOPE_DIR = PACKAGE / "data" / "cache" / "models"
MODELSCOPE_ALIASES = {"m3e-base": "m3e-base", "m3e/m3e-base": "m3e-base",
                      "AI-ModelScope/m3e-base": "m3e-base"}


def _install_browser_user_agent() -> None:
    """让下载请求带浏览器 User-Agent。

    实测 hf-mirror.com 对 Python 默认 User-Agent 返回 403，换浏览器 UA 后
    同样的 URL 返回 200。这是镜像侧的防爬策略，与模型本身无关。
    """
    ua = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
          "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
    os.environ.setdefault("HF_HUB_USER_AGENT", ua)

    import urllib.request

    original = urllib.request.Request.__init__

    def patched(self, *args, **kwargs):        # type: ignore[no-untyped-def]
        original(self, *args, **kwargs)
        if "user-agent" not in {k.lower() for k in self.headers}:
            self.add_header("User-Agent", ua)

    urllib.request.Request.__init__ = patched      # type: ignore[assignment]
    return ua


def _resolve_endpoint_early(default_timeout: float = 3.0) -> str:
    """**在导入 huggingface_hub 之前**确定模型源，并写入 ``HF_ENDPOINT``。

    这一步必须在模块顶部完成，原因（踩坑记录）：
    ``huggingface_hub`` 在 **import 时**就把 ``HF_ENDPOINT`` 读进模块常量，
    之后再调 ``ensure_hf_mirror()`` 已经无效 —— 请求依然会打到
    huggingface.co，在本机表现为反复 ConnectTimeout 重试。因此端点必须在
    import 之前定好。
    """
    explicit = os.environ.get("HF_ENDPOINT")
    if explicit:
        return explicit

    import urllib.request

    for candidate in ("https://huggingface.co", "https://hf-mirror.com"):
        try:
            urllib.request.urlopen(candidate, timeout=default_timeout)
            os.environ["HF_ENDPOINT"] = candidate
            return candidate
        except Exception:
            continue
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    return os.environ["HF_ENDPOINT"]


_install_browser_user_agent()
ENDPOINT = _resolve_endpoint_early()

from src.retrieval import (  # noqa: E402
    device_report,
    model_available_locally,
    transformers_available,
)

#: 推荐组合（按显存预算）
PRESETS: Dict[str, Dict[str, str]] = {
    "small": {
        "embedder": "BAAI/bge-small-zh-v1.5",
        "reranker": "BAAI/bge-reranker-base",
        "note": "4GB 显存友好：Embedding 约 100MB，重排约 1.1GB",
    },
    "large": {
        "embedder": "BAAI/bge-large-zh-v1.5",
        "reranker": "BAAI/bge-reranker-base",
        "note": "方案默认组合：Embedding 约 1.3GB，重排约 1.1GB（4GB 显存可用 fp16）",
    },
    "tiny": {
        "embedder": "BAAI/bge-small-zh-v1.5",
        "reranker": "",
        "note": "仅需 Embedding，用于先跑通链路",
    },
    "m3e": {
        "embedder": "m3e-base",
        "reranker": "BAAI/bge-reranker-base",
        "note": "对比实验用：m3e-base 经魔搭社区下载（约 780MB，768 维，平均池化）",
    },
}


def human(size_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024 or unit == "GB":
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} GB"


def cache_dir_size(model: str) -> int:
    cache_root = Path(
        os.environ.get("HF_HUB_CACHE")
        or Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")) / "hub"
    )
    model_dir = cache_root / ("models--" + model.replace("/", "--"))
    if model_dir.is_dir():
        return sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file())
    local = MODELSCOPE_DIR / model          # 魔搭落点：data/cache/models/<name>
    if local.is_dir():
        return sum(f.stat().st_size for f in local.rglob("*") if f.is_file())
    return 0


def check(models: Sequence[str]) -> bool:
    """打印本地可用性状态，返回是否全部就绪。"""
    all_ready = True
    print(f"{'模型':<38}{'本地':<8}{'占用':<12}")
    print("-" * 60)
    for model in models:
        if not model:
            continue
        ready = model_available_locally(_resolve_local(model))
        size = cache_dir_size(model)
        all_ready &= ready
        print(f"{model:<38}{'✓ 有' if ready else '✗ 无':<8}{human(size) if size else '—':<12}")
    return all_ready


def _resolve_local(model: str) -> str:
    """把魔搭别名解析成本地目录路径（未下载则原样返回）。"""
    key = MODELSCOPE_ALIASES.get(model)
    if key:
        local = MODELSCOPE_DIR / key
        if local.is_dir():
            return str(local)
    return model


def fetch_from_modelscope(model: str) -> bool:
    """走魔搭通道下载（转交 scripts/fetch_m3e.py，保证落点一致）。"""
    script = _HERE / "fetch_m3e.py"
    if not script.is_file():
        print(f"  ✗ 缺少 {script}")
        return False
    print(f"  → 转交魔搭通道：python scripts/fetch_m3e.py --model-id ...")
    import subprocess

    return subprocess.call([sys.executable, str(script)]) == 0


#: 单文件下载时跳过的非必要文件（体积大且与推理无关）
_SKIP_SUFFIXES = (".md", ".gitattributes", ".png", ".jpg", ".gif", ".pkl", ".h5", ".msgpack", ".onnx")


def _repo_files(model: str) -> List[str]:
    """列出仓库内的文件名（走镜像的 API）。"""
    import requests

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    ua = os.environ.get("HF_HUB_USER_AGENT", "")
    headers = {"User-Agent": ua} if ua else {}
    response = requests.get(f"{endpoint}/api/models/{model}", headers=headers, timeout=30)
    response.raise_for_status()
    return [item["rfilename"] for item in response.json().get("siblings", [])]


def _needed_files(files: Sequence[str]) -> List[str]:
    """挑出推理必需的文件。

    规则：保留 config / tokenizer / 权重；跳过文档、图片与其它框架的权重格式
    （``.pkl`` / ``.h5`` / ``.msgpack``），避免下载与 transformers 无关的大文件。
    """
    needed: List[str] = []
    for name in files:
        if name.endswith(_SKIP_SUFFIXES):
            continue
        if name.startswith("."):
            continue
        needed.append(name)

    # 权重格式去重：优先 safetensors，避免同时拉取 .bin / .pkl
    if any(n.endswith(".safetensors") for n in needed):
        needed = [n for n in needed if not n.endswith((".bin", ".pkl", ".h5", ".msgpack"))]
    return needed


def download(model: str, *, retries: int = 3) -> bool:
    """下载模型到本地缓存。返回是否成功。

    实现说明（踩坑记录）：

    1. ``snapshot_download`` 在本机上会**只拉到 config.json 就返回"成功"**，
       既不报错也不下载权重——因为它在枚举仓库文件时失败并静默降级。
       因此改为先调 API 列文件、再逐个 ``hf_hub_download``，逐个校验落盘。
    2. 镜像站对**并发多文件**下载敏感（实测 max_workers=4 触发 ConnectTimeout），
       故顺序下载。
    3. 镜像站对 Python 默认 User-Agent 返回 403（浏览器 UA 返回 200），
       因此在模块顶部统一注入浏览器 UA。
    """
    if model_available_locally(_resolve_local(model)):
        print(f"  ✓ {model} 已在本地（{human(cache_dir_size(model))}），跳过下载")
        return True

    endpoint = os.environ.get("HF_ENDPOINT") or ENDPOINT
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("  ✗ 需要 huggingface_hub（随 transformers 安装）")
        return False

    for attempt in range(1, retries + 1):
        print(f"  ↓ {model} 下载中…（模型源：{endpoint or 'huggingface.co'}，"
              f"第 {attempt}/{retries} 次）")
        started = time.perf_counter()
        try:
            files = _needed_files(_repo_files(model))
        except Exception as exc:
            print(f"    ✗ 列取文件失败：{type(exc).__name__}: {str(exc)[:140]}")
            if attempt < retries:
                time.sleep(3 * attempt)
            continue

        if not files:
            print("    ✗ 仓库未返回可下载文件")
            return False

        ok = skipped = 0
        for name in files:
            try:
                hf_hub_download(model, name, etag_timeout=60)
                ok += 1
            except Exception as exc:
                skipped += 1
                print(f"    · 跳过 {name}（{type(exc).__name__}）")
        elapsed = time.perf_counter() - started

        if model_available_locally(model):
            size = cache_dir_size(model)
            print(f"  ✓ 完成：{ok}/{len(files)} 个文件，{human(size)}，"
                  f"耗时 {elapsed:.1f}s（{size / max(elapsed, 1e-6) / 1024 / 1024:.1f} MB/s）")
            if skipped:
                print(f"    （{skipped} 个非必要文件跳过）")
            return True

        print(f"    ✗ 下载后仍未发现权重文件（成功 {ok} 个）")
        if attempt < retries:
            time.sleep(3 * attempt)

    print(f"  ✗ {model} 重试 {retries} 次仍失败")
    print("    可尝试：设置 HF_ENDPOINT=https://hf-mirror.com；或手动下载权重放入缓存目录")
    return False


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="检查/下载本地语义模型")
    parser.add_argument("--check", action="store_true", help="仅检查本地可用性，不下载")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="small",
                        help="推荐组合（默认 small，适配 4GB 显存）")
    parser.add_argument("--small", action="store_true", help="等价于 --preset small")
    parser.add_argument("--large", action="store_true", help="等价于 --preset large")
    parser.add_argument("--m3e", action="store_true", help="等价于 --preset m3e（魔搭通道）")
    parser.add_argument("--embedder", help="指定 Embedding 模型名（覆盖 preset）")
    parser.add_argument("--reranker", help="指定重排模型名（覆盖 preset）")
    parser.add_argument("--no-reranker", action="store_true", help="不下载重排模型")
    args = parser.parse_args(argv)

    preset_name = ("large" if args.large else
                   "m3e" if args.m3e else
                   ("small" if args.small else args.preset))
    preset = PRESETS[preset_name]
    embedder = args.embedder or preset["embedder"]
    reranker = "" if args.no_reranker else (args.reranker or preset["reranker"])

    print("=" * 66)
    print("本地模型管理")
    print("=" * 66)

    report = device_report()
    print(f"\n运行设备：{report['device']}"
          + (f"（{report['gpu']}，{report['vram_gb']} GB，CUDA {report['cuda']}）"
             if report.get("gpu") else "（CPU）"))
    print(f"torch {report['torch']} ｜ transformers {report['transformers']}")
    if not transformers_available():
        print("\n⚠ 未检测到 torch + transformers，无法加载本地语义模型。")
        print("  可改用 Ollama 后端，或 pip install torch transformers")
        return 1

    print(f"\n组合：{preset_name} —— {preset['note']}")
    models = [m for m in (embedder, reranker) if m]

    print()
    ready = check(models)

    if args.check:
        print("\n（--check 模式，未执行下载）")
        return 0 if ready else 1

    if ready:
        print("\n全部模型已就绪，无需下载。")
        return 0

    print("\n开始下载：")
    ok = True
    for model in models:
        if _resolve_local(model) != model or model in MODELSCOPE_ALIASES:
            ok &= fetch_from_modelscope(model)
        else:
            ok &= download(model)

    print()
    check(models)
    if ok:
        print("\n✓ 完成。现在可以运行真实模型验证：")
        print(f"  python scripts/verify_backend_gpu.py --embedder {_resolve_local(embedder)}"
              + (f" --reranker {reranker}" if reranker else ""))
    else:
        print("\n✗ 部分模型未就绪，请检查网络或改用 --small 组合。")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
