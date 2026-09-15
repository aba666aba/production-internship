"""先用国内镜像拉 Qwen2.5 模型（快），再拉 Ollama 安装包（慢，走 ghproxy.net）。

背景：ollama.com 实际跳转到 GitHub 资产，国内直连 0.32 MB/s；
      hf-mirror.com 实测 36-42 MB/s。因此优先用镜像拿模型，
      让"系统到底会不会答题"这件事尽快有真实数据。
"""
from __future__ import annotations

import os
import sys
import time
import urllib.request
from pathlib import Path

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

ROOT = Path(__file__).resolve().parents[2] if "__file__" in dir() else Path.cwd()
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

#: 需要拉取的本地生成模型。
#: 注意：4GB 显存下 3B 及以上会因超出显存走分层推理，速度降到 0.5 tok/s（实测），
#: 因此默认只拉 1.5B —— 它能整模型驻留显存，达 18-22 tok/s。
#: 7B 仅在显存 ≥ 8GB、或愿意接受慢速时使用。
MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",
]

OLLAMA_URL = ("https://ghproxy.net/https://github.com/ollama/ollama/"
              "releases/download/v0.34.0/OllamaSetup.exe")


def human(n: float) -> str:
    return f"{n / 1024 / 1024:.1f} MB"


def _needed_files(model: str) -> list[tuple[str, int]]:
    from huggingface_hub import hf_hub_download

    print("=" * 78)
    print("第一步：从 hf-mirror.com 拉取 Qwen2.5 模型")
    print("=" * 78)

    for model in MODELS:
        print(f"\n模型：{model}")
        try:
            files = _needed_files(model)
        except Exception as exc:
            print(f"  ✗ 列取文件失败：{type(exc).__name__}: {exc}")
            continue

        total_bytes = sum(f[1] for f in files)
        print(f"  待下载 {len(files)} 个文件，合计 {human(total_bytes)}")
        started = time.perf_counter()
        done = 0
        for name, size in files:
            try:
                hf_hub_download(model, name, etag_timeout=60)
                done += size
                pct = done / max(total_bytes, 1) * 100
                speed = done / max(time.perf_counter() - started, 1e-6) / 1024 / 1024
                print(f"    [{pct:5.1f}%] {name[:52]:<54} {speed:5.1f} MB/s")
            except Exception as exc:
                print(f"    ✗ {name}: {type(exc).__name__}")
        elapsed = time.perf_counter() - started
        print(f"  ✓ {model} 完成：{human(done)}，{elapsed:.0f}s "
              f"（平均 {done / max(elapsed, 1e-6) / 1024 / 1024:.1f} MB/s）")


def download_models() -> None:
    """从 hf-mirror.com 拉取 Qwen2.5 模型权重。"""
    from huggingface_hub import hf_hub_download

    print("=" * 78)
    print("第一步：从 hf-mirror.com 拉取 Qwen2.5 模型")
    print("=" * 78)

    for model in MODELS:
        print(f"\n模型：{model}")
        try:
            files = _needed_files(model)
        except Exception as exc:
            print(f"  ✗ 列取文件失败：{type(exc).__name__}: {exc}")
            continue

        total_bytes = sum(f[1] for f in files)
        print(f"  待下载 {len(files)} 个文件，合计 {human(total_bytes)}")
        started = time.perf_counter()
        done = 0
        for name, size in files:
            try:
                hf_hub_download(model, name, etag_timeout=60)
                done += size
                pct = done / max(total_bytes, 1) * 100
                speed = done / max(time.perf_counter() - started, 1e-6) / 1024 / 1024
                print(f"    [{pct:5.1f}%] {name[:52]:<54} {speed:5.1f} MB/s")
            except Exception as exc:
                print(f"    ✗ {name}: {type(exc).__name__}")
        elapsed = time.perf_counter() - started
        print(f"  ✓ {model} 完成：{human(done)}，{elapsed:.0f}s "
              f"（平均 {done / max(elapsed, 1e-6) / 1024 / 1024:.1f} MB/s）")


def _needed_files(model: str) -> list[tuple[str, int]]:
    """列出推理必需文件（跳过文档、图片与其它框架格式）。"""
    import json

    url = f"https://hf-mirror.com/api/models/{model}?blobs=true"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    data = json.load(urllib.request.urlopen(req, timeout=30))
    skip = (".md", ".png", ".jpg", ".gif", ".pkl", ".h5", ".msgpack",
            ".onnx", ".gitattributes", ".pt")
    files = [(s["rfilename"], s.get("size") or 0) for s in data.get("siblings", [])
             if not s["rfilename"].endswith(skip) and not s["rfilename"].startswith(".")]
    if any(f[0].endswith(".safetensors") for f in files):
        files = [f for f in files
                 if not f[0].endswith((".bin", ".pkl", ".h5", ".msgpack"))]
    return files


def download_ollama() -> None:
    print("\n" + "=" * 78)
    print("第二步：从 ghproxy.net 拉取 Ollama 安装包（v0.34.0）")
    print("=" * 78)
    out = Path(os.environ.get("TEMP", ".")) / "OllamaSetup.exe"
    if out.exists():
        out.unlink()

    req = urllib.request.Request(OLLAMA_URL, headers={"User-Agent": UA})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            print(f"  总大小 {human(total)}")
            done = 0
            last_report = 0.0
            with out.open("wb") as handle:
                while True:
                    chunk = resp.read(1024 * 512)
                    if not chunk:
                        break
                    handle.write(chunk)
                    done += len(chunk)
                    now = time.perf_counter()
                    if now - last_report >= 10:
                        last_report = now
                        speed = done / (now - started) / 1024 / 1024
                        eta = (total - done) / max(speed, 0.01) / 1024 / 1024 / 60
                        print(f"    [{done / max(total, 1) * 100:5.1f}%] "
                              f"{human(done)}  {speed:5.2f} MB/s  剩余 {eta:.1f} 分钟")
    except Exception as exc:
        print(f"  ✗ 下载失败：{type(exc).__name__}: {exc}")
        return

    elapsed = time.perf_counter() - started
    size = out.stat().st_size
    print(f"  ✓ 完成：{human(size)}，{elapsed:.0f}s "
          f"（平均 {size / max(elapsed, 1e-6) / 1024 / 1024:.2f} MB/s）")
    print(f"  安装包位置：{out}")


if __name__ == "__main__":
    download_models()
    download_ollama()
    print("\n全部完成。")
