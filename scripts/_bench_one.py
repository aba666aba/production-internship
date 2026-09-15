"""单配置推理测速（独立进程运行，避免显存污染）。内部使用。

测量方法说明（重要）：**必须固定生成长度**。若让模型自由停止，RAG 场景下
往往只生成 10-14 个 token 就结束，此时 tok/s 被首 token 延迟（预填充）
主导，会把"长上下文预填充慢"误读成"生成速度慢"。因此这里分别测量：

- ``ttft_ms``        首 token 延迟（反映预填充 / 长上下文成本）
- ``decode_tok_per_s`` 纯解码吞吐（总耗时减去首 token 时间）

用法：python scripts/_bench_one.py <backend> <model> <短|rag>
"""
from __future__ import annotations

import json
import sys
import time

sys.path.insert(0, ".")
backend, model, scene = sys.argv[1], sys.argv[2], sys.argv[3]

SHORT = "用两句话说明 Vision Transformer 的 patch 划分方式，并解释注意力机制的复杂度。"
CONTEXT = "\n".join(
    f"[{i}] 出处：paper{i}.md 第 {i} 页\n" + "本文提出一种基于注意力机制的图像分类方法，"
    "在 ImageNet 数据集上达到 85.2% 的 Top-1 准确率。我们使用 ResNet-50 作为主干网络，"
    "并引入 BatchNormalization 加速收敛。" * 3
    for i in range(1, 6)
)
messages = (
    [{"role": "user", "content": SHORT}]
    if scene == "短"
    else [
        {"role": "system", "content": "你是严谨的科研助手，只依据给定资料作答。"},
        {"role": "user", "content": f"【资料】\n{CONTEXT}\n\n【用户问题】\n"
                                    f"逐条对比这些资料提到的数据集与主干网络，并说明用途。"},
    ]
)

from src.generation import OllamaClient, TransformersLLMClient  # noqa: E402

load_s = 0.0
if backend == "ollama":
    client = OllamaClient(model=model)
else:
    started = time.perf_counter()
    client = TransformersLLMClient(model, max_new_tokens=256)
    load_s = time.perf_counter() - started

info = client.describe()
client.generate(messages, temperature=0.1, max_tokens=16)      # 预热

# 1) 首 token 延迟（预填充成本）
started = time.perf_counter()
client.generate(messages, temperature=0.1, max_tokens=1)
ttft_ms = (time.perf_counter() - started) * 1000

# 2) 固定长度生成，算纯解码吞吐
started = time.perf_counter()
out = client.generate(messages, temperature=0.1, max_tokens=96)
elapsed = time.perf_counter() - started
decode_tokens = max(out.completion_tokens - 1, 1)
decode_s = max(elapsed - ttft_ms / 1000, 1e-6)

print("RESULT_JSON:" + json.dumps({
    "backend": backend,
    "model": model,
    "scene": scene,
    "load_seconds": round(load_s, 1),
    "load_mode": info.get("precision", "ollama-managed"),
    "prompt_tokens": out.prompt_tokens,
    "generated_tokens": out.completion_tokens,
    "total_seconds": round(elapsed, 2),
    "ttft_ms": round(ttft_ms, 1),
    "decode_tok_per_s": round(decode_tokens / decode_s, 2),
    "e2e_tok_per_s": round(out.completion_tokens / max(elapsed, 1e-6), 2),
    "sample": out.text[:50].replace("\n", " "),
}, ensure_ascii=False))
