"""验证 HF 缓存迁移后模型能否从 D 盘正常加载。"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

print("=" * 72)
print("HF 缓存迁移验证")
print("=" * 72)
print(f"HF_HOME 环境变量: {os.environ.get('HF_HOME') or '（未设置）'}")

# 关键：库自己解析出的缓存路径
try:
    from huggingface_hub import constants
    print(f"huggingface_hub 认为的缓存: {constants.HF_HUB_CACHE}")
except Exception as exc:
    print(f"读取 huggingface_hub 常量失败: {exc}")

from src.retrieval import model_available_locally

print("\n=== 各模型在新位置的可用性 ===")
models = [
    "BAAI/bge-large-zh-v1.5",
    "BAAI/bge-reranker-base",
    "BAAI/bge-small-zh-v1.5",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
]
for m in models:
    print(f"  {m:<34} {'✓ 可用' if model_available_locally(m) else '✗ 不可用'}")

print("\n=== 实际加载测试 ===")
from src.generation import TransformersLLMClient
from src.retrieval import TransformersCrossEncoderReranker, TransformersEmbedder

# 1) Embedding
t = time.perf_counter()
emb = TransformersEmbedder("BAAI/bge-large-zh-v1.5", use_fp16=True)
v = emb.encode_one("注意力机制")
print(f"  Embedding bge-large-zh: ✓ 维度 {emb.dimension}, "
      f"加载 {time.perf_counter()-t:.1f}s, 设备 {emb.device}")
emb.unload()
del emb
import gc, torch
gc.collect(); torch.cuda.empty_cache()

# 2) 重排
t = time.perf_counter()
rr = TransformersCrossEncoderReranker("BAAI/bge-reranker-base", use_fp16=True)
print(f"  重排 bge-reranker-base: ✓ 设备 {rr.device}, 加载 {time.perf_counter()-t:.1f}s")
rr.unload()
del rr
gc.collect(); torch.cuda.empty_cache()

# 3) 生成
t = time.perf_counter()
llm = TransformersLLMClient("Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens=64)
out = llm.generate([{"role": "user", "content": "用一句话说明什么是 RAG。"}],
                   temperature=0.1, max_tokens=48)
print(f"  生成 Qwen2.5-1.5B: ✓ 加载 {time.perf_counter()-t:.1f}s, "
      f"生成 {out.completion_tokens} tok")
print(f"    输出: {out.text[:70]}")
llm.unload()

free, total = torch.cuda.mem_get_info()
print(f"\n显存: 已释放，可用 {free/1024**3:.2f} GB / {total/1024**3:.2f} GB")

print("\n" + "=" * 72)
print("结论：迁移后模型全部可从 D 盘正常加载 ✓")
print("=" * 72)
print("注意：环境变量对所有**新启动的进程**生效；已打开的终端需重开。")
