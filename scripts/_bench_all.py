"""补齐测速：把脚本放在工作区（避免临时目录被回收），并加测 Ollama 1.5B。

测量方法：固定生成长度，分别报告首 token 延迟（预填充）与纯解码吞吐。
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"C:\Users\Lenovo\Desktop\生产实习")
BENCH_ONE = ROOT / "scripts" / "_bench_one.py"
OLLAMA = r"C:\Users\Lenovo\AppData\Local\Programs\Ollama\ollama.exe"

CONFIGS = [
    ("ollama", "qwen2.5:1.5b"),
    ("ollama", "qwen2.5:7b"),
    ("transformers", "Qwen/Qwen2.5-1.5B-Instruct"),
    # transformers 直接加载 7B 需 fp16 约 14GB，本机仅 3.2GB 可用显存，
    # 会退到 CPU 推理（实测 0.1 tok/s）。已单独测过，此处不再重复耗时。
]
SCENES = ["短", "rag"]


def free_vram():
    for m in ("qwen2.5:1.5b", "qwen2.5:7b"):
        try:
            subprocess.run([OLLAMA, "stop", m], capture_output=True, timeout=60)
        except Exception:
            pass
    time.sleep(6)


results = []
for scene in SCENES:
    print("=" * 90)
    print(f"场景 {scene}：" + ("短 Prompt" if scene == "短"
                              else "RAG 长 Prompt（含检索上下文，约 900 token）"))
    print("=" * 90)
    for backend, model in CONFIGS:
        free_vram()
        cmd = [sys.executable, str(BENCH_ONE), backend, model, scene]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=2400, cwd=str(ROOT))
        except subprocess.TimeoutExpired:
            print(f"  {backend:<13}{model.split('/')[-1]:<30} 超时（>40 分钟）")
            continue
        line = next((l for l in (proc.stdout or "").splitlines()
                     if l.startswith("RESULT_JSON:")), None)
        if not line:
            err = [l for l in (proc.stderr or "").splitlines() if l.strip()]
            tail = err[-1][:55] if err else "无输出"
            print(f"  {backend:<13}{model.split('/')[-1]:<30} 失败: {tail}")
            continue
        r = json.loads(line[len("RESULT_JSON:"):])
        results.append(r)
        print(f"  {r['backend']:<13}{r['model'].split('/')[-1]:<30}"
              f"首token {r['ttft_ms']:>7.0f}ms  解码 {r['decode_tok_per_s']:>6.1f} tok/s"
              f"  prompt {r['prompt_tokens']:>4} tok  [{r['load_mode']}]")
    print()

free_vram()
print("=" * 90)
print("汇总（每行独立进程；测前已卸载 Ollama 常驻模型；固定生成 96 token）")
print("=" * 90)
print(f"{'场景':<5}{'后端':<14}{'模型':<26}{'首token(ms)':>12}{'解码(tok/s)':>12}"
      f"{'Prompt tok':>11}{'加载s':>7}")
print("-" * 90)
for r in results:
    print(f"{r['scene']:<5}{r['backend']:<14}{r['model'].split('/')[-1]:<26}"
          f"{r['ttft_ms']:>12.0f}{r['decode_tok_per_s']:>12.1f}"
          f"{r['prompt_tokens']:>11}{r['load_seconds']:>7.1f}")

out_file = ROOT / "eval" / "results" / "llm_path_comparison.json"
out_file.parent.mkdir(parents=True, exist_ok=True)
out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n结果已写入 {out_file}")

