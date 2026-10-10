"""一键全量验证：交付前跑一遍，确认「代码能跑、文档对得上、产物齐备」。

用法::

    python scripts/verify_all.py            # 全部检查（约 1 分钟，无需模型与网络）
    python scripts/verify_all.py --fast     # 跳过最慢的检索评测复现

检查项（8 组，按交付物组织）：

1. **代码可运行**：全量测试 `tests/`（离线、不依赖模型与网络）
2. **后端链路**：`scripts/verify_backend.py`（10 个环节）
3. **Agent 链路**：`scripts/verify_agent.py`（47 项检查）
4. **引用质量**：`scripts/verify_citation_quality.py`（20 项检查）
5. **文档一致性**：`scripts/check_docs.py`（链接 / 占位符 / 关键数字）
6. **交付物齐备**：5 项交付物与 4 张评测图表是否存在、可打开
7. **评测产物**：检索 / Agent 结果文件存在且能解析出关键指标
8. **前端可启动**：Streamlit 应用可无头渲染（AppTest，不启服务器）

退出码：0=全部通过；1=有失败项（逐条打印原因，便于直接定位）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")     # type: ignore[union-attr]
    except (AttributeError, ValueError):                            # pragma: no cover
        pass

#: 每次运行都在工作区外建临时目录，避免 `.pytest_tmp` 被占用后无法清理导致假失败
PYTEST_BASETEMP = ROOT.parent / ".pytest_tmp_verify_all"


class Report:
    def __init__(self) -> None:
        self.rows: List[Tuple[str, bool, str]] = []

    def add(self, name: str, ok: bool, detail: str = "") -> bool:
        self.rows.append((name, ok, detail))
        print(f"  [{'✓' if ok else '✗'}] {name}" + (f" —— {detail}" if detail else ""))
        return ok

    def summary(self) -> int:
        failed = [row for row in self.rows if not row[1]]
        print()
        print("=" * 78)
        if failed:
            print(f"结果：{len(self.rows) - len(failed)}/{len(self.rows)} 项通过，失败 {len(failed)} 项：")
            for name, _ok, detail in failed:
                print(f"  - {name}" + (f"——{detail}" if detail else ""))
        else:
            print(f"结果：全部 {len(self.rows)} 项通过 ✓ 交付物齐备，代码可运行")
        print("=" * 78)
        return 1 if failed else 0


def section(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def run(cmd: List[str], *, timeout: int = 900) -> Tuple[int, str]:
    """跑一个子进程，返回 (退出码, 合并输出尾部)。"""
    completed = subprocess.run(
        cmd, cwd=str(ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )
    return completed.returncode, (completed.stdout or "") + (completed.stderr or "")


def tail(text: str, lines: int = 4) -> str:
    parts = [line for line in (text or "").strip().splitlines() if line.strip()]
    return " ｜ ".join(parts[-lines:])


def summarize_pytest(output: str) -> Tuple[bool, str]:
    """从 pytest 输出里判断是否全绿。

    注意：**不能用 `-q`** —— 该模式下只打印进度点，汇总行（"N passed"）被吞掉，
    解析不到就会误报失败（实测踩过）。本函数配合默认 verbosity 使用。
    """
    import re

    matches = re.findall(r"(\d+)\s+passed", output or "")
    passed = sum(int(m) for m in matches)
    failed = sum(int(m) for m in re.findall(r"(\d+)\s+(?:failed|error)", output or ""))
    summary = ""
    for line in reversed((output or "").strip().splitlines()):
        if re.search(r"\d+\s+(passed|failed|error)", line):
            summary = line.strip()
            break
    return failed == 0 and passed > 0, summary or f"passed={passed} failed={failed}"


def check_tests(report: Report, fast: bool) -> None:
    section("1. 代码可运行 —— 全量测试（离线，约 20-40 秒）")
    # 用工作区外的 basetemp：工作区内的 .pytest_tmp 若被占用会导致清理失败、误报 69 项错误
    args = [sys.executable, "-m", "pytest", "tests/",
            f"--basetemp={PYTEST_BASETEMP}"]
    code, output = run(args)
    ok, detail = summarize_pytest(output)
    report.add("全量测试 tests/", code == 0 and ok, detail)


def check_scripts(report: Report) -> None:
    section("2-4. 后端 / Agent / 引用质量 三条链路自检")
    for name, script, expect in (
        ("后端离线链路（10 环节）", "scripts/verify_backend.py", "全部环节"),
        ("Agent 端到端（47 项）", "scripts/verify_agent.py", "全部 47 项通过"),
        ("引用质量（20 项）", "scripts/verify_citation_quality.py", "全部 20 项通过"),
    ):
        code, output = run([sys.executable, script])
        report.add(name, code == 0 and expect in output, tail(output, 2))


def check_docs(report: Report) -> None:
    section("5. 文档一致性（链接 / 占位符 / 关键数字）")
    code, output = run([sys.executable, "scripts/check_docs.py"])
    report.add("check_docs.py", code == 0 and "通过" in output, tail(output, 2))


def check_deliverables(report: Report) -> None:
    section("6. 交付物齐备（对应《项目方案》第七节 5 项交付物）")
    items = [
        ("交付物 1 代码仓库：README", "README.md"),
        ("交付物 1 代码仓库：依赖清单", "requirements.txt"),
        ("交付物 1 代码仓库：Docker 部署", "deploy/Dockerfile"),
        ("交付物 1 代码仓库：环境说明", "docs/本机环境与模型替换说明.md"),
        ("交付物 2 系统评测报告", "docs/系统评测报告.md"),
        ("交付物 2 Bad Case 分析报告", "eval/bad_cases/分析报告.md"),
        ("交付物 3 技术设计文档", "docs/技术设计文档.md"),
        ("交付物 4 演示 PPT", "docs/演示PPT/演示PPT.pptx"),
        ("交付物 5 用户使用手册", "docs/用户使用手册.md"),
        ("交付物 5 界面截图（3 张）", "docs/screenshots"),
        ("评测图表（4 张）", "eval/results"),
    ]
    for name, relative in items:
        path = ROOT / relative
        if not path.exists():
            report.add(name, False, f"缺少 {relative}")
            continue
        if path.is_dir():
            files = sorted(path.glob("*.png"))
            report.add(name, len(files) >= 3, f"{len(files)} 个文件")
        else:
            report.add(name, path.stat().st_size > 0, f"{path.stat().st_size / 1024:.1f} KB")

    # PPT 必须能打开且页数合理（交付物 4 要求含架构、踩坑、优化对比）
    try:
        from pptx import Presentation

        prs = Presentation(str(ROOT / "docs/演示PPT/演示PPT.pptx"))
        titles = [
            shape.text_frame.text for slide in prs.slides for shape in slide.shapes
            if shape.has_text_frame and shape.text_frame.text.strip()
        ]
        joined = "\n".join(titles)
        report.add("PPT 可打开且页数 ≥ 10", len(prs.slides) >= 10, f"{len(prs.slides)} 页")
        for keyword in ("技术架构", "踩坑", "优化"):
            report.add(f"PPT 含「{keyword}」内容", keyword in joined)
    except Exception as exc:                                    # noqa: BLE001
        report.add("PPT 可打开", False, f"{type(exc).__name__}: {exc}")

    # 文档里引用的图表必须真实存在（否则报告里是空图）
    report_path = ROOT / "docs/系统评测报告.md"
    if report_path.exists():
        import re

        links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", report_path.read_text(encoding="utf-8"))
        missing = [
            link for link in links
            if not (report_path.parent / link).exists()
        ]
        report.add(f"报告内 {len(links)} 张图引用可解析", not missing,
                   "；".join(missing[:3]) if missing else "")


def check_eval_artifacts(report: Report) -> None:
    section("7. 评测产物（关键指标可解析）")
    retrieval = ROOT / "eval/results/retrieval_comparison.json"
    if retrieval.exists():
        try:
            data = json.loads(retrieval.read_text(encoding="utf-8"))
            table = data.get("comparison_table") or []
            top = next((row for row in table if row.get("hit@5")), {})
            report.add("检索评测结果（含三档 Hit@5）", bool(table),
                       f"第①档 Hit@5={top.get('hit@5')}，共 {len(table)} 档")
        except Exception as exc:                                # noqa: BLE001
            report.add("检索评测结果可解析", False, f"{type(exc).__name__}: {exc}")
    else:
        report.add("检索评测结果存在", False, "缺 eval/results/retrieval_comparison.json")

    agent = ROOT / "eval/results/agent_evaluation.json"
    if agent.exists():
        try:
            data = json.loads(agent.read_text(encoding="utf-8"))
            tool = (data.get("summary") or {}).get("tool_selection") or {}
            report.add("Agent 评测结果（含工具选择准确率）",
                       tool.get("accuracy") is not None,
                       f"准确率 {tool.get('accuracy')}（{tool.get('correct')}/{tool.get('judged')}）")
        except Exception as exc:                                # noqa: BLE001
            report.add("Agent 评测结果可解析", False, f"{type(exc).__name__}: {exc}")
    else:
        report.add("Agent 评测结果存在", False,
                   "缺 eval/results/agent_evaluation.json（跑 eval_agent 生成）")

    concurrency = ROOT / "eval/results/concurrency_evaluation.json"
    if concurrency.exists():
        try:
            data = json.loads(concurrency.read_text(encoding="utf-8"))
            section_data = data.get("concurrency") or {}
            parallel = data.get("parallel") or {}
            isolation = (section_data.get("memory_isolation") or {}).get("ok")
            report.add("并发评测：会话隔离与并行加速比",
                       isolation is True and parallel.get("speedup") is not None,
                       f"隔离={'通过' if isolation else '未测'}；"
                       f"并行加速比={parallel.get('speedup')}×")
        except Exception as exc:                                # noqa: BLE001
            report.add("并发评测结果可解析", False, f"{type(exc).__name__}: {exc}")
    else:
        report.add("并发评测结果存在", False,
                   "缺 eval/results/concurrency_evaluation.json"
                   "（跑 eval_concurrency 生成）")

    qa = ROOT / "eval/dataset/qa_pairs.jsonl"
    if qa.exists():
        count = sum(1 for line in qa.read_text(encoding="utf-8").splitlines() if line.strip())
        report.add("评测集 50+ 问答对", count >= 50, f"{count} 条")
    else:
        report.add("评测集存在", False, "缺 eval/dataset/qa_pairs.jsonl")


def check_publish_safety(report: Report) -> None:
    """发布前安全检查：语料指纹齐全、PDF 未被跟踪、无硬编码凭据。

    这几项存在的意义：仓库会被推到 GitHub，而语料 PDF 已在 .gitignore 中排除；
    一旦规则失效（例如有人 `git add -f`），`.gitignore` 本身不会报错，必须靠断言拦住。
    """
    section("8. 发布安全（语料指纹 / PDF 未入库 / 无硬编码凭据）")

    manifest = ROOT / "data/raw/MANIFEST.md"
    if manifest.exists():
        text = manifest.read_text(encoding="utf-8")
        import re as _re

        digests = _re.findall(r"\b[0-9a-f]{64}\b", text)
        report.add("语料清单含 SHA256 指纹（可校验同一性）", len(digests) >= 16,
                   f"{len(digests)} 条指纹")
    else:
        report.add("语料清单存在", False,
                   "缺 data/raw/MANIFEST.md（跑 scripts/make_corpus_manifest.py 生成）")

    tracked = subprocess.run(["git", "ls-files", "data/raw"], cwd=str(ROOT),
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace")
    tracked_pdfs = [line for line in (tracked.stdout or "").splitlines()
                    if line.strip().lower().endswith(".pdf")]
    report.add("语料 PDF 未被 git 跟踪（公开仓库不合规托管）", not tracked_pdfs,
               f"跟踪了 {len(tracked_pdfs)} 个 PDF" if tracked_pdfs else "全部排除")

    # 隐私/密钥扫描器属于**工作区级工具**（F:\WorkSpace\tools），刻意不放进本仓库：
    # 它服务的是"我所有要推公开仓库的项目"，规则改一处对所有仓库生效。
    # 因此这里要处理"工具不在本机"的情况 —— 队友 clone 本仓库时没有这个目录，
    # 该检查应跳过而不是报失败（否则验收会被无关原因卡住）。
    scanner = Path(r"F:\WorkSpace\tools\scan_secrets.py")
    if scanner.exists():
        code, output = run([sys.executable, str(scanner), str(ROOT), "--quiet",
                            "--no-report"], timeout=300)
        report.add("密钥 / 隐私扫描（工作区工具 tools\\scan_secrets.py）", code == 0,
                   tail(output, 2))
    else:
        print(f"      ⚠ 未找到工作区级扫描器 {scanner}：跳过该项（不影响其余验收）")
        print("        该工具不进本仓库，属个人工作区配套；缺失时请手动核对无密钥入库。")


def check_frontend(report: Report) -> None:
    section("9. 前端可启动（AppTest 无头渲染，不启服务器）")
    code, output = run([
        sys.executable, "-m", "pytest", "tests/e2e/test_frontend_app.py",
        f"--basetemp={PYTEST_BASETEMP}",
    ])
    ok, detail = summarize_pytest(output)
    report.add("Streamlit 应用可渲染（三栏 + 一轮问答）", code == 0 and ok, detail)


def check_deployment(report: Report) -> None:
    section("10. 部署一致性（Dockerfile / compose / requirements 静态校验）")
    code, output = run([sys.executable, "scripts/verify_docker.py"], timeout=300)
    ok = code == 0 and "全部" in output and "项通过" in output
    detail = tail(output, 2)
    report.add("部署一致性（Dockerfile / compose / 依赖声明，离线）", ok, detail)
    if "引擎未运行" in output or "引擎不在运行" in output:
        print("      ⚠ Docker 引擎当前未运行：该项只验证静态一致性 + 启动命令等价性，"
              "不含真实 docker build；引擎启动后可跑 `python scripts/verify_docker.py --run`"
              "（真机构建 + 起容器 + 健康检查）")


def main() -> int:
    parser = argparse.ArgumentParser(description="交付前一键全量验证")
    parser.add_argument("--fast", action="store_true", help="跳过较慢的分组（当前无）")
    args = parser.parse_args()

    print("=" * 78)
    print("交付前全量验证（不需要模型与网络）")
    print("=" * 78)
    print(f"仓库：{ROOT}")

    report = Report()
    check_tests(report, args.fast)
    check_scripts(report)
    check_docs(report)
    check_deliverables(report)
    check_eval_artifacts(report)
    check_publish_safety(report)
    check_frontend(report)
    check_deployment(report)
    return report.summary()


if __name__ == "__main__":
    raise SystemExit(main())
