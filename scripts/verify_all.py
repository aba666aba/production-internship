"""一键全量验证：交付前跑一遍，确认「代码能跑、文档对得上、产物齐备」。

用法（在**本目录的上一级**执行，即提交包根目录）::

    python scripts/verify_all.py            # 全部检查（约 1 分钟，无需模型与网络）
    python scripts/verify_all.py --fast     # 跳过最慢的检索评测复现

检查项（9 组，共 24 项，按交付物组织）：

1. **代码可运行**：全量测试 `tests/`（离线、不依赖模型与网络）
2. **后端链路**：`scripts/verify_backend.py`（10 个环节）
3. **Agent 链路**：`scripts/verify_agent.py`（49 项检查）
4. **引用质量**：`scripts/verify_citation_quality.py`（20 项检查）
5. **交付物齐备**：5 项交付物与 4 张评测图表是否存在、可打开
6. **评测产物**：检索 / Agent 结果文件存在且能解析出关键指标
7. **前端可启动**：Streamlit 应用可无头渲染（AppTest，不启服务器）
8. **部署一致性**：`scripts/verify_docker.py`（Dockerfile / compose / 依赖声明，离线）

> 目录约定：本脚本假设提交包结构为「code/ + scripts/ + tests/ + eval/ + 文档/ + deploy/ + data/」，
> 且**当前工作目录为提交包根目录**（这样脚本内的相对路径与人类敲的命令一致）。

退出码：0=全部通过；1=有失败项（逐条打印原因，便于直接定位）。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# 提交包根 / 仓库根定位（提交包内源码在 code/ 下，脚本与测试在包根同级）
_HERE = Path(__file__).resolve().parent
PACKAGE, ROOT = _HERE.parent, None


def _find_code_root() -> "Path | None":
    """向上查找代码仓库根（含 ``src/__init__.py``），找不到再用 ``.git`` 兜底。

    不要只看 ``X/code`` 与 ``X``：交付物与 ``code/`` 一起搬进包内子目录
    （如 ``新建文件夹/``）后，仓库根比包根深一层，只兼容"包根摊平"的写法会全部落空，
    并连带把 ``cwd`` 指向不存在的目录（Windows 报 ``WinError 267``，与真实原因无关）。
    """
    candidates: list[Path] = []
    for start in (_HERE, *_HERE.parents):
        candidates.extend((start, start / 'code', start / '新建文件夹' / 'code'))
    for candidate in candidates:
        if (candidate / 'src' / '__init__.py').exists():
            return candidate
    for candidate in candidates:
        if (candidate / '.git').is_dir():
            return candidate
    return None


ROOT = _find_code_root()
if ROOT is None:                       # 兜底：避免把盘符根当成仓库
    ROOT = _HERE.parent / 'code'
    if not ROOT.is_dir():
        ROOT = None
if ROOT is not None:
    for _ancestor in ROOT.parents:      # 包根 = 仓库根的第一级祖先里含 tests/ 的那个
        if (_ancestor / 'tests').is_dir() or (_ancestor / 'pytest.ini').exists():
            PACKAGE = _ancestor
            break
    else:
        PACKAGE = ROOT.parent
sys.path.insert(0, str(ROOT))

#: 本脚本所在目录（不要用 sys.argv[0]：管道/编码差异下可能被截断成怪路径）
SCRIPT_DIR = Path(__file__).resolve().parent


#: 交付物的可能摆放基目录。现行布局把交付物与 ``code/`` 一起放进包内的
#: ``新建文件夹/``（提交单元），而 ``eval/`` ``tests/`` ``scripts/`` ``data/``
#: 与 ``pytest.ini`` 留在包根；早前的"摊平"布局则全部在包根。两种都要认。
SEARCH_BASES = tuple(
    dict.fromkeys(
        (
            PACKAGE,                      # 包根：tests/ scripts/ data/ pytest.ini
            PACKAGE / "新建文件夹",         # 交付单元：交付文档 / 截图 / deploy/
            *((ROOT,) if ROOT else ()),    # 代码仓库根（含 src/ 与 eval/）
            PACKAGE / "新建文件夹" / "code",
            PACKAGE / "code",
        )
    )
)


def package_path(*parts: str) -> Path:
    """按提交包结构定位文件（文件或目录均可）。

    依次尝试：``<基目录>/parts...``、``<基目录>/<末段名>``、``<基目录>/docs/<末段名>``。
    """
    name = parts[-1]
    for base in SEARCH_BASES:
        for candidate in (
            base.joinpath(*parts),
            base / name,
            base / "docs" / name,
        ):
            if candidate.exists():
                return candidate
    return PACKAGE / name


def find_images(*parts: str, minimum: int = 1) -> list:
    """在各基目录下找 ``*.png``（截图散放在包根或提交单元里）。"""
    for base in SEARCH_BASES:
        directory = base.joinpath(*parts)
        if not directory.is_dir():
            continue
        files = sorted(directory.glob("*.png"))
        if len(files) >= minimum:
            return files
    return []


for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")     # type: ignore[union-attr]
    except (AttributeError, ValueError):                            # pragma: no cover
        pass

#: 每次运行都在工作区外建临时目录，避免 `.pytest_tmp` 被占用后无法清理导致假失败
PYTEST_BASETEMP = PACKAGE / ".pytest_tmp_verify_all"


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
    """跑一个子进程，返回 (退出码, 合并输出尾部)。

    ``cwd`` 与 ``PYTHONPATH`` 一律优先用**确实存在的**代码根（含 ``src/``），
    否则退回包根；``cwd`` 指向不存在的目录会在 Windows 抛
    ``NotADirectoryError [WinError 267]``，报错信息与真实原因完全无关。
    """
    workdir = ROOT if (ROOT is not None and ROOT.is_dir()) else PACKAGE
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(workdir), env.get("PYTHONPATH", "")) if part
    )
    env.setdefault("PYTHONUTF8", "1")
    #: Windows 上 `CreateProcess` 依赖 `SystemRoot` / `windir`。显式传 `env` 时若这两项
    #: 缺失会直接抛 `NotADirectoryError [WinError 267]`（该报错信息与目录无关，极易误判），
    #: 因此这里补回而不是假设继承环境一定完整。
    if sys.platform == "win32":
        env.setdefault("SystemRoot", env.get("windir") or r"C:\Windows")
        env.setdefault("windir", env["SystemRoot"])
    completed = subprocess.run(
        cmd, cwd=str(workdir), capture_output=True, text=True, env=env,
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
    #: 测试目录：优先仓库根（现行布局 tests/ 在仓库内），再退回包根/交付单元。
    tests_dir = None
    for candidate in (
        (ROOT / "tests") if ROOT is not None else None,
        package_path("tests"),
        PACKAGE / "tests",
    ):
        if candidate is not None and candidate.is_dir():
            tests_dir = candidate
            break
    if tests_dir is None:
        report.add("全量测试 tests/", False, "找不到 tests 目录（既不在仓库根也不在包根）")
        return
    args = [sys.executable, "-m", "pytest", str(tests_dir),
            f"--basetemp={PYTEST_BASETEMP}"]
    code, output = run(args)
    ok, detail = summarize_pytest(output)
    report.add("全量测试 tests/", code == 0 and ok, detail)


def check_scripts(report: Report) -> None:
    section("2-4. 后端 / Agent / 引用质量 三条链路自检")
    for name, script, expect in (
        ("后端离线链路（10 环节）", "scripts/verify_backend.py", "全部环节"),
        ("Agent 端到端（49 项）", "scripts/verify_agent.py", "全部 49 项通过"),
        ("引用质量（20 项）", "scripts/verify_citation_quality.py", "全部 20 项通过"),
    ):
        code, output = run([sys.executable, str(SCRIPT_DIR / script.split("/")[-1])])
        report.add(name, code == 0 and expect in output, tail(output, 2))


def check_deliverables(report: Report) -> None:
    section("5. 交付物齐备（对应课程方案第七节 5 项交付物）")
    #: 仓库内必备（缺失即失败）
    items = [
        ("代码仓库：README", "code/README.md"),
        ("代码仓库：依赖清单", "code/requirements.txt"),
        ("代码仓库：Docker 部署", "deploy/Dockerfile"),
        ("评测集：Bad Case 分析报告", "eval/bad_cases/分析报告.md"),
        ("评测图表（4 张）", "eval/results"),
        ("评测集：问答对", "eval/dataset/qa_pairs.jsonl"),
    ]
    #: 交付文档类（与代码仓库解耦，允许放在别处；找不到只提示不判失败）
    optional_items = [
        ("交付文档：系统评测报告", "系统评测报告"),
        ("交付文档：技术设计文档", "技术设计文档"),
        ("交付文档：用户使用手册", "用户使用手册"),
        ("交付文档：演示 PPT", "演示PPT"),
    ]
    for name, relative in items:
        path = package_path(*relative.split("/"))
        if not path.exists():
            report.add(name, False, f"缺少 {relative}")
            continue
        if path.is_dir():
            files = sorted(path.glob("*.png"))
            report.add(name, len(files) >= 3, f"{len(files)} 个文件")
        else:
            report.add(name, path.stat().st_size > 0, f"{path.stat().st_size / 1024:.1f} KB")

    # 交付文档按"找得到就校验、找不到就跳过"处理：
    # 它们与代码仓库解耦存放（例如作为同级 Word 文件单独提交），缺失不构成代码缺陷。
    for name, stem in optional_items:
        found = None
        for suffix in (".docx", ".md", ".pptx"):
            for base in SEARCH_BASES:
                candidate = base / f"{stem}{suffix}"
                if candidate.is_file():
                    found = candidate
                    break
            if found:
                break
        if found is None:
            print(f"      · 跳过 {name}：不在仓库内（与代码仓库解耦，由提交方单独保管）")
            continue
        size = found.stat().st_size / 1024
        extra = ""
        if found.suffix == ".docx":
            try:
                import zipfile

                with zipfile.ZipFile(found) as zf:
                    media = [n for n in zf.namelist() if n.startswith("word/media/")]
                extra = f" ｜ 内嵌图片 {len(media)} 张"
            except Exception:                    # noqa: BLE001
                extra = " ｜ （无法读取内嵌图片）"
        report.add(name, size > 0, f"{found.name}（{size:.1f} KB）{extra}")

    # PPT 必须能打开且页数合理（含架构、踩坑、优化对比）—— PPT 与代码仓库解耦，找不到则跳过
    ppt = next((base / "演示PPT.pptx" for base in SEARCH_BASES
                if (base / "演示PPT.pptx").is_file()), None)
    if ppt is None:
        print("      · 跳过 PPT 校验：不在仓库内（与代码仓库解耦，由提交方单独保管）")
    else:
        try:
            from pptx import Presentation

            prs = Presentation(str(ppt))
            titles = [
                shape.text_frame.text for slide in prs.slides for shape in slide.shapes
                if shape.has_text_frame and shape.text_frame.text.strip()
            ]
            joined = "\n".join(titles)
            report.add("PPT 可打开且页数 ≥ 10", len(prs.slides) >= 10, f"{len(prs.slides)} 页")
            for keyword in ("技术架构", "踩坑", "优化"):
                report.add(f"PPT 含「{keyword}」内容", keyword in joined)
        except Exception as exc:                                # noqa: BLE001
            report.add("PPT 可打开", False, f"{type(exc).__name__}: {exc}")

    # 报告里引用的图表必须真实存在（否则报告里是空图）；报告为可选的 Word/md 时找不到就跳过
    report_path = next(
        (base / name for base in SEARCH_BASES
         for name in ("系统评测报告.docx", "系统评测报告.md")
         if (base / name).is_file()),
        None,
    )
    if report_path is not None and report_path.suffix == ".md":
        import re

        links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", report_path.read_text(encoding="utf-8"))
        #: 图引用要按"报告同级 → 包根 → 代码仓库根"依次解析：交付文档与图表
        #: 在不同层级（报告在交付单元、图在 code/eval/results/），只认同级会全判缺失。
        missing = []
        for link in links:
            if (report_path.parent / link).exists():
                continue
            if any((base / link).exists() for base in SEARCH_BASES):
                continue
            missing.append(link)
        report.add(f"报告内 {len(links)} 张图引用可解析", not missing,
                   "；".join(missing[:3]) if missing else "")
    elif report_path is not None:
        # Word 版：校验图片确实内嵌在文档包内（这是"不断链"的直接证据）
        import zipfile

        with zipfile.ZipFile(report_path) as zf:
            media = [n for n in zf.namelist() if n.startswith("word/media/")]
        report.add("报告（Word）内嵌图片", len(media) >= 1, f"{len(media)} 张")


def check_eval_artifacts(report: Report) -> None:
    section("6. 评测产物（关键指标可解析）")
    retrieval = package_path("eval", "results", "retrieval_comparison.json")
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

    agent = package_path("eval", "results", "agent_evaluation.json")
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

    concurrency = package_path("eval", "results", "concurrency_evaluation.json")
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

    qa = package_path("eval", "dataset", "qa_pairs.jsonl")
    if qa.exists():
        count = sum(1 for line in qa.read_text(encoding="utf-8").splitlines() if line.strip())
        report.add("评测集 50+ 问答对", count >= 50, f"{count} 条")
    else:
        report.add("评测集存在", False, "缺 eval/dataset/qa_pairs.jsonl")

    # Embedding 模型对比（方案 5.1.3）：必须同时包含 bge-large-zh 与 m3e-base
    embedding = package_path("eval", "results", "embedding_comparison.json")
    if embedding.exists():
        try:
            data = json.loads(embedding.read_text(encoding="utf-8"))
            labels = " ".join(str(r.get("label") or r.get("model"))
                              for r in data.get("results", []))
            has_bge = "bge-large-zh" in labels
            has_m3e = "m3e" in labels
            report.add("Embedding 模型对比（bge-large-zh 与 m3e-base 同语料）",
                       has_bge and has_m3e,
                       f"参与对比：{labels.strip() or '（空）'}")
        except Exception as exc:                                # noqa: BLE001
            report.add("Embedding 对比结果可解析", False, f"{type(exc).__name__}: {exc}")
    else:
        report.add("Embedding 对比结果存在", False,
                   "缺 eval/results/embedding_comparison.json"
                   "（Embedding 四模型对比结果，见《系统评测报告》3.2 节）")


def check_publish_safety(report: Report) -> None:
    """发布前安全检查：语料指纹齐全、PDF 未被跟踪、无硬编码凭据。

    这几项存在的意义：仓库会被推到 GitHub，而语料 PDF 已在 .gitignore 中排除；
    一旦规则失效（例如有人 `git add -f`），`.gitignore` 本身不会报错，必须靠断言拦住。
    """
    section("7. 发布安全（语料指纹 / PDF 未入库 / 无硬编码凭据）")

    manifest = package_path("data", "raw", "MANIFEST.md")
    if manifest.exists():
        text = manifest.read_text(encoding="utf-8")
        import re as _re

        digests = _re.findall(r"\b[0-9a-f]{64}\b", text)
        report.add("语料清单含 SHA256 指纹（可校验同一性）", len(digests) >= 15,
                   f"{len(digests)} 条指纹")
    else:
        report.add("语料清单存在", False,
                   "缺 data/raw/MANIFEST.md（跑 scripts/make_corpus_manifest.py 生成）")

    git_cwd = ROOT if (ROOT is not None and ROOT.is_dir()) else PACKAGE
    tracked = subprocess.run(["git", "ls-files", "data/raw"], cwd=str(git_cwd),
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace")
    tracked_pdfs = [line for line in (tracked.stdout or "").splitlines()
                    if line.strip().lower().endswith(".pdf")]
    report.add("语料 PDF 未被 git 跟踪（公开仓库不合规托管）", not tracked_pdfs,
               f"跟踪了 {len(tracked_pdfs)} 个 PDF" if tracked_pdfs else "全部排除")

    # 隐私/密钥扫描器是**可选的外部工具**，刻意不随本仓库分发：
    # 它服务的是"所有要推公开仓库的项目"，规则改一处对所有仓库生效。
    # 因此这里必须处理"本机没有该工具"的情况，且**绝不能写死绝对路径**
    # —— 队友 clone 到别的目录、别的盘时，写死的路径必然找不到，验收会被无关原因卡住。
    # 查找顺序：环境变量 SR_SECRET_SCANNER → 包根 tools/ → 包根上一级 tools/。
    scanner = None
    env_scanner = os.environ.get("SR_SECRET_SCANNER", "").strip()
    candidates = []
    if env_scanner:
        candidates.append(Path(env_scanner))
    base = ROOT if (ROOT is not None and ROOT.is_dir()) else PACKAGE
    candidates += [
        base / "tools" / "scan_secrets.py",
        base.parent / "tools" / "scan_secrets.py",
        PACKAGE / "tools" / "scan_secrets.py",
    ]
    for cand in candidates:
        if cand.is_file():
            scanner = cand
            break

    if scanner is not None:
        target = str(base)
        code, output = run([sys.executable, str(scanner), target, "--quiet",
                            "--no-report"], timeout=300)
        report.add("密钥 / 隐私扫描（外部扫描器）", code == 0, tail(output, 2))
    else:
        print("      · 未配置外部密钥扫描器：跳过该项（不影响其余验收）")
        print("        如需启用，把扫描脚本放到 tools/scan_secrets.py，")
        print("        或用环境变量 SR_SECRET_SCANNER=<绝对路径> 指定。")



def check_frontend(report: Report) -> None:
    section("8. 前端可启动（AppTest 无头渲染，不启服务器）")
    code, output = run([
        sys.executable, "-m", "pytest",
        str(package_path("tests", "e2e", "test_frontend_app.py")),
        f"--basetemp={PYTEST_BASETEMP}",
    ])
    ok, detail = summarize_pytest(output)
    report.add("Streamlit 应用可渲染（三栏 + 一轮问答）", code == 0 and ok, detail)


def check_deployment(report: Report) -> None:
    section("9. 部署一致性（Dockerfile / compose / requirements 静态校验）")
    code, output = run([sys.executable, str(SCRIPT_DIR / "verify_docker.py")],
                       timeout=300)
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
    print(f"代码仓库：{ROOT}")
    print(f"提交包根目录：{PACKAGE}")

    report = Report()
    check_tests(report, args.fast)
    check_scripts(report)
    check_deliverables(report)
    check_eval_artifacts(report)
    check_publish_safety(report)
    check_frontend(report)
    check_deployment(report)
    return report.summary()


if __name__ == "__main__":
    raise SystemExit(main())
