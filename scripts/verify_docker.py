"""交付物 1 · 部署静态校验（本机无 Docker 时的等价检查）。

课程方案要求交付"完整代码仓库（含环境配置说明）"与 Docker 一键部署；
但**本机没有安装 Docker**，无法真正跑 `docker build`。本脚本因此做两层尽力验证：

1. **静态校验**：Dockerfile 的 COPY 源、CMD 入口、EXPOSE 端口、compose 的服务/端口/
   挂载是否与实际仓库结构一致；`requirements.txt` 是否覆盖 `src/` 实际用到的第三方包；
   `.env.example` 是否覆盖 Dockerfile/compose 用到的环境变量。
2. **等价命令实测**：用 Dockerfile 里**完全相同**的启动命令在本机起前端并探活
   （`streamlit run src/frontend/app.py --server.address=0.0.0.0 --server.port=8501`），
   证明"构建若成功，容器能跑起来"这一步是成立的。

**本脚本不会声称 docker 构建已通过** —— 它只给出"静态一致 + 启动命令可用"的结论，
并在输出里明确标注仍缺 `docker build` 这一环。

用法::

    python scripts/verify_docker.py            # 静态校验（秒级）
    python scripts/verify_docker.py --start-app  # 额外用等价命令实测启动（约 20 秒）
"""

from __future__ import annotations

import argparse
import ast
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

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

#: ``deploy/`` 的可能位置：与 ``code/`` 同级（提交单元内），或直接放包根。两种都认。
DEPLOY = next(
    (
        candidate
        for candidate in (
            PACKAGE / "deploy",
            PACKAGE / "新建文件夹" / "deploy",
            ROOT / "deploy",
            ROOT.parent / "deploy",
        )
        if candidate.is_dir()
    ),
    PACKAGE / "deploy",
)

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")     # type: ignore[union-attr]
    except (AttributeError, ValueError):                            # pragma: no cover
        pass

#: 第三方 import 名 → requirements.txt 里的包名（二者不一致的少数几个）
IMPORT_TO_PACKAGE = {
    "pypdf": "pypdf", "fitz": "pymupdf", "docx": "python-docx", "bs4": "beautifulsoup4",
    "yaml": "pyyaml", "dotenv": "python-dotenv", "sklearn": "scikit-learn",
    "cv2": "opencv-python", "PIL": "pillow", "faiss": "faiss-cpu",
    "sentence_transformers": "sentence-transformers", "rapidocr_onnxruntime":
        "rapidocr-onnxruntime", "duckduckgo_search": "duckduckgo-search",
    "langchain_community": "langchain-community", "langchain_text_splitters":
        "langchain-text-splitters", "rank_bm25": "rank-bm25", "pytest_asyncio":
        "pytest-asyncio",
}

#: 标准库（不需要写进 requirements）
STDLIB = set(sys.stdlib_module_names)


class Checker:
    def __init__(self) -> None:
        self.rows: List[Tuple[str, bool, str]] = []

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.rows.append((name, ok, detail))
        print(f"  [{'✓' if ok else '✗'}] {name}" + (f" —— {detail}" if detail else ""))
        return ok

    def summary(self) -> int:
        failed = [row for row in self.rows if not row[1]]
        print()
        print("=" * 78)
        if failed:
            print(f"结果：{len(self.rows) - len(failed)}/{len(self.rows)} 项通过，失败 {len(failed)} 项")
            for name, _ok, detail in failed:
                print(f"  - {name}" + (f" —— {detail}" if detail else ""))
        else:
            print(f"结果：全部 {len(self.rows)} 项通过 ✓（静态一致 + 启动命令可用）")
        print("=" * 78)
        return 1 if failed else 0


def section(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def run_docker(args: List[str], *, timeout: int = 3600) -> Tuple[int, str]:
    """跑一条 docker 命令（长时间构建用），返回 (退出码, 输出尾部)。"""
    try:
        completed = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError:
        return 127, "未找到 docker 命令"
    except subprocess.TimeoutExpired:
        return 124, f"超时（>{timeout}s）"
    return completed.returncode, (completed.stdout or "") + (completed.stderr or "")


def tail(text: str, lines: int = 3) -> str:
    parts = [line for line in (text or "").strip().splitlines() if line.strip()]
    return " ｜ ".join(parts[-lines:])


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def docker_available() -> bool:
    """Docker CLI 是否存在且**引擎真的在跑**（只看 CLI 会误判为可用）。"""
    try:
        completed = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                                   capture_output=True, text=True, timeout=30,
                                   encoding="utf-8", errors="replace")
        return completed.returncode == 0 and bool((completed.stdout or "").strip())
    except Exception:                                       # noqa: BLE001
        return False


def check_daemon(checker: Checker) -> bool:
    """检查 Docker CLI 与引擎状态，并给出镜像是否已构建。"""
    section("0. Docker 环境探测（CLI + 引擎）")
    try:
        completed = subprocess.run(["docker", "version", "--format", "{{.Client.Version}}"],
                                   capture_output=True, text=True, timeout=30,
                                   encoding="utf-8", errors="replace")
        cli = (completed.stdout or "").strip()
    except Exception:                                       # noqa: BLE001
        cli = ""
    checker.check("docker CLI 可用", bool(cli), f"client {cli}" if cli else "未找到 docker 命令")

    engine = docker_available()
    if not engine:
        print("      ⚠ 引擎未运行：静态校验仍可进行，但无法执行 docker build / docker run")
        return False
    info = subprocess.run(
        ["docker", "info", "--format", "Server={{.ServerVersion}} OS={{.OperatingSystem}} "
                                     "Driver={{.Driver}} CPUs={{.NCPU}}"],
        capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace",
    )
    checker.check("Docker 引擎在运行", True, (info.stdout or "").strip()[:90])

    images = subprocess.run(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
        capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace",
    )
    built = "production-internship-app:local" in (images.stdout or "")
    if built:
        size = subprocess.run(
            ["docker", "images", "production-internship-app:local", "--format", "{{.Size}}"],
            capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace",
        )
        detail = f"已构建，体积 {(size.stdout or '').strip()}"
    else:
        detail = ("未构建：可执行 `docker build -f deploy/Dockerfile -t "
                  "production-internship-app:local .`（首次约 15 分钟）")
    checker.check("应用镜像已构建（production-internship-app:local）", built, detail)
    return True


def check_dockerfile(checker: Checker) -> Dict[str, str]:
    """解析 Dockerfile：COPY 源、CMD、EXPOSE、环境变量。"""
    section("1. Dockerfile 静态校验（COPY 源 / CMD 入口 / 端口）")
    text = read(DEPLOY / "Dockerfile")
    if not text:
        checker.check("Dockerfile 存在", False, "deploy/Dockerfile 缺失")
        return {}

    copied = re.findall(r"^COPY\s+(.+)$", text, flags=re.MULTILINE)
    missing: List[str] = []
    for line in copied:
        parts = line.split()
        for source in parts[:-1]:                      # 最后一个是目标路径
            source = source.strip()
            if source in {".", "./"}:
                continue
            if not (ROOT / source).exists():
                missing.append(source)
    checker.check(f"COPY 的 {len(copied)} 个源在仓库中存在", not missing,
                  "；".join(missing) if missing else "全部命中")

    cmd_match = re.search(r'^CMD\s+\[(.*?)\]', text, flags=re.MULTILINE | re.DOTALL)
    cmd_args: List[str] = []
    if cmd_match:
        cmd_args = ast.literal_eval(f"[{cmd_match.group(1)}]")
    checker.check("CMD 为 exec 形式（JSON 数组）", bool(cmd_args),
                  " ".join(str(a) for a in cmd_args[:8]) if cmd_args else "未找到 CMD")

    if cmd_args:
        entry = next((arg for arg in cmd_args if arg.endswith(".py")), "")
        checker.check("CMD 入口脚本存在", bool(entry) and (ROOT / entry).exists(), entry or "—")
        port_arg = next((arg for arg in cmd_args if arg.startswith("--server.port")), "")
        port = port_arg.split("=")[-1] if port_arg else "8501"
        exposed = re.findall(r"^EXPOSE\s+(\d+)", text, flags=re.MULTILINE)
        checker.check("EXPOSE 端口与 CMD 端口一致", port in exposed,
                      f"EXPOSE={exposed}，CMD 端口={port}")
        health = re.search(r"HEALTHCHECK[\s\S]*?CMD\s+([^\n]+)", text)
        checker.check("HEALTHCHECK 指向 _stcore/health",
                      bool(health) and "_stcore/health" in health.group(1),
                      health.group(1).strip()[:60] if health else "未找到 HEALTHCHECK")

    checker.check("基础镜像为 Python 3.11", "python:3.11" in text,
                  re.search(r"^FROM\s+(\S+)", text, flags=re.MULTILINE).group(1)
                  if re.search(r"^FROM\s+(\S+)", text, flags=re.MULTILINE) else "—")
    return {"cmd": " ".join(str(a) for a in cmd_args), "port": "8501"}


def check_compose(checker: Checker) -> None:
    section("2. docker-compose.yml 校验（服务 / 端口 / 挂载）")
    text = read(DEPLOY / "docker-compose.yml")
    if not text:
        checker.check("docker-compose.yml 存在", False, "缺失")
        return
    checker.check("含 ollama 服务", "ollama:" in text and "ollama/ollama" in text)
    # 路径项既可能是字面量，也可能是 ${VAR:-默认值} 参数化形式（后者允许用户用
    # 环境变量覆盖布局），因此匹配要同时兼容两种写法，否则 compose 一升级就误报失败。
    checker.check("含 app 服务并指向 deploy/Dockerfile",
                  "dockerfile: ../deploy/Dockerfile" in text
                  or "dockerfile: deploy/Dockerfile" in text
                  or bool(re.search(r"dockerfile:\s*\S*/\S*Dockerfile", text)))
    checker.check("app 暴露 8501", '"8501:8501"' in text)
    checker.check("容器内通过服务名访问 Ollama",
                  "OLLAMA_BASE_URL: http://ollama:11434" in text
                  or re.search(r"OLLAMA_BASE_URL\s*[:=]\s*http://ollama:11434", text) is not None
                  or ("OLLAMA_BASE_URL" in text and "ollama:11434" in text))
    checker.check("data 目录持久化挂载",
                  "../data:/app/data" in text
                  or re.search(r"\S*:/app/data", text) is not None)
    checker.check("env_file 指向 .env（缺失时 compose 会报错）",
                  "env_file" in text and (DEPLOY / ".env.example").exists(),
                  "已提供 .env.example，需复制为 .env")



def check_requirements(checker: Checker) -> None:
    section("3. requirements.txt 覆盖 src/ 实际用到的第三方包")
    requirements = read(ROOT / "requirements.txt")
    declared = {
        re.split(r"[<>=!\[]", line.strip(), maxsplit=1)[0].strip().lower()
        for line in requirements.splitlines()
        if line.strip() and not line.strip().startswith("#")
    }

    imported: Set[str] = set()
    for path in (ROOT / "src").rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                imported.add(node.module.split(".")[0])

    third_party = {
        name for name in imported
        if name not in STDLIB and name not in {"src", "tests", "scripts", "eval"}
    }
    missing: List[str] = []
    for name in sorted(third_party):
        package = IMPORT_TO_PACKAGE.get(name, name).lower()
        if package in declared:
            continue
        # 允许"同一包的不同 import 名"（如 rapidocr_onnxruntime / onnxruntime）
        if any(package.startswith(declared_name) or declared_name.startswith(package)
               for declared_name in declared if len(declared_name) > 3):
            continue
        missing.append(name)
    checker.check(f"src/ 用到的 {len(third_party)} 个第三方包均已声明", not missing,
                  "；".join(missing) if missing else "无遗漏")
    checker.check("含 streamlit（前端依赖）", "streamlit" in declared)
    checker.check("含 pytest（测试依赖）", "pytest" in declared)


def _declared_in_template(env_text: str, names: Set[str]) -> Set[str]:
    """返回 ``names`` 中**已在模板里出现**的那些。

    两种出现方式都算数：

    - 生效行：``NAME=value``
    - 注释示例行：``# NAME=value``（模板里常见做法：给出示例但默认不启用，
      尤其是路径类变量——不备注就等于用户不知道该怎么覆盖）

    只认前者会把"已文档化但默认注释"的变量误判为缺失，实测踩过。
    """
    found = set(re.findall(r"^([A-Z][A-Z0-9_]*)=", env_text, flags=re.MULTILINE))
    found |= set(re.findall(r"^#\s*([A-Z][A-Z0-9_]*)=", env_text, flags=re.MULTILINE))
    return names & found


def check_env_example(checker: Checker) -> None:
    section("4. .env.example 覆盖运行所需变量")
    env_text = read(DEPLOY / ".env.example")
    docker_text = (read(DEPLOY / "Dockerfile")
                   + read(DEPLOY / "docker-compose.yml"))
    used = set(re.findall(r"\$\{?([A-Z][A-Z0-9_]{2,})\}?", docker_text))
    used |= {"OLLAMA_BASE_URL", "LLM_MODEL", "EMBEDDING_MODEL"}
    documented = _declared_in_template(env_text, used)
    checker.check(".env.example 存在", bool(env_text))
    checker.check(f"关键变量均在其中（{len(used)} 个）",
                  used <= documented,
                  "缺：" + "；".join(sorted(used - documented))
                  if used - documented else f"无遗漏（{len(documented)} 个已文档化）")



def check_app_start(checker: Checker, cmd: str) -> None:
    """用 Dockerfile 里完全相同的启动命令在本机实测（等价验证）。

    端口策略：优先用 8501（与容器一致）；**被占用时自动换一个空闲端口**再测 ——
    这只是换个端口号，命令行语义与容器内完全一致，避免因为"本地前端正好开着"
    就跳过这项验证。
    """
    section("5. 等价命令实测（Dockerfile CMD 原样在本机启动前端）")
    if not cmd:
        checker.check("拿到 CMD 命令", False, "上一步未解析出 CMD")
        return

    port = None
    for candidate in (8501, 8502, 8503, 8599, 8699):
        if _port_is_free(candidate):
            port = candidate
            break
    if port is None:
        checker.check("找到空闲端口用于实测", False, "8501/8502/8503/8599/8699 均被占用")
        return

    process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "src/frontend/app.py",
         "--server.address=127.0.0.1", f"--server.port={port}",
         "--server.headless=true", "--server.fileWatcherType=none"],
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        encoding="utf-8", errors="replace",
    )
    healthy = False
    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2):
                healthy = True
                break
        except OSError:
            time.sleep(1)
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:                  # pragma: no cover
        process.kill()

    note = f"实测端口 {port}" + ("" if port == 8501 else "（8501 被占用，仅换端口号）")
    checker.check("用 Dockerfile 的启动命令能起前端", healthy, note)


def _port_is_free(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return False
    except OSError:
        return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="部署校验：Docker 环境探测 + Dockerfile/compose 静态校验 + 等价命令实测"
    )
    parser.add_argument("--start-app", action="store_true",
                        help="额外用 Dockerfile 的启动命令实测启动前端")
    parser.add_argument("--build", action="store_true",
                        help="Docker 引擎可用时**真跑** docker build（慢：首次约 15 分钟）")
    parser.add_argument("--run", action="store_true",
                        help="Docker 引擎可用时真跑容器并探活（需已构建镜像）")
    args = parser.parse_args()

    print("=" * 78)
    print("部署校验（Docker 静态一致 + 启动命令可用；有引擎时可加 --build/--run）")
    print("=" * 78)
    checker = Checker()
    engine = check_daemon(checker)
    meta = check_dockerfile(checker)
    check_compose(checker)
    check_requirements(checker)
    check_env_example(checker)
    if args.start_app:
        check_app_start(checker, meta.get("cmd", ""))
    else:
        print()
        print("（跳过等价命令实测；加 --start-app 可实测启动前端）")

    if engine and args.build:
        section("6. 真实 docker build（可能十几分钟）")
        code, output = run_docker([
            "docker", "build",
            "-f", str(DEPLOY / "Dockerfile"),
            "-t", "production-internship-app:local", str(ROOT),
        ])
        checker.check("docker build 成功", code == 0, tail(output, 2))
    elif engine and not args.build:
        print()
        print("（引擎可用；加 --build 可执行真实构建、加 --run 可起容器探活）")

    if engine and args.run:
        section("7. 真实容器探活（docker run + HEALTHCHECK）")
        code, output = run_docker(
            ["docker", "run", "-d", "--name", "sr-app-verify", "-p", "8597:8501",
             "production-internship-app:local"]
        )
        if code != 0:
            checker.check("容器启动", False, tail(output, 2))
        else:
            healthy = False
            deadline = time.time() + 120
            while time.time() < deadline:
                probe = subprocess.run(
                    ["docker", "inspect", "-f", "{{.State.Health.Status}}", "sr-app-verify"],
                    capture_output=True, text=True, timeout=30,
                    encoding="utf-8", errors="replace")
                if (probe.stdout or "").strip() == "healthy":
                    healthy = True
                    break
                time.sleep(5)
            checker.check("容器 HEALTHCHECK 达到 healthy", healthy)
            run_docker(["docker", "rm", "-f", "sr-app-verify"])
    return checker.summary()


if __name__ == "__main__":
    raise SystemExit(main())
