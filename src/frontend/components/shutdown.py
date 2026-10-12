"""模块四 · 系统停止组件（前端 + 后端一键关闭）。

背景问题
--------
浏览器标签页关掉后，后端进程仍在运行：Streamlit 常驻占内存，Ollama 常驻占显存。
演示或收工后必须回终端 ``Ctrl+C``，用户容易漏掉。这里把「关整个系统」做成界面按钮。

为什么放在前端组件层
--------------------
它只是一个**单向调用操作系统的动作**（读端口归属 → 结束进程），不参与检索与生成，
因此不触碰 :mod:`src.retrieval` / :mod:`src.agent` / :mod:`src.generation` 任何链路——
停止功能的增删都不会影响已完成的评测结果与索引产物。

安全设计（为什么按钮要两次确认）
--------------------------------
进程一旦被结束，本页面**无法通过刷新恢复**，必须重新启动。这属于不可逆操作，
所以按钮默认不生效：必须先勾选确认框，再点按钮才真正执行。

实现细节两条
------------
1. 刻意**不依赖 psutil**：它不在 ``requirements.txt`` 里，引入了反而增加安装负担，
   也破坏「依赖最小化」。Windows 用 ``netstat -ano`` + ``tasklist``，
   Linux/macOS 用 ``lsof``，失败一律返回 ``None``/空列表而不是抛异常。
2. 不假定期望的模型已加载。演示环境可能只加载了 ``qwen2.5:1.5b``，
   若按配置里的 ``qwen2.5:7b`` 去匹配会找不到进程；这里用**进程名**匹配
   （命令行里带 ``serve`` 或镜像名 ``ollama/ollama``），不绑定具体模型。
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional

import streamlit as st

#: 结束前端进程前的等待秒数。留出时间让浏览器收到最后一次响应并断开，
#: 否则用户看到的是连接被重置而不是「已停止」的提示。
_DEFAULT_GRACE_SECONDS = 1.5

#: 子进程调用超时（秒）。这些命令都是本地查询，正常在毫秒级返回。
_CMD_TIMEOUT = 10.0

#: 停止记录的日志文件名。落在 ``settings.log_path`` 所在目录（即 ``data/logs/``），
#: 与该应用既有的 ``rag_requests.jsonl`` / ``agent_traces.jsonl`` 同处一地，
#: 便于"某次提问之后系统被谁停掉"这类排查对照时间线。
_STOP_LOG_NAME = "shutdown.log"


# --------------------------------------------------------------------------- #
# 进程探测（纯本地查询，无副作用；可单独测试）
# --------------------------------------------------------------------------- #
def _run(command: List[str]) -> str:
    """执行只读查询命令；失败返回空字符串，绝不抛出。"""
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=_CMD_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return completed.stdout or ""


def listening_pid(port: int) -> Optional[int]:
    """返回监听 ``port`` 的进程 PID；查不到返回 ``None``。

    Windows 走 ``netstat -ano``；类 Unix 走 ``lsof -t -i``。
    """
    if platform.system() == "Windows":
        for line in _run(["netstat", "-ano"]).splitlines():
            parts = line.split()
            # 典型行：TCP  0.0.0.0:8501  0.0.0.0:0  LISTENING  12345
            if len(parts) >= 5 and parts[3].upper() == "LISTENING" and parts[1].endswith(f":{port}"):
                if parts[4].isdigit():
                    return int(parts[4])
        return None

    out = _run(["lsof", "-t", "-n", "-i", f"TCP:{port}", "-sTCP:LISTEN"]).strip()
    if out:
        first = out.splitlines()[0].strip()
        if first.isdigit():
            return int(first)
    return None


def _process_table() -> Dict[int, str]:
    """返回 ``{pid: 映像名}``；取不到则返回空字典。

    ``tasklist`` 输出受终端代码页影响，中文系统上列头是中文（「映像名称」），
    所以**不解析列头**，只按固定列位置取，并用正则挑出数字 PID。
    """
    table: Dict[int, str] = {}
    if platform.system() != "Windows":
        for line in _run(["ps", "-eo", "pid,comm"]).splitlines()[1:]:
            parts = line.split(None, 1)
            if len(parts) == 2 and parts[0].isdigit():
                table[int(parts[0])] = parts[1].strip()
        return table

    for line in _run(["tasklist", "/fo", "csv", "/nh"]).splitlines():
        fields = [f.strip().strip('"') for f in line.split('","')]
        if len(fields) >= 2:
            name = fields[0].strip('"')
            pid_match = re.search(r"\d+", fields[1])
            if pid_match and name:
                table[int(pid_match.group())] = name
    return table


def find_ollama_pid() -> Optional[int]:
    """返回 ``ollama serve`` 的 PID；没在运行则返回 ``None``。

    匹配规则刻意放宽：命令行/映像名里出现 ``serve`` 或 ``ollama`` 即认定为服务进程，
    这样无论模型叫 ``qwen2.5:7b`` 还是 ``qwen2.5:1.5b`` 都能命中。
    """
    table = _process_table()
    candidates = [pid for pid, name in table.items() if "ollama" in name.lower()]
    if not candidates:
        return None

    # 优先精确匹配命令行里带 serve 的那个（Windows 下用 WMIC 补充查询）
    if platform.system() == "Windows":
        for pid in candidates:
            out = _run(["wmic", "process", "where", f"ProcessId={pid}", "get", "CommandLine"])
            if "serve" in out.lower():
                return pid
    return candidates[0]


def ollama_available(base_url: str, timeout: float = 2.0) -> bool:
    """探测 Ollama HTTP 服务是否可用（用于停止前确认，避免误报成功）。"""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=timeout):
            return True
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return False


def check_targets(frontend_port: int, ollama_base_url: str) -> Dict[str, object]:
    """收集停止目标，供界面展示与测试断言（**纯查询，不结束任何进程**）。

    返回字段：

    - ``frontend_pid``：监听前端端口的 PID，查不到为 ``None``
    - ``ollama_pid``：``ollama serve`` 的 PID，查不到为 ``None``
    - ``ollama_alive``：HTTP 探活结果
    - ``same_process``：两者是否同一个 PID（理论上不会，出现则必须拒绝执行）
    """
    frontend_pid = listening_pid(frontend_port)
    return {
        "frontend_port": frontend_port,
        "frontend_pid": frontend_pid,
        "ollama_pid": find_ollama_pid(),
        "ollama_alive": ollama_available(ollama_base_url),
        "same_process": bool(frontend_pid is not None and frontend_pid == find_ollama_pid()),
    }


# --------------------------------------------------------------------------- #
# 停止执行
# --------------------------------------------------------------------------- #
def _append_stop_log(lines: List[str]) -> Optional[str]:
    """把本次停止动作追加到日志文件；返回写入路径，失败则返回错误说明。

    路径取自 ``settings.log_path.parent``（即 ``data/logs/``）。**不要**改用
    ``settings.data_dir`` —— ``Settings`` 上没有这个属性，真写了会抛
    ``AttributeError``，而它曾被 ``except`` 静默吞掉，导致"停止成功但日志消失"
    这种查不出原因的假象（实测踩过）。
    """
    try:
        from src.config import settings

        target = settings.log_path.parent / _STOP_LOG_NAME
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        return str(target)
    except Exception as exc:  # noqa: BLE001 - 日志失败不影响停止流程，但要能看到原因
        return f"{type(exc).__name__}: {exc}"


def _stop_pid(pid: int) -> tuple[bool, str]:
    """结束单个进程，返回 ``(是否成功, 说明)``。"""
    if platform.system() == "Windows":
        # /T 连同子进程一起结束：Streamlit 会拉起子线程/子进程，只杀父进程可能留残。
        completed = subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            text=True,
            timeout=_CMD_TIMEOUT,
            check=False,
        )
        ok = completed.returncode == 0
        detail = (completed.stdout or completed.stderr or "").strip().splitlines()
        return ok, (detail[-1] if detail else f"exit={completed.returncode}")

    import signal

    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, "SIGTERM sent"


def shutdown_system(
    frontend_port: int = 8501,
    frontend_pid: Optional[int] = None,
    ollama_base_url: str = "http://127.0.0.1:11434",
    stop_ollama: bool = True,
    grace_seconds: float = _DEFAULT_GRACE_SECONDS,
) -> Dict[str, object]:
    """停止前端进程（可选连同 Ollama），返回结构化报告。

    之所以**先停前端、后停 Ollama**：前端进程一被结束，这个页面就断了，
    后续任何界面提示都发不出去。所以顺序必须是「先把提示送到浏览器 → 停 Ollama
    → 最后结束自己」。``_stop_pid`` 是同步调用且立即生效，因此界面提示能送出去
    的窗口只有结束动作之前的那一瞬间——这一点由调用方 :func:`render_shutdown`
    负责（先渲染提示，再调用本函数）。

    ``frontend_pid`` 不传时用端口反查。若反查不到（例如端口被改、应用不在监听），
    **不会**去杀任何进程——宁可停不掉也不误杀无关进程。
    """
    report: Dict[str, object] = {
        "frontend_port": frontend_port,
        "frontend_pid": frontend_pid,
        "ollama_pid": None,
        "frontend_stopped": False,
        "ollama_stopped": False,
        "notes": [],
    }
    notes: List[str] = report["notes"]                      # type: ignore[assignment]

    resolved = frontend_pid if frontend_pid is not None else listening_pid(frontend_port)
    report["frontend_pid"] = resolved

    if resolved is None:
        notes.append(f"未能在端口 {frontend_port} 上找到监听进程，已中止（不误杀任何进程）")
        return report

    ollama_pid = find_ollama_pid() if stop_ollama else None
    report["ollama_pid"] = ollama_pid

    # 同进程保护：若两者解析到同一 PID，说明探测有误，拒绝执行
    if ollama_pid is not None and ollama_pid == resolved:
        notes.append("前端与 Ollama 解析到同一进程，疑似探测错误，已中止")
        return report

    if not stop_ollama:
        notes.append("按参数要求保留 Ollama 运行")

    # ① 先停 Ollama：此时前端仍活着，失败原因还能回显到界面
    if stop_ollama and ollama_pid is not None:
        ok, detail = _stop_pid(ollama_pid)
        report["ollama_stopped"] = ok
        notes.append(f"Ollama (PID {ollama_pid})：{'已停止' if ok else '停止失败'} —— {detail}")
    elif stop_ollama:
        notes.append("未找到运行中的 Ollama 进程（可能本就未启动）")

    # ② 留出宽限期，让界面把上面的提示渲染完
    if grace_seconds > 0:
        time.sleep(grace_seconds)

    # ③ 最后结束前端自己
    ok, detail = _stop_pid(resolved)
    report["frontend_stopped"] = ok
    notes.append(f"前端 (PID {resolved})：{'已停止' if ok else '停止失败'} —— {detail}")

    # ④ 落一条停止记录，便于事后对照时间线（失败不阻断，但把原因回显出来）
    log_result = _append_stop_log(
        [f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {line}" for line in notes]
    )
    if log_result and not log_result.endswith(_STOP_LOG_NAME):
        notes.append(f"停止日志写入失败（不影响停止结果）：{log_result}")
    report["log_path"] = log_result
    return report


# --------------------------------------------------------------------------- #
# 界面（两次确认后才会真正执行）
# --------------------------------------------------------------------------- #
def render_shutdown(
    frontend_port: int = 8501,
    ollama_base_url: str = "",
    key_prefix: str = "shutdown",
) -> None:
    """渲染「停止系统」面板：勾选确认 → 点击 → 真正停止。

    ``frontend_port`` 默认取自 ``SR_FRONTEND_PORT`` 环境变量，其次 8501 —— 端口被改过
    也能正确定位进程（反查不到时会安全中止而非误杀）。
    """
    port = int(os.environ.get("SR_FRONTEND_PORT", "") or frontend_port)
    base_url = ollama_base_url or os.environ.get("OLLAMA_BASE_URL", "") or "http://127.0.0.1:11434"

    confirm_key = f"{key_prefix}_confirmed"
    pending_key = f"{key_prefix}_pending"

    st.subheader("🛑 停止系统")
    st.caption(
        "一键结束后端进程：前端与 Ollama 都会退出，显存与内存随之释放。"
        "停止后本页面无法刷新恢复，需重新运行根目录的 `start.ps1`。"
    )

    targets = check_targets(port, base_url)
    st.caption(
        f"当前：前端端口 `{port}`"
        f"（PID `{targets['frontend_pid'] if targets['frontend_pid'] else '未监听'}`）｜"
        f"Ollama `{'运行中' if targets['ollama_alive'] else '未启动'}`"
        f"（PID `{targets['ollama_pid'] if targets['ollama_pid'] else '—'}`）"
    )

    if targets["frontend_pid"] is None:
        st.warning(f"未检测到监听 `{port}` 的进程，按钮不可用（避免误杀其他程序）。")
        return

    # ---- 第一次确认：勾选框（默认不勾，防误触）----
    st.checkbox(
        "我已确认：点击后将关闭整个系统，页面需要重新启动才能使用",
        key=confirm_key,
    )
    armed = bool(st.session_state.get(confirm_key))

    # ---- 第二次确认：点击后再要求确认一次 ----
    if st.button(
        "🛑 停止系统",
        key=f"{key_prefix}_button",
        disabled=not armed,
        use_container_width=True,
        help="需先勾选上方确认框",
    ):
        st.session_state[pending_key] = True

    if not st.session_state.get(pending_key):
        return

    st.error("再次确认：即将结束前端与 Ollama 进程，此操作不可撤销。")
    col_yes, col_no = st.columns(2)
    with col_yes:
        really = st.button("确认停止", key=f"{key_prefix}_yes", type="primary",
                           use_container_width=True)
    with col_no:
        cancel = st.button("取消", key=f"{key_prefix}_no", use_container_width=True)

    if cancel:
        st.session_state[pending_key] = False
        st.info("已取消，系统继续运行。")
        return

    if not really:
        return

    # 先渲染提示，再执行停止：进程一旦结束，本页面不可能再输出任何内容
    st.session_state[pending_key] = False
    with st.spinner("正在停止系统…"):
        report = shutdown_system(
            frontend_port=port,
            frontend_pid=int(targets["frontend_pid"]),
            ollama_base_url=base_url,
            stop_ollama=True,
        )

    for note in report["notes"]:                            # type: ignore[union-attr]
        st.write(f"- {note}")

    if report["frontend_stopped"]:
        st.success("系统已停止。重新启动请运行根目录的 `start.ps1`。")
    else:
        st.error("前端进程未能正常结束，请在终端按 Ctrl+C 手动停止。")
