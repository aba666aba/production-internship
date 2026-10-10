"""GitHub 建仓 + 推送（凭据从环境变量读取，不落盘、不回显）。

用法（token 只放在当前进程的环境变量里，不写进任何文件）：
    $env:GH_TOKEN = '<paste>'          # PowerShell，仅当前会话
    python scripts/publish_github.py --check
    python scripts/publish_github.py --create --push

说明：
- 建仓走 GitHub REST API（POST /user/repos），需要 token 具备 "repo" 权限
  （classic PAT 勾 repo，或 fine-grained PAT 勾 Administration: Read and write）。
- 推送前先做「发布前体检」：确认没有 PDF 被跟踪、密钥扫描通过、工作区干净。
- 推送用 https://<user>:<token>@github.com/... 的临时 URL，但**不写入 .git/config**
  （用 `git push <url>` 形式，配置里依旧只留不带凭据的 remote）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")   # type: ignore[union-attr]
    except (AttributeError, OSError):
        pass

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.github.com"
DEFAULT_USER = "aba666aba"
DEFAULT_REPO = "production-internship"


def token() -> str:
    tok = (os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip()
    if not tok:
        print("✗ 未设置 GH_TOKEN 环境变量。先执行：$env:GH_TOKEN = '<你的 PAT>'")
        raise SystemExit(2)
    return tok


def api(method: str, path: str, tok: str, payload: dict | None = None) -> tuple[int, dict | str]:
    url = path if path.startswith("http") else API + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {tok}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    req.add_header("User-Agent", "production-internship-publish")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            body = resp.read().decode("utf-8", "replace")
            try:
                return resp.status, json.loads(body) if body else {}
            except json.JSONDecodeError:
                return resp.status, body
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, body
    except Exception as exc:                                    # noqa: BLE001
        return 0, f"{type(exc).__name__}: {exc}"


def git(*args: str, check: bool = True) -> tuple[int, str]:
    proc = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    if check and proc.returncode != 0:
        print(f"✗ git {' '.join(args[:3])} 失败：\n{out}")
        raise SystemExit(1)
    return proc.returncode, out.strip()


def preflight() -> None:
    print("=" * 78)
    print("发布前体检")
    print("=" * 78)
    problems = []

    tracked_pdfs = [line for line in git("ls-files", "data/raw")[1].splitlines()
                    if line.lower().endswith(".pdf")]
    print(f"  [{'✓' if not tracked_pdfs else '✗'}] data/raw 下无 PDF 被跟踪"
          f"（{len(tracked_pdfs)} 个）")
    if tracked_pdfs:
        problems.append("仍有 PDF 被 git 跟踪")

    if not (ROOT / "data/raw/MANIFEST.md").exists():
        print("  [✗] 缺 data/raw/MANIFEST.md（语料指纹）")
        problems.append("缺语料清单")
    else:
        print("  [✓] 语料清单存在（SHA256 指纹）")

    code, out = git("status", "--porcelain", check=False)
    clean = not out.strip()
    print(f"  [{'✓' if clean else '!'}] 工作区{'干净' if clean else '有未提交改动'}")
    if not clean:
        print("      " + "；".join(out.splitlines()[:5]))

    scanner = Path(r"F:\WorkSpace\tools\scan_secrets.py")
    if scanner.exists():
        code = subprocess.run(
            [sys.executable, str(scanner), str(ROOT), "--quiet", "--no-report"],
            capture_output=True, text=True, encoding="utf-8", errors="replace").returncode
        print(f"  [{'✓' if code == 0 else '✗'}] 密钥/隐私扫描（工作区工具）")
        if code != 0:
            problems.append("密钥扫描未通过")
    else:
        print(f"  [!] 未找到工作区级扫描器 {scanner} —— 此项跳过，请手动确认无密钥入库")

    for extra in (".env", "deploy/.env"):
        exists = (ROOT / extra).exists()
        print(f"  [{'!' if exists else '✓'}] {extra} {'存在（未被跟踪，仅本地）' if exists else '不存在'}")

    print()
    if problems:
        print("结论：存在阻断项 —— " + "；".join(problems))
        raise SystemExit(1)
    print("结论：可以发布 ✓")


def check_token(tok: str) -> str:
    """校验 token 是否有效，并返回它对应的登录名（**以 API 返回为准**，不靠猜）。"""
    code, body = api("GET", "/user", tok)
    if code != 200:
        print(f"✗ token 校验失败（HTTP {code}）：{body}")
        if code == 401:
            print("  提示：token 粘贴时有换行/空格会直接 401；请重新复制整串。")
        raise SystemExit(1)
    login = body.get("login") if isinstance(body, dict) else "?"
    print(f"  token 对应用户：{login}")
    return login or DEFAULT_USER


def ensure_repo(tok: str, user: str, repo: str, private: bool) -> str:
    code, body = api("GET", f"/repos/{user}/{repo}", tok)
    if code == 200:
        print(f"  仓库已存在：{body.get('html_url')}")
        return body.get("html_url", f"https://github.com/{user}/{repo}")
    if code != 404:
        print(f"✗ 查询仓库失败（HTTP {code}）：{body}")
        raise SystemExit(1)

    payload = {
        "name": repo,
        "description": "智能科研助理 —— 面向科研文献的 RAG + Agent 私有知识库问答系统（课程生产实习项目）",
        "private": private,
        "has_issues": True,
        "has_wiki": False,
        "auto_init": False,
    }
    code, body = api("POST", "/user/repos", tok, payload)
    if code not in (200, 201):
        print(f"✗ 建仓失败（HTTP {code}）：{body}")
        if code == 403:
            print("  提示：fine-grained PAT 需要 Administration: Read and write 权限；"
                  "classic PAT 需要 repo 权限。")
        raise SystemExit(1)
    print(f"  已创建仓库：{body.get('html_url')}")
    return body.get("html_url", f"https://github.com/{user}/{repo}")


def push(tok: str, user: str, repo: str, branch: str) -> None:
    """推送当前分支。凭据只出现在这一次性 URL 里，不写入 .git/config。"""
    url = f"https://{user}:{tok}@github.com/{user}/{repo}.git"
    print(f"  正在推送 {branch} → {user}/{repo} …")
    proc = subprocess.run(["git", "push", url, f"{branch}:{branch}", "-u", "github"],
                          cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    out = ((proc.stdout or "") + (proc.stderr or "")).replace(tok, "***")
    print(out.strip()[-1500:])
    if proc.returncode != 0:
        raise SystemExit(1)


def main() -> int:
    parser = argparse.ArgumentParser(description="建 GitHub 仓库并推送")
    parser.add_argument("--check", action="store_true", help="只做体检与 token 校验")
    parser.add_argument("--create", action="store_true", help="创建仓库（已存在则跳过）")
    parser.add_argument("--push", action="store_true", help="推送到 GitHub")
    parser.add_argument("--user", default=DEFAULT_USER)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--branch", default="master")
    parser.add_argument("--public", action="store_true", help="建为公开仓库（默认）")
    parser.add_argument("--private", action="store_true", help="建为私有仓库")
    args = parser.parse_args()

    preflight()
    if args.check and not (args.create or args.push):
        check_token(token())
        return 0

    tok = token()
    print()
    print("=" * 78)
    print("GitHub 账号校验")
    print("=" * 78)
    user = check_token(tok) or args.user

    if args.create or args.push:
        print("=" * 78)
        print("仓库")
        print("=" * 78)
        html = ensure_repo(tok, user, args.repo, private=args.private)

    if args.push:
        print("=" * 78)
        print("推送")
        print("=" * 78)
        existing = git("remote", check=False)[1]
        if "github" not in existing.split("\n") and "github" not in existing:
            git("remote", "add", "github", f"https://github.com/{user}/{args.repo}.git")
            print("  已添加 remote: github（不含凭据）")
        push(tok, user, args.repo, args.branch)
        print()
        print(f"完成：{html}")

    print()
    print("=" * 78)
    print("⚠ 用完后请立刻到 GitHub 撤销这个 PAT（Settings → Developer settings → Tokens）")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
