"""把当前仓库推送到 GitHub（Web 端建仓流程的配套脚本，替代 publish_github.py）。

为什么有这个脚本：用 GitHub 网页建仓时，**建仓那一步不需要任何凭据**，
只有 push 需要。所以这里不做 REST API 建仓，只做"体检 → 推送"，
让整个流程不依赖 PAT 出现在任何对话里。

用法（推荐）：
    python scripts/push_github.py --check-only              # 只体检，不推
    python scripts/push_github.py                           # 交互式输入凭据后推送
    # 或先设置环境变量，避免交互式输入：
    $env:GH_TOKEN = '<PAT>'; python scripts/push_github.py

认证方式（任选，脚本会按顺序尝试）：
  1. `git credential-manager` / 系统凭据管理器里已有的 GitHub 凭据；
  2. 环境变量 GH_TOKEN / GITHUB_TOKEN（提示里输的密码也是 PAT）；
  3. 交互式：脚本用 `git -c credential.helper=` 让你在终端里输一次。

无论哪种方式，凭据都**不写入 .git/config**（推送用一次性的临时 URL）。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")   # type: ignore[union-attr]
    except (AttributeError, OSError):
        pass

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_USER = "aba666aba"
DEFAULT_REPO = "production-internship"


def git(*args: str, check: bool = True) -> tuple[int, str]:
    proc = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    out = ((proc.stdout or "") + (proc.stderr or "")).strip()
    if check and proc.returncode != 0:
        print(f"✗ git {' '.join(args[:3])} 失败：\n{out}")
        raise SystemExit(1)
    return proc.returncode, out


def preflight() -> None:
    print("=" * 78)
    print("发布前体检（不联网、不推送）")
    print("=" * 78)
    problems = []

    tracked = git("ls-files", "data/raw")[1].splitlines()
    pdfs = [line for line in tracked if line.lower().endswith(".pdf")]
    print(f"  [{'✓' if not pdfs else '✗'}] 语料 PDF 未被跟踪（{len(pdfs)} 个）")
    if pdfs:
        problems.append("仍有 PDF 被跟踪")

    manifest = ROOT / "data/raw/MANIFEST.md"
    digests = 0
    if manifest.exists():
        import re

        digests = len(re.findall(r"\b[0-9a-f]{64}\b", manifest.read_text(encoding="utf-8")))
    print(f"  [{'✓' if digests >= 16 else '✗'}] 语料指纹清单（{digests} 条 SHA256）")
    if digests < 16:
        problems.append("语料指纹不全")

    dirty = git("status", "--porcelain", check=False)[1]
    print(f"  [{'✓' if not dirty else '!'}] 工作区{'干净' if not dirty else '有未提交改动'}")
    if dirty:
        print("      " + "；".join(dirty.splitlines()[:5]))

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
        print(f"  [{'!' if exists else '✓'}] {extra} "
              f"{'存在（仅本地，未被跟踪）' if exists else '不存在'}")

    branch = git("branch", "--show-current")[1]
    count = git("rev-list", "--count", "HEAD")[1]
    print(f"  [i] 待推送：分支 {branch}，{count} 个提交")

    print()
    if problems:
        print("结论：存在阻断项 —— " + "；".join(problems))
        raise SystemExit(1)
    print("结论：可以推送 ✓")


def resolve_credentials(user: str) -> str | None:
    """返回可用于推送的 token；拿不到就返回 None（交给 git 自己交互式要）。"""
    for key in ("GH_TOKEN", "GITHUB_TOKEN"):
        val = (os.environ.get(key) or "").strip()
        if val:
            print(f"  使用环境变量 {key}（长度 {len(val)}）")
            return val
    stored = subprocess.run(["git", "credential", "fill"], cwd=str(ROOT), text=True,
                            input="protocol=https\nhost=github.com\n\n",
                            capture_output=True, encoding="utf-8", errors="replace")
    if stored.returncode == 0:
        for line in (stored.stdout or "").splitlines():
            if line.startswith("password="):
                print("  使用系统凭据管理器里已保存的 GitHub 凭据")
                return line[len("password="):].strip()
    print("  未找到已保存的凭据 —— git 将在推送时提示输入（Password 处粘贴 PAT）")
    return None


def push(user: str, repo: str, branch: str, tok: str | None) -> None:
    existing = git("remote", check=False)[1]
    if not any(line.startswith("github") for line in existing.splitlines()):
        git("remote", "add", "github", f"https://github.com/{user}/{repo}.git")
        print(f"  已添加 remote github → https://github.com/{user}/{repo}.git（不含凭据）")

    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "1"
    if tok:
        url = f"https://{user}:{tok}@github.com/{user}/{repo}.git"
        args = ["git", "push", url, f"{branch}:{branch}", "-u", "github"]
    else:
        # 清掉 helper，让 git 在本终端里直接问账号密码（密码处粘贴 PAT）
        args = ["git", "-c", "credential.helper=", "push", "github",
                f"{branch}:{branch}", "-u", "github"]

    print(f"  正在推送 {branch} → {user}/{repo} …（首次约 80 MB，视网速需 1~3 分钟）")
    proc = subprocess.run(args, cwd=str(ROOT), env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    if tok:
        out = out.replace(tok, "***")
    print(out.strip()[-2000:])
    if proc.returncode != 0:
        print()
        print("✗ 推送失败。常见原因：")
        print("  · 密码处填的是账号密码 → GitHub 已不接受，必须用 PAT")
        print("  · PAT 无 repo 权限或已过期")
        print("  · 远端已有内容（例如建仓时勾了 Add a README）→ 先 "
              "`git pull github master --allow-unrelated-histories`")
        raise SystemExit(1)


def main() -> int:
    parser = argparse.ArgumentParser(description="推送到 GitHub（配合网页建仓）")
    parser.add_argument("--check-only", action="store_true", help="只体检，不推送")
    parser.add_argument("--user", default=DEFAULT_USER)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--branch", default=None, help="默认取当前分支")
    args = parser.parse_args()

    preflight()
    if args.check_only:
        return 0

    branch = args.branch or git("branch", "--show-current")[1]
    print()
    print("=" * 78)
    print(f"推送到 github.com/{args.user}/{args.repo}（分支 {branch}）")
    print("=" * 78)
    push(args.user, args.repo, branch, resolve_credentials(args.user))

    print()
    print("=" * 78)
    print(f"完成 → https://github.com/{args.user}/{args.repo}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
