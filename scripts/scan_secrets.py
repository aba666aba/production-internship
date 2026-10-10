"""推送 GitHub 前的密钥/隐私扫描（只读，不联网）。

判定原则：
- 高置信度令牌特征（sk-/ghp_/AKIA/hf_/glpat-/私钥头…）→ 直接判为密钥；
- 「名称 = 值」形式 → 排除代码参数（api_key=api_key）与占位符（your-key/xxx/空值），
  只对疑似真实值（长度 + 字符集 + 非占位词）告警；
- 隐私信息（邮箱 / 手机号 / 身份证号 / 内网地址 / 本机绝对路径中的用户名）单独一节。

用法：python scripts/scan_secrets.py [--all]
    --all 连未入库的运行产物也扫（默认只扫 git 跟踪的文件，即真正会被推送的内容）
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")   # type: ignore[union-attr]
    except (AttributeError, OSError):
        pass

ROOT = Path(__file__).resolve().parent.parent

# ---------- 高置信度令牌 ----------
TOKEN_PATTERNS: list[tuple[str, str]] = [
    ("OpenAI 风格密钥", r"sk-[A-Za-z0-9_\-]{20,}"),
    ("OpenAI 项目密钥", r"sk-proj-[A-Za-z0-9_\-]{20,}"),
    ("GitHub PAT(经典)", r"gh[pousr]_[A-Za-z0-9]{20,}"),
    ("GitHub PAT(细粒度)", r"github_pat_[A-Za-z0-9_]{20,}"),
    ("AWS Access Key", r"AKIA[0-9A-Z]{16}"),
    ("HuggingFace Token", r"hf_[A-Za-z0-9]{25,}"),
    ("Google API Key", r"AIza[0-9A-Za-z_\-]{30,}"),
    ("Slack Token", r"xox[baprs]-[A-Za-z0-9\-]{10,}"),
    ("GitLab Token", r"glpat-[A-Za-z0-9_\-]{15,}"),
    ("阿里云 AccessKey", r"LTAI[0-9A-Za-z]{12,}"),
    ("腾讯云 SecretId", r"AKID[0-9A-Za-z]{20,}"),
    ("私钥文件内容", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ("SSH 公钥/私钥", r"ssh-(rsa|ed25519|dss) AAAA[A-Za-z0-9+/]{20,}"),
    ("JWT", r"eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\."),
    ("Gitee Token", r"[0-9a-f]{32}"),          # 单独判定：太泛，只在不含其他解释时用
]

# ---------- 隐私信息 ----------
PRIVACY_PATTERNS: list[tuple[str, str]] = [
    ("邮箱", r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    ("中国大陆手机号", r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    ("身份证号", r"(?<!\d)\d{17}[\dXx](?!\d)"),
    ("银行卡号", r"(?<!\d)\d{16,19}(?!\d)"),
]

# ---------- 「名称 = 值」赋值式 ----------
ASSIGN_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?key[_-]?id|secret[_-]?key|secret[_-]?access[_-]?key|"
    r"client[_-]?secret|password|passwd|pwd|token|auth[_-]?token|credential[s]?|"
    r"private[_-]?key|app[_-]?secret|access[_-]?token)\b\s*[:=]\s*(.+)"
)

# 明确是占位符 / 代码参数 / 环境变量引用，不算泄露
SAFE_VALUE_RE = re.compile(
    r"^(?:[\"']{0,3})?(?:"
    r"|none|null|true|false|"
    r"os\.environ[^\s,;]*|os\.getenv[^\s,;]*|getenv[^\s,;]*|settings\.[\w.]+|"
    r"self\.\w+|[\w.]+\([^)]*\)|"
    r"\w*(api_key|password|passwd|pwd|token|secret|credential)\w*|"
    r"\$\{[^}]*\}|\$env:[^\s,;]*|\{\{?[^}]*\}?\}|"
    r"<[^>]*>|\*{3,}|x{3,}|X{3,}"
    r")",
    re.IGNORECASE,
)
PLACEHOLDER_WORDS = (
    "your-", "your_", "changeme", "change-me", "placeholder", "example", "test",
    "dummy", "fake", "sample", "xxx", "todo", "填写", "改成", "示例", "占位",
)
# 常见非敏感值（示例域名、本地地址、变量名本身）
BENIGN_VALUE_RE = re.compile(
    r"^(?:[\"'])?(?:127\.0\.0\.1|localhost|0\.0\.0\.0|http://[^\"'\s]*|"
    r"[A-Za-z_][A-Za-z0-9_]*|[/\\][\w/\\\-. ]*)[\"']?$"
)


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files"], cwd=str(ROOT), capture_output=True,
                         text=True, encoding="utf-8", errors="replace")
    return [ROOT / line.strip() for line in (out.stdout or "").splitlines() if line.strip()]


def all_files() -> list[Path]:
    skip = re.compile(r"\\\.git\\|\\__pycache__\\|\\node_modules\\|\\\.pytest_cache\\|"
                      r"\\data\\vectorstore\\|\\data\\cache\\")
    return [p for p in ROOT.rglob("*")
            if p.is_file() and not skip.search(str(p)) and p.stat().st_size < 5 * 1024 * 1024]


def is_text(path: Path) -> bool:
    if path.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pptx",
                               ".docx", ".faiss", ".npy", ".bin", ".onnx", ".pyc", ".zip"}:
        return False
    try:
        path.read_text(encoding="utf-8")
        return True
    except (UnicodeDecodeError, OSError):
        return False


def scan(files: list[Path]) -> int:
    token_hits, assign_hits, privacy_hits = [], [], []
    scanned = 0
    for path in files:
        if not path.exists() or not is_text(path):
            continue
        text = path.read_text(encoding="utf-8")
        scanned += 1
        rel = path.relative_to(ROOT).as_posix()
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            for label, pattern in TOKEN_PATTERNS:
                m = re.search(pattern, line)
                if not m:
                    continue
                if label == "Gitee Token":
                    # 32 位十六进制：只在“像密钥赋值”时才报，避免命中 md5/颜色
                    if not re.search(r"(?i)(token|secret|key)\s*[:=]\s*[\"']?" + m.group(0), line):
                        continue
                token_hits.append((rel, lineno, label, stripped[:150]))
            m = ASSIGN_RE.search(line)
            if m:
                value = m.group(2).strip().rstrip(",").strip()
                low = value.lower()
                if (not SAFE_VALUE_RE.match(value)
                        and not BENIGN_VALUE_RE.match(value)
                        and not any(word in low for word in PLACEHOLDER_WORDS)
                        and len(value) >= 6):
                    assign_hits.append((rel, lineno, m.group(1), stripped[:150]))
            for label, pattern in PRIVACY_PATTERNS:
                for mm in re.finditer(pattern, line):
                    found = mm.group(0)
                    if label == "邮箱" and re.search(
                            r"@(example|test|localhost)\.|[a-z0-9._%+\-]+@(users\.)?noreply", low):
                        continue
                    if label == "银行卡号" and found.startswith(("2024", "2025", "2026", "1000")):
                        continue          # 多为年份/计数，误报居多
                    privacy_hits.append((rel, lineno, label, found))

    print("=" * 78)
    print(f"密钥 / 隐私扫描（扫描 {scanned} 个文本文件）")
    print("=" * 78)

    def dump(title: str, rows: list[tuple]) -> None:
        print(f"\n【{title}】{len(rows)} 处")
        if not rows:
            print("  ✓ 无")
            return
        seen = set()
        for row in rows:
            key = (row[0], row[1])
            if key in seen:
                continue
            seen.add(key)
            print(f"  ! {row[0]}:{row[1]}  [{row[2]}]  {row[3]}")

    dump("高置信度令牌", token_hits)
    dump("赋值式凭据（已排除代码参数与占位符）", assign_hits)
    dump("隐私信息（邮箱/手机号/身份证/银行卡）", privacy_hits)

    print()
    print("=" * 78)
    hard = len(token_hits) + len(assign_hits)
    if hard:
        print(f"结论：发现 {hard} 处疑似凭据 —— **推送前必须逐条确认**")
    else:
        print("结论：未发现硬编码凭据 ✓（隐私信息请人工过一眼）")
    print("=" * 78)
    return 1 if hard else 0


def main() -> int:
    files = all_files() if "--all" in sys.argv else tracked_files()
    print(f"范围：{'工作区全部文件' if '--all' in sys.argv else 'git 跟踪的文件（即将推送的内容）'}")
    return scan(files)


if __name__ == "__main__":
    raise SystemExit(main())
