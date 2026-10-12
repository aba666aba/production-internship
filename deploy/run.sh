#!/usr/bin/env bash
# 一键部署：自动判断目录布局后启动 docker compose
#
# 背景：compose 的相对路径相对本文件所在目录解析，而本文件可能位于两种布局：
#   A. 包根/code/ 与 包根/deploy/ 同级（提交包原始布局）
#   B. 仓库内部  …/code/deploy/（交付包当前布局）
# 两者需要的 context / dockerfile / 数据目录不同，这里自动判定并注入环境变量，
# 免得使用者去改 compose 文件。
#
# 用法（在 deploy/ 目录下）：
#   bash run.sh            # 前台启动（Ctrl+C 结束）
#   bash run.sh -d         # 后台启动
# Windows 下请用 PowerShell 执行等价命令，或直接用 docker compose 并手动设置变量。

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT="$(dirname "$HERE")"

echo "==> 部署目录：$HERE"

if [[ -f "$PARENT/src/frontend/app.py" ]]; then
  # 布局 B：deploy/ 在仓库内部，父目录就是仓库根（即构建上下文）
  export SR_CODE_DIR=".."
  export SR_DOCKERFILE="deploy/Dockerfile"     # 相对 context（仓库根）
  export SR_DATA_HOST="../data"
  echo "==> 识别为布局 B（deploy/ 在仓库内部）"
elif [[ -f "$PARENT/code/src/frontend/app.py" ]]; then
  # 布局 A：deploy/ 与 code/ 同级
  export SR_CODE_DIR="../code"
  export SR_DOCKERFILE="../deploy/Dockerfile"  # 相对 context（code/）
  export SR_DATA_HOST="../data"                # 有则挂载，无则 docker 自动建空目录
  echo "==> 识别为布局 A（code/ 与 deploy/ 同级）"
else
  echo "!! 找不到源码目录（既不是 ../src 也不是 ../code/src），请检查目录结构" >&2
  exit 1
fi

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "==> 已由 .env.example 生成 .env（如需改端口/模型请编辑它）"
fi

echo "==> 构建上下文：$(cd "$HERE/$SR_CODE_DIR" && pwd)"
echo "==> 数据目录：  $(cd "$HERE/$SR_DATA_HOST" 2>/dev/null && pwd || echo "（不存在，将由 Docker 创建）")"
echo "==> 执行：docker compose up $*"
exec docker compose up "$@"
