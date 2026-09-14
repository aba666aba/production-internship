# 生产实习 / Production Internship

生产实习项目仓库。

## 仓库信息

- 远程仓库：<https://gitee.com/aba666aba/production-internship.git>
- 默认分支：`master`

## 目录结构

```text
.
├── .gitignore   # 忽略规则（Node / Java / Python / C-C++ / IDE / 环境变量）
└── README.md    # 项目说明
```

_（项目代码与文档将随实习进度逐步补充。）_

## 快速开始

```bash
# 克隆仓库
git clone https://gitee.com/aba666aba/production-internship.git
cd production-internship

# 查看状态
git status
```

## 提交规范（建议）

| 前缀 | 含义 |
| --- | --- |
| `feat:` | 新增功能 |
| `fix:` | 修复缺陷 |
| `docs:` | 仅文档变更 |
| `refactor:` | 重构（不改变外部行为） |
| `chore:` | 构建、依赖、配置等杂项 |

示例：

```bash
git add .
git commit -m "feat: 完成登录模块"
git push origin master
```

## 说明

仓库中的 `.gitignore` 已预置常见语言的构建产物与本地配置忽略规则；
提交前请确认 `.env`、密钥、密钥文件等敏感内容**不会**被纳入版本控制。
