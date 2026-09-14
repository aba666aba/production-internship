# 交付物 1 · Docker 一键部署

## 文件

| 文件 | 说明 |
| --- | --- |
| `Dockerfile` | 应用镜像构建 |
| `docker-compose.yml` | 应用 + Ollama 服务编排 |
| `.env.example` | 环境变量模板（复制为 `.env` 后填写，**`.env` 不入库**） |

## 使用

```bash
cd deploy
cp .env.example .env      # Windows: copy .env.example .env
# 按需编辑 .env

docker compose up -d      # 启动
docker compose logs -f    # 查看日志
docker compose down       # 停止
```

启动后访问 <http://localhost:8501>。

## 首次启动

需要在 Ollama 容器内拉取模型（只需一次）：

```bash
docker compose exec ollama ollama pull qwen2.5:7b
docker compose exec ollama ollama pull bge-large-zh
```

## GPU 支持

`docker-compose.yml` 中的 GPU 段落默认注释，NVIDIA 显卡环境取消注释即可启用
（需已安装 NVIDIA 驱动与 `nvidia-container-toolkit`）。
