# 智能科研助理 —— 应用镜像
# 说明：模型（LLM / Embedding）由独立的 Ollama 服务提供，不打入本镜像。
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Shanghai

WORKDIR /app

# 系统依赖：PDF 解析与中文渲染所需
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 先装依赖，利用镜像层缓存加速后续构建
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# 再复制源码
COPY src/ ./src/
COPY README.md .

# 数据目录只做挂载点（语料与向量库随 compose 的 volume 挂进来，不打进镜像）
RUN mkdir -p /app/data/raw /app/data/vectorstore /app/data/cache /app/data/logs

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "src/frontend/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501"]
