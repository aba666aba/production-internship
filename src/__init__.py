"""智能科研助理 —— 基于 RAG + Agent 的论文知识库问答系统。

模块与负责人对应关系（与项目根目录 ``README.md``、``docs/技术设计文档.md`` 一致）：

============================  ===============================  ==================================
模块                           目录                              负责人
============================  ===============================  ==================================
模块一 · 文档处理与检索层       ``ingestion/`` ``retrieval/``      李俊贤（后端工程师 / Backend）
模块二 · RAG 生成层            ``generation/``                   李俊贤（后端工程师 / Backend）
模块三 · Agent 决策层          ``agent/`` ``tools/``              王子璇（Agent 开发工程师 / Agent Dev）
模块四 · 系统集成与前端         ``frontend/`` ``observability/``  刘丁夺（前端开发工程师 / Frontend）
模块五 · 评测与交付            ``eval/`` ``tests/``               李俊贤 + 王子璇 + 刘丁夺（联合测试）
============================  ===============================  ==================================

新成员请先阅读 ``docs/技术设计文档.md``（架构、接口与参数），环境与部署问题查
``docs/用户使用手册.md`` 第 5 节 FAQ。
"""

__version__ = "0.3.0"

#: 各模块实现者，用于交付物出处标注
AUTHOR_BACKEND = "李俊贤"
AUTHOR_AGENT = "王子璇"
AUTHOR_FRONTEND = "刘丁夺"
AUTHOR_QA = "李俊贤 + 王子璇 + 刘丁夺"

#: 模块 → 负责人（便于脚本 / 前端展示出处）
MODULE_OWNERS = {
    "ingestion": AUTHOR_BACKEND,
    "retrieval": AUTHOR_BACKEND,
    "generation": AUTHOR_BACKEND,
    "agent": AUTHOR_AGENT,
    "tools": AUTHOR_AGENT,
    "frontend": AUTHOR_FRONTEND,
    "observability": AUTHOR_FRONTEND,
    "eval": AUTHOR_QA,
}
