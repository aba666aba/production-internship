"""URL 归一化小工具。

这个函数原来在 generation/llm_client.py 与 retrieval/embeddings.py 里各写了一份，
两处逻辑相同、注释不同，改一处很容易漏另一处。统一到这里，并补上单元测试。

为什么需要它：Windows 上 localhost 优先解析为 IPv6 ::1，而 Ollama 只监听
IPv4 127.0.0.1，于是每次请求都要先等 IPv6 连接超时（实测约 2 秒）才回退。
换成 IPv4 字面量后，同一请求从 ~2050ms 降到 1~24ms。
"""

from __future__ import annotations


def normalize_localhost(url: str, *, strip_trailing_slash: bool = False) -> str:
    """把 URL 开头的主机名 localhost 换成 127.0.0.1。

    Args:
        url: 待归一化的地址，例如 http://localhost:11434。
        strip_trailing_slash: 是否同时去掉末尾的斜杠。

    只替换开头的主机部分（http://localhost / https://localhost），
    不做全文替换 —— 路径里出现 localhost 时不应被改写。
    """
    normalized = url.rstrip("/") if strip_trailing_slash else url
    for scheme in ("http://", "https://"):
        if normalized.startswith(scheme + "localhost"):
            return normalized.replace(scheme + "localhost", scheme + "127.0.0.1", 1)
    return normalized
