"""normalize_localhost 的单元测试。

回归背景：同一个函数曾在 llm_client 与 embeddings 里各存一份，修 Windows IPv6
超时的时候只改了一处，另一处继续慢 2 秒。合并后再加这组用例钉住行为。
"""

from src.net_utils import normalize_localhost


def test_http_localhost_is_replaced():
    assert normalize_localhost("http://localhost:11434") == "http://127.0.0.1:11434"


def test_https_localhost_is_replaced():
    assert normalize_localhost("https://localhost/api") == "https://127.0.0.1/api"


def test_non_localhost_is_untouched():
    url = "http://192.168.1.10:11434"
    assert normalize_localhost(url) == url


def test_path_containing_localhost_is_untouched():
    url = "http://example.com/localhost/status"
    assert normalize_localhost(url) == url


def test_trailing_slash_stripped_only_when_requested():
    # 默认保留末尾斜杠，但主机名照样归一化
    assert normalize_localhost("http://localhost:11434/") == "http://127.0.0.1:11434/"
    assert (
        normalize_localhost("http://localhost:11434/", strip_trailing_slash=True)
        == "http://127.0.0.1:11434"
    )
