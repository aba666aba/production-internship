"""联网搜索工具（方案 5.3.2 第 7 项，可选，需联网）。

用途：回答"知识库之外"的问题（最新进展、期刊官网信息等）。
Agent 的路由实验里，它是"本地知识库不够用时的兜底工具"。

实现与边界
----------
- 优先用 ``ddgs`` / ``duckduckgo_search`` 包（若已安装），否则回退到
  DuckDuckGo 的 HTML 接口（stdlib ``urllib`` + ``html.parser`` 解析）。
- **离线/被墙时不会挂起**：连接超时默认 6 秒，失败即返回失败结果并建议改用
  ``kb_search``；``is_available()`` 会用 1 秒的 TCP 探测（结果缓存 60 秒），
  离线环境下该工具直接不出现在 Agent 的工具清单里，白跑一轮推理的机会就没了。
- 环境变量 ``WEB_SEARCH_ENABLED=false`` 可整体关闭（默认开启）。

注意：本项目以"数据不出本地"为卖点，联网搜索会把查询词发到外部，
默认不应参与论文内部问答；只在用户明确要求查外部资料时使用。
"""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional

from src.tools.base import BaseTool, ToolError, ToolResult

_DDG_HTML_ENDPOINT = "https://html.duckduckgo.com/html/"
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_PROBE_TTL_SECONDS = 60.0


class _DuckDuckGoHTMLParser(HTMLParser):
    """从 DuckDuckGo HTML 结果页里抽取标题/链接/摘要。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: List[Dict[str, str]] = []
        self._current: Optional[Dict[str, str]] = None
        self._capture: str = ""
        self._buffer: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[tuple]) -> None:
        if tag != "a":
            if tag in {"div", "td"} and self._capture == "snippet":
                pass
            return
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if "result__a" in classes:
            self._current = {"title": "", "url": attributes.get("href", ""), "snippet": ""}
            self._capture = "title"
            self._buffer = []

    def handle_endtag(self, tag: str) -> None:
        if tag != "a":
            return
        if self._capture == "title" and self._current is not None:
            self._current["title"] = "".join(self._buffer).strip()
            self._buffer = []
            self._capture = ""
        elif self._capture == "snippet" and self._current is not None:
            self._current["snippet"] = "".join(self._buffer).strip()
            self._buffer = []
            self._capture = ""
            if self._current["title"]:
                self.results.append(self._current)
            self._current = None

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._buffer.append(data)

    def feed_snippet_start(self, attributes: Dict[str, Any]) -> None:  # pragma: no cover
        self._capture = "snippet"


class _SnippetAwareParser(_DuckDuckGoHTMLParser):
    """在基础解析上加一层：``result__snippet`` 元素内的文本作为摘要。"""

    def handle_starttag(self, tag: str, attrs: List[tuple]) -> None:
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if "result__snippet" in classes and self._current is not None:
            self._capture = "snippet"
            self._buffer = []
            return
        super().handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        if self._capture == "snippet" and self._current is not None and tag in {"a", "div", "td", "span"}:
            self._current["snippet"] = "".join(self._buffer).strip()
            self._buffer = []
            self._capture = ""
            if self._current.get("title"):
                self.results.append(self._current)
            self._current = None
            return
        super().handle_endtag(tag)


def _decode_ddg_url(href: str) -> str:
    """把 DDG 的跳转链接还原成真实 URL。"""
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        query = urllib.parse.parse_qs(parsed.query)
        target = query.get("uddg") or []
        if target:
            return urllib.parse.unquote(target[0])
    return href


def _env_enabled(default: bool = True) -> bool:
    raw = os.environ.get("WEB_SEARCH_ENABLED")
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class WebSearchTool(BaseTool):
    """联网搜索（DuckDuckGo）。离线时自动标记为不可用。"""

    name = "web_search"
    description = (
        "联网搜索公开资料（DuckDuckGo）。仅当本地知识库无法回答、且用户明确需要外部信息时使用。"
        "返回标题、链接与摘要。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "搜索关键词。"},
            "max_results": {"type": "integer", "description": "返回条数，默认 5，最多 10。"},
        },
        "required": ["query"],
    }
    aliases = {"q": "query", "input": "query", "question": "query", "text": "query", "top_k": "max_results"}
    primary_parameter = "query"
    requires_network = True

    def __init__(
        self,
        *,
        enabled: Optional[bool] = None,
        timeout: float = 6.0,
        probe_timeout: float = 1.0,
        default_max_results: int = 5,
    ) -> None:
        self._enabled = _env_enabled(True) if enabled is None else bool(enabled)
        self.timeout = timeout
        self.probe_timeout = probe_timeout
        self.default_max_results = default_max_results
        self._probe_result: Optional[bool] = None
        self._probe_at = 0.0

    # ------------------------------------------------------------------ #
    def _network_ok(self) -> bool:
        now = time.monotonic()
        if self._probe_result is not None and (now - self._probe_at) < _PROBE_TTL_SECONDS:
            return self._probe_result
        ok = False
        try:
            with socket.create_connection(("html.duckduckgo.com", 443), timeout=self.probe_timeout):
                ok = True
        except OSError:
            ok = False
        self._probe_result = ok
        self._probe_at = now
        return ok

    def is_available(self) -> bool:
        if not self._enabled:
            return False
        return self._network_ok()

    def unavailable_reason(self) -> str:
        if not self._enabled:
            return "已通过 WEB_SEARCH_ENABLED=false 关闭"
        return "当前网络无法访问 DuckDuckGo（离线环境下属正常现象）"

    # ------------------------------------------------------------------ #
    def run(self, query: str, max_results: Any = None, **kwargs: Any) -> ToolResult:
        text = (query or "").strip()
        if not text:
            raise ToolError("搜索关键词为空", suggestion="请给出要搜索的关键词。")
        try:
            limit = int(max_results) if max_results is not None else self.default_max_results
        except (TypeError, ValueError):
            limit = self.default_max_results
        limit = max(1, min(limit, 10))

        backend = "duckduckgo-html"
        results: List[Dict[str, str]] = []
        package_error = ""
        results = self._search_with_package(text, limit)
        if results:
            backend = "ddgs-package"
        else:
            package_error = "未安装 ddgs/duckduckgo_search 或调用失败"
            results = self._search_with_html(text, limit)

        if not results:
            raise ToolError(
                f"联网搜索没有返回结果（query={text}；{package_error}）",
                suggestion="检查网络或更换关键词；论文内部问题请改用 kb_search。",
                retryable=True,
            )

        lines = [f"联网搜索「{text}」共 {len(results)} 条结果：", ""]
        for index, item in enumerate(results, start=1):
            lines.append(f"{index}. {item['title']}")
            lines.append(f"   {item['url']}")
            if item.get("snippet"):
                lines.append(f"   {item['snippet']}")
        lines.append("")
        lines.append("（提示：联网结果未经本地知识库校验，引用前请核对原文。）")

        return ToolResult(
            ok=True,
            content="\n".join(lines),
            metadata={
                "query": text,
                "backend": backend,
                "results": results,
                "count": len(results),
                "network": True,
            },
        )

    # ------------------------------------------------------------------ #
    def _search_with_package(self, query: str, limit: int) -> List[Dict[str, str]]:
        """优先用已安装的第三方包（若有），失败则返回空列表走 HTML 回退。"""
        try:
            from ddgs import DDGS                             # type: ignore
        except Exception:                                     # noqa: BLE001
            try:
                from duckduckgo_search import DDGS            # type: ignore
            except Exception:                                 # noqa: BLE001
                return []
        try:
            with DDGS() as client:
                raw = list(client.text(query, max_results=limit))
        except Exception:                                     # noqa: BLE001
            return []
        items: List[Dict[str, str]] = []
        for entry in raw:
            items.append(
                {
                    "title": str(entry.get("title", "")).strip(),
                    "url": str(entry.get("href") or entry.get("url") or "").strip(),
                    "snippet": str(entry.get("body") or entry.get("snippet") or "").strip(),
                }
            )
        return [item for item in items if item["url"]][:limit]

    def _search_with_html(self, query: str, limit: int) -> List[Dict[str, str]]:
        payload = urllib.parse.urlencode({"q": query, "kl": "wt-wt"}).encode("utf-8")
        request = urllib.request.Request(
            _DDG_HTML_ENDPOINT,
            data=payload,
            headers={
                "User-Agent": _USER_AGENT,
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                html = response.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise ToolError(
                f"联网搜索请求失败：{exc}",
                suggestion="确认网络可用；离线环境下请使用 kb_search。",
                retryable=True,
            ) from exc

        parser = _SnippetAwareParser()
        try:
            parser.feed(html)
        except Exception:                                     # noqa: BLE001 - 解析失败不该致命
            pass

        items: List[Dict[str, str]] = []
        for entry in parser.results:
            url = _decode_ddg_url(entry.get("url", ""))
            if not url or not entry.get("title"):
                continue
            items.append(
                {
                    "title": entry["title"],
                    "url": url,
                    "snippet": entry.get("snippet", ""),
                }
            )
            if len(items) >= limit:
                break
        return items
