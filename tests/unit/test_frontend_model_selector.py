"""侧边栏「生成模型」选择器：取值解析、候选列表、以及切换后 Agent 是否真的换模型。

为什么值得单独测：这个控件最容易出现"看起来能选、其实没生效"的假功能 ——
Agent 内部持有的 LLM 客户端在构造时定死，光改 session_state 不会换模型。
下面的用例把"选择器取值 → build_llm_client 参数 → Agent 持有的客户端"整条链路钉住。
"""

from __future__ import annotations

import json
import urllib.error

import pytest

from src.frontend.components import sidebar
from src.frontend.components.sidebar import (
    AUTO_CHOICE,
    LOCAL_PREFIX,
    OLLAMA_PREFIX,
    cached_llm_choices,
    default_llm_choice,
    split_llm_choice,
)


class TestSplitChoice:
    """选择器取值 → build_llm_client 参数。"""

    def test_ollama_choice_keeps_full_model_name(self) -> None:
        # 模型名本身含冒号（qwen2.5:7b），解析不能把它截断
        assert split_llm_choice(f"{OLLAMA_PREFIX}qwen2.5:7b") == {
            "provider": "ollama", "model": "qwen2.5:7b",
        }

    def test_local_choice_maps_to_local_model(self) -> None:
        assert split_llm_choice(f"{LOCAL_PREFIX}Qwen/Qwen2.5-1.5B-Instruct") == {
            "provider": "local", "local_model": "Qwen/Qwen2.5-1.5B-Instruct",
        }

    def test_auto_choice_leaves_provider_auto(self) -> None:
        assert split_llm_choice(AUTO_CHOICE) == {"provider": "auto"}


class TestDefaultChoice:
    def test_prefers_configured_ollama_model(self) -> None:
        choices = (f"{OLLAMA_PREFIX}qwen2.5:1.5b", f"{OLLAMA_PREFIX}qwen2.5:7b")
        from src.config import settings

        assert default_llm_choice(choices) == f"{OLLAMA_PREFIX}{settings.model.llm_model}"

    def test_falls_back_to_any_ollama_model(self) -> None:
        choices = (f"{OLLAMA_PREFIX}qwen2.5:1.5b", f"{LOCAL_PREFIX}Qwen/Qwen2.5-1.5B-Instruct")
        assert default_llm_choice(choices) == f"{OLLAMA_PREFIX}qwen2.5:1.5b"

    def test_falls_back_to_first_when_no_ollama(self) -> None:
        choices = (f"{LOCAL_PREFIX}Qwen/Qwen2.5-1.5B-Instruct",)
        assert default_llm_choice(choices) == choices[0]


class TestOllamaDiscovery:
    def test_lists_installed_models_sorted(self, monkeypatch) -> None:
        payload = {
            "models": [
                {"name": "qwen2.5:7b"},
                {"name": "qwen2.5:1.5b"},
                {"name": ""},                       # 脏数据要过滤掉
            ]
        }

        class FakeResponse:
            def read(self) -> bytes:
                return json.dumps(payload).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args) -> None:
                return None

        monkeypatch.setattr(sidebar.urllib.request, "urlopen", lambda *a, **k: FakeResponse())
        assert sidebar._ollama_models("http://127.0.0.1:11434") == ["qwen2.5:1.5b", "qwen2.5:7b"]

    @pytest.mark.parametrize("error", [urllib.error.URLError("refused"), TimeoutError("timeout")])
    def test_service_down_returns_empty_without_raising(self, monkeypatch, error) -> None:
        def boom(*args, **kwargs):
            raise error

        monkeypatch.setattr(sidebar.urllib.request, "urlopen", boom)
        # 服务没起时不能让界面抛异常，也不能卡住 —— 返回空列表即可
        assert sidebar._ollama_models("http://127.0.0.1:11434") == []

    def test_choices_never_empty(self, monkeypatch) -> None:
        """Ollama 不可用且本地无缓存时，仍要有可选项（否则下拉框会报错）。"""
        monkeypatch.setattr(sidebar, "_ollama_models", lambda *a, **k: [])
        monkeypatch.setattr(sidebar, "_local_models", lambda: [])
        cached_llm_choices.clear()                        # 清掉 cache_resource，避免命中旧结果
        choices = cached_llm_choices("http://127.0.0.1:11434")
        assert choices
        assert default_llm_choice(choices) in choices


class TestAppliesChoiceToAgent:
    """关键回归：选了模型要真的进到 build_llm_client 的参数里。"""

    def test_get_agent_passes_selected_model(self, monkeypatch) -> None:
        captured: dict[str, object] = {}

        def fake_build_llm_client(provider="auto", **kwargs):
            captured["provider"] = provider
            captured.update(kwargs)
            return object()

        def fake_build_agent(**kwargs):
            captured["agent_llm"] = kwargs.get("llm")
            return "AGENT"

        import src.generation as generation_module
        import src.agent as agent_module

        monkeypatch.setattr(generation_module, "build_llm_client", fake_build_llm_client)
        monkeypatch.setattr(agent_module, "build_agent", fake_build_agent)

        import src.frontend.app as app_module

        app_module.get_agent.clear()                      # cache_resource 需显式清理
        result = app_module.get_agent(**split_llm_choice(f"{OLLAMA_PREFIX}qwen2.5:1.5b"))

        assert result == "AGENT"
        assert captured["provider"] == "ollama"
        assert captured["model"] == "qwen2.5:1.5b"
        assert captured["agent_llm"] is not None, "选中的客户端必须传给 build_agent"

    def test_get_agent_survives_client_failure(self, monkeypatch) -> None:
        """客户端构造失败不能让界面崩 —— 交给 build_agent 走降级选择。"""
        import src.generation as generation_module
        import src.agent as agent_module

        def boom(**kwargs):
            raise RuntimeError("ollama 未启动")

        monkeypatch.setattr(generation_module, "build_llm_client", boom)
        monkeypatch.setattr(agent_module, "build_agent", lambda **kwargs: ("AGENT", kwargs.get("llm")))

        import src.frontend.app as app_module

        app_module.get_agent.clear()
        value, llm = app_module.get_agent(provider="ollama", model="qwen2.5:7b")
        assert value == "AGENT"
        assert llm is None, "构造失败时应显式传 None，让 Agent 自行选择后端"
