"""模块二 5.2.2 · LLM 客户端（含流式输出）。

对应方案"实现流式输出（SSE / Streamlit 打字机效果）"与"模型 API 调用失败时，
返回友好的错误提示与重试建议"。

提供五种客户端，按环境自动选择：

=========================  =================================================
客户端                      说明
=========================  OllamaClient                本地 Ollama 服务，逐 token 流式
TransformersLLMClient     torch + transformers 直接本地生成（**无需额外服务**）
OpenAICompatClient        云端 OpenAI 兼容接口（如 DashScope），可选降级
ExtractiveGenerator       纯离线抽取式生成器，零依赖、无模型，用于跑通链路与测试
NoopClient                永远失败，用于测试三级降级链路
=========================  =================================================

统一的"流式 + 结果收集"约定：``stream()`` 返回 ``(迭代器, GenerationState)``，
迭代器逐段产出文本，迭代结束后 ``state`` 中即为完整结果与用量统计。
这样前端可以边收边渲染，而后端仍能拿到完整答案用于日志与引用解析。
"""

from __future__ import annotations

import http.client
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

#: 设为 1 时打印 Ollama 调用内部分段耗时（排查性能问题用）
_TRACE = os.environ.get("DSH_TRACE_OLLAMA") == "1"


def _normalize_base_url(base_url: str) -> str:
    """把 base_url 中的 ``localhost`` 换成 ``127.0.0.1``。

    原因：Windows 上 ``localhost`` 优先解析为 IPv6 ``::1``，而 Ollama 只监听
    IPv4，导致每次请求先等 IPv6 连接超时（实测约 2 秒）才回退。换成 IPv4
    字面量后同一请求从 2050ms 降到 1~24ms。
    """
    normalized = base_url.rstrip("/")
    for scheme in ("http://", "https://"):
        if normalized.startswith(scheme + "localhost"):
            return normalized.replace(scheme + "localhost", scheme + "127.0.0.1", 1)
    return normalized
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from src.text_utils import estimate_tokens, split_sentences, tokenize


class LLMError(RuntimeError):
    """LLM 调用失败。携带对用户友好的建议文案，供降级策略直接展示。"""

    def __init__(self, message: str, *, suggestion: str = "", retryable: bool = True) -> None:
        super().__init__(message)
        self.suggestion = suggestion
        self.retryable = retryable


@dataclass
class GenerationOutput:
    """一次生成的完整结果。"""

    text: str = ""
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    finish_reason: str = ""
    attempts: int = 1
    error: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "text": self.text,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": round(self.latency_ms, 1),
            "finish_reason": self.finish_reason,
            "attempts": self.attempts,
        }
        if self.error:
            data["error"] = self.error
        return data


@dataclass
class GenerationState:
    """流式生成过程中逐步填充的状态对象。"""

    text: str = ""
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    start: float = field(default_factory=time.perf_counter)
    end: float = 0.0
    finish_reason: str = ""
    attempts: int = 1
    error: str = ""
    chunks: int = 0

    def append(self, piece: str) -> None:
        self.text += piece
        self.chunks += 1

    def finish(self, reason: str = "stop") -> None:
        self.end = time.perf_counter()
        self.finish_reason = reason

    @property
    def elapsed_ms(self) -> float:
        end = self.end or time.perf_counter()
        return (end - self.start) * 1000

    def to_output(self) -> GenerationOutput:
        return GenerationOutput(
            text=self.text,
            model=self.model,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens or estimate_tokens(self.text),
            latency_ms=self.elapsed_ms,
            finish_reason=self.finish_reason,
            attempts=self.attempts,
            error=self.error,
        )


class BaseLLMClient(ABC):
    """LLM 客户端统一接口。"""

    name: str = "base"

    @abstractmethod
    def generate(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> GenerationOutput:
        """同步生成完整回答。"""

    def stream(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> Tuple[Iterator[str], GenerationState]:
        """流式生成。默认实现：一次性生成后按句切块逐步产出。

        无法真正流式的后端（如离线抽取式生成器）继承此默认实现即可，
        前端仍能获得打字机效果。
        """
        state = GenerationState(model=self.name)
        state.prompt_tokens = sum(estimate_tokens(m.get("content", "")) for m in messages)

        def iterator() -> Iterator[str]:
            output = self.generate(messages, temperature=temperature,
                                   max_tokens=max_tokens, **kwargs)
            state.prompt_tokens = output.prompt_tokens or state.prompt_tokens
            state.completion_tokens = output.completion_tokens
            state.error = output.error
            state.attempts = output.attempts
            for sentence in _stream_chunks(output.text):
                state.append(sentence)
                yield sentence
            state.finish("stop" if not output.error else "error")

        return iterator(), state

    def is_available(self) -> bool:
        return True

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "available": self.is_available()}


def _stream_chunks(text: str, min_length: int = 12) -> List[str]:
    """把完整文本切成适合流式展示的小块（优先在标点处断开）。"""
    if not text:
        return []
    chunks: List[str] = []
    buffer = ""
    for char in text:
        buffer += char
        if char in "。！？；\n.!?;" and len(buffer) >= min_length:
            chunks.append(buffer)
            buffer = ""
    if buffer:
        chunks.append(buffer)
    return chunks


# --------------------------------------------------------------------------- #
# 实现一：Ollama（本地，默认）
# --------------------------------------------------------------------------- #
class OllamaClient(BaseLLMClient):
    """本地 Ollama 客户端。数据不出本机，符合方案的隐私要求。

    ⚠️ **务必用 ``127.0.0.1`` 而不是 ``localhost``（这是实测出来的关键点）**

    Windows 上 ``localhost`` 会先解析到 IPv6 的 ``::1``，而 Ollama 只监听 IPv4
    （``127.0.0.1:11434``）。于是每次请求都要先等 IPv6 连接超时约 **2 秒**才回退
    到 IPv4 —— 实测同一请求：

    - ``localhost``：request 阶段 2047~2061 ms
    - ``127.0.0.1``：request 阶段 1~24 ms

    相差约 2000 倍，且**表现为"Ollama 很慢"，实际是连接目标选择问题**。
    因此 ``__init__`` 会把 ``localhost`` 自动规范化为 ``127.0.0.1``。

    连接复用：**每次请求新建连接**即可（回环+IPv4 下开销约 1ms）。早期版本尝试
    复用长连接反而更慢 —— 服务端关闭的 socket 被复用时会先阻塞到超时
    （BadStatusLine），再走重试退避。如需复用可显式开启 ``reuse_connection``。
    """

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str = "http://127.0.0.1:11434",
        *,
        timeout: float = 180.0,
        max_retries: int = 2,
        keep_alive: str = "30m",
        reuse_connection: bool = False,
    ) -> None:
        self.model = model
        self.base_url = _normalize_base_url(base_url)
        self.timeout = timeout
        self.max_retries = max_retries
        self.keep_alive = keep_alive
        self.reuse_connection = reuse_connection
        self.name = f"ollama:{model}"
        self._connection: Optional[http.client.HTTPConnection] = None
        self._lock = threading.Lock()

        parts = urllib.parse.urlparse(self.base_url)
        self._host = parts.hostname or "127.0.0.1"
        self._port = parts.port or 11434

    # ------------------------------------------------------------------ #
    # 连接管理
    # ------------------------------------------------------------------ #
    def _get_connection(self) -> "http.client.HTTPConnection":
        """取得可用连接。

        默认每次都新建 —— 回环连接开销可忽略，而复用死连接会带来秒级延迟。
        """
        if not self.reuse_connection:
            self._connection = http.client.HTTPConnection(
                self._host, self._port, timeout=self.timeout
            )
            return self._connection
        if self._connection is None:
            self._connection = http.client.HTTPConnection(
                self._host, self._port, timeout=self.timeout
            )
        return self._connection

    def _reset_connection(self) -> None:
        if self._connection is not None:
            try:
                self._connection.close()
            except Exception:
                pass
            self._connection = None

    def close(self) -> None:
        self._reset_connection()

    def __del__(self) -> None:                      # pragma: no cover
        self._reset_connection()

    def is_available(self, timeout: float = 2.0) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=timeout):
                return True
        except Exception:
            return False

    def list_models(self) -> List[str]:
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return [m.get("name", "") for m in payload.get("models", [])]
        except Exception:
            return []

    def generate(self, messages, *, temperature=0.1, max_tokens=2048, **kwargs):
        state = GenerationState(model=self.name)
        iterator, state = self._request(messages, temperature=temperature,
                                        max_tokens=max_tokens, stream=False, **kwargs)
        for _ in iterator:
            pass
        return state.to_output()

    def stream(self, messages, *, temperature=0.1, max_tokens=2048, **kwargs):
        return self._request(messages, temperature=temperature,
                             max_tokens=max_tokens, stream=True, **kwargs)

    def _request(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        stream: bool,
        **kwargs: Any,
    ) -> Tuple[Iterator[str], GenerationState]:
        state = GenerationState(model=self.name)
        state.prompt_tokens = sum(estimate_tokens(m.get("content", "")) for m in messages)

        payload = {
            "model": self.model,
            "messages": list(messages),
            "stream": True,
            "keep_alive": kwargs.get("keep_alive", self.keep_alive),
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "top_p": kwargs.get("top_p", 0.9),
                "top_k": kwargs.get("top_k", 40),
            },
        }

        def iterator() -> Iterator[str]:
            last_error: Optional[Exception] = None
            for attempt in range(1, self.max_retries + 2):
                state.attempts = attempt
                try:
                    body = json.dumps(payload).encode("utf-8")
                    with self._lock:
                        connection = self._get_connection()
                        connection.request(
                            "POST", "/api/chat", body=body,
                            headers={"Content-Type": "application/json"},
                        )
                        response = connection.getresponse()
                    try:
                        for raw_line in response:
                            line = raw_line.decode("utf-8").strip()
                            if not line:
                                continue
                            try:
                                event = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            piece = (event.get("message") or {}).get("content", "")
                            if piece:
                                state.append(piece)
                                yield piece
                            if event.get("done"):
                                state.prompt_tokens = int(
                                    event.get("prompt_eval_count") or state.prompt_tokens
                                )
                                state.completion_tokens = int(
                                    event.get("eval_count") or estimate_tokens(state.text)
                                )
                                state.finish(event.get("done_reason") or "stop")
                                return
                    finally:
                        try:
                            response.close()
                        except Exception:
                            pass
                    state.finish("stop")
                    return
                except Exception as exc:
                    last_error = exc
                    if _TRACE:
                        print(f"[OllamaClient] 第 {attempt} 次尝试失败: "
                              f"{type(exc).__name__}: {exc}", file=sys.stderr)
                    self._reset_connection()      # 连接可能已失效，下次重建
                # 退避后重试。
                # 注意：连接类错误（服务端根本没收到请求）不需要退避 ——
                # 退避 sleep 只会把延迟叠加到用户身上（曾因此多出 0.5 秒）。
                retryable = isinstance(
                    last_error,
                    (http.client.HTTPException, ConnectionError, OSError),
                )
                if attempt <= self.max_retries and not retryable:
                    time.sleep(0.5 * attempt)

            state.error = str(last_error)
            state.finish("error")
            raise LLMError(
                f"Ollama 调用失败（已重试 {self.max_retries} 次）：{last_error}",
                suggestion=(
                    "请确认 Ollama 服务已启动（ollama serve），"
                    f"并已拉取模型：ollama pull {self.model}"
                ),
            ) from last_error

        return iterator(), state


# --------------------------------------------------------------------------- #
# 实现二·推荐：torch + transformers 原生本地生成
# --------------------------------------------------------------------------- #
class TransformersLLMClient(BaseLLMClient):
    """直接用 ``torch`` + ``transformers`` 在本地生成，**不依赖 Ollama 服务**。

    方案原文要求"全链路本地化部署 … 无需依赖任何云端 API"。Ollama 只是实现
    该目标的一种运行时；本类用本机已装的 torch(CUDA) + transformers 直接加载
    Qwen2.5 等开源模型，**同样满足"离线、私有数据不出本地、零 API 成本"**，
    且不引入额外服务进程。支持真正的逐 token 流式输出。

    显存受限时的自动降级顺序（4GB 显存场景很常见）：
    1. GPU + 4bit 量化（需 bitsandbytes）
    2. GPU + fp16
    3. GPU + ``device_map="auto"``（accelerate 自动分层，部分层放内存）
    4. CPU + fp32
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        *,
        device: Optional[str] = None,
        max_new_tokens: int = 1024,
        temperature: float = 0.1,
        top_p: float = 0.9,
        load_in_4bit: bool = False,
        local_files_only: bool = True,
        trust_remote_code: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self._torch = torch
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._lock = threading.Lock()

        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
        }
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, **load_kwargs)
        self._model, self._device, self._precision = self._load_model(
            AutoModelForCausalLM, model_name, device, load_in_4bit, load_kwargs
        )
        self.name = f"transformers:{Path(model_name).name}"

    def _load_model(self, model_cls: Any, model_name: str, device: Optional[str],
                    load_in_4bit: bool, load_kwargs: Dict[str, Any]):
        """按"能跑起来"优先的顺序尝试加载，记录实际使用的设备与精度。

        4GB 显存场景的实测教训：``device_map="auto"`` 会把超出显存的部分层落到
        内存，速度掉到 **0.5 tok/s**；而选出能**完全装进显存**的模型
        （Qwen2.5-1.5B fp16 约 2.87GB）可达 **18-22 tok/s**，相差约 37 倍。
        因此这里优先整模型上 GPU（不指定 device_map），放不下才退到分层加载。
        """
        import torch

        from src.retrieval.embeddings import resolve_device

        target = device or resolve_device()
        dtype = torch.float16 if target.startswith("cuda") else torch.float32
        attempts: List[Tuple[str, str, Dict[str, Any]]] = []

        if load_in_4bit:
            attempts.append(("4bit", target, {
                "quantization_config": self._bnb_config(),
                "device_map": "auto",
            }))
        if target.startswith("cuda"):
            attempts.append(("fp16", target, {"dtype": dtype}))
            attempts.append(("auto", target, {              # 放不下才分层
                "dtype": dtype, "device_map": "auto", "low_cpu_mem_usage": True,
            }))
        attempts.append(("fp32", "cpu", {"dtype": torch.float32,
                                         "low_cpu_mem_usage": True}))

        last_error: Optional[Exception] = None
        for label, dev, extra in attempts:
            try:
                model = model_cls.from_pretrained(model_name, **{**load_kwargs, **extra})
                model.eval()
                if label not in ("auto", "4bit"):
                    model.to(dev)
                    actual = dev
                else:
                    actual = str(next(model.parameters()).device)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return model, actual, label
            except Exception as exc:                      # 显存不足 / 缺依赖
                last_error = exc
                continue
        raise LLMError(
            f"无法加载本地模型 {model_name}：{last_error}",
            suggestion="可换更小的模型（如 Qwen2.5-1.5B-Instruct）或改用 CPU 推理",
            retryable=False,
        )

    @staticmethod
    def _bnb_config() -> Any:
        from transformers import BitsAndBytesConfig

        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype="float16",
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    def is_available(self) -> bool:
        return True

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info.update({
            "backend": "transformers",
            "device": self._device,
            "precision": self._precision,
        })
        return info

    def _build_inputs(self, messages: Sequence[Dict[str, str]]) -> Dict[str, Any]:
        """套用模型自带的对话模板（Qwen 等指令模型必须走 chat template）。"""
        prompt = self._tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True
        )
        return self._tokenizer(prompt, return_tensors="pt")

    def _gen_kwargs(self, max_tokens: int, temperature: float) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "max_new_tokens": min(max_tokens, self._max_new_tokens),
            "do_sample": temperature > 0,
            "pad_token_id": self._tokenizer.pad_token_id
            or self._tokenizer.eos_token_id,
        }
        if temperature > 0:
            kwargs["temperature"] = max(temperature, 1e-5)
            kwargs["top_p"] = self._top_p
        return kwargs

    def generate(self, messages, *, temperature=0.1, max_tokens=2048, **kwargs):
        torch = self._torch
        inputs = self._build_inputs(messages)
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        started = time.perf_counter()
        with self._lock, torch.inference_mode():
            output = self._model.generate(
                **inputs, **self._gen_kwargs(max_tokens, temperature)
            )
        generated = output[0][prompt_tokens:]
        text = self._tokenizer.decode(generated, skip_special_tokens=True)

        return GenerationOutput(
            text=text,
            model=self.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(generated.shape[-1]),
            latency_ms=(time.perf_counter() - started) * 1000,
            finish_reason="stop",
        )

    def stream(self, messages, *, temperature=0.1, max_tokens=2048, **kwargs):
        from transformers import TextIteratorStreamer

        state = GenerationState(model=self.name)
        inputs = self._build_inputs(messages)
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        state.prompt_tokens = int(inputs["input_ids"].shape[-1])

        streamer = TextIteratorStreamer(
            self._tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        errors: List[Exception] = []

        def worker() -> None:
            try:
                with self._torch.inference_mode():
                    self._model.generate(
                        **inputs,
                        **self._gen_kwargs(max_tokens, temperature),
                        streamer=streamer,
                    )
            except Exception as exc:
                errors.append(exc)
                streamer.end()

        def iterator() -> Iterator[str]:
            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            try:
                for piece in streamer:
                    if piece:
                        state.append(piece)
                        yield piece
            except Exception as exc:
                errors.append(exc)
            thread.join(timeout=2.0)

            if errors:
                state.error = str(errors[0])
                state.finish("error")
                return
            state.completion_tokens = state.completion_tokens or estimate_tokens(state.text)
            state.finish("stop")

        return iterator(), state

    def unload(self) -> None:
        """释放显存与内存（评测中切换模型时调用）。"""
        import gc

        try:
            self._model.to("cpu")
        except Exception:
            pass
        del self._model
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# 实现三：OpenAI 兼容接口（云端降级备用）
# --------------------------------------------------------------------------- #
class OpenAICompatClient(BaseLLMClient):
    """调用 OpenAI 兼容的 ``/v1/chat/completions``（如阿里云 DashScope）。

    ⚠️ 开启后问题与检索到的文献片段会发送到云端，涉及涉密文档时请勿使用。
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        *,
        timeout: float = 120.0,
        max_retries: int = 1,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.name = f"remote:{model}"

    def is_available(self) -> bool:
        return bool(self.base_url and self.api_key)

    def generate(self, messages, *, temperature=0.1, max_tokens=2048, **kwargs):
        iterator, state = self.stream(messages, temperature=temperature,
                                      max_tokens=max_tokens, **kwargs)
        for _ in iterator:
            pass
        return state.to_output()

    def stream(self, messages, *, temperature=0.1, max_tokens=2048, **kwargs):
        state = GenerationState(model=self.name)
        state.prompt_tokens = sum(estimate_tokens(m.get("content", "")) for m in messages)
        payload = {
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        def iterator() -> Iterator[str]:
            last_error: Optional[Exception] = None
            for attempt in range(1, self.max_retries + 2):
                state.attempts = attempt
                try:
                    request = urllib.request.Request(
                        f"{self.base_url}/v1/chat/completions",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {self.api_key}",
                        },
                    )
                    with urllib.request.urlopen(request, timeout=self.timeout) as response:
                        for raw_line in response:
                            line = raw_line.decode("utf-8").strip()
                            if not line.startswith("data:"):
                                continue
                            body = line[5:].strip()
                            if body == "[DONE]":
                                state.finish("stop")
                                return
                            try:
                                event = json.loads(body)
                            except json.JSONDecodeError:
                                continue
                            choices = event.get("choices") or [{}]
                            piece = (choices[0].get("delta") or {}).get("content") or ""
                            if piece:
                                state.append(piece)
                                yield piece
                            usage = event.get("usage")
                            if usage:
                                state.prompt_tokens = int(usage.get("prompt_tokens") or 0)
                                state.completion_tokens = int(
                                    usage.get("completion_tokens") or 0
                                )
                    state.finish("stop")
                    return
                except Exception as exc:
                    last_error = exc
                    if attempt <= self.max_retries:
                        time.sleep(0.5 * attempt)
            state.error = str(last_error)
            state.finish("error")
            raise LLMError(
                f"云端模型调用失败：{last_error}",
                suggestion="请检查网络、API Key 与额度；涉密文档请改用本地模型。",
            ) from last_error

        return iterator(), state


# --------------------------------------------------------------------------- #
# 实现三：离线抽取式生成器
# --------------------------------------------------------------------------- #
class ExtractiveGenerator(BaseLLMClient):
    """完全离线的"生成器"：从检索到的资料中抽取并拼接最相关的句子。

    **这不是在模拟大模型，而是在没有模型的机器上让整条链路可运行、可评测。**
    它严格只使用给定资料（因此天然不会幻觉），并如实标注引用编号，
    用于：

    - 单元测试与 CI（不依赖网络与 GPU）
    - 端到端联调（验证检索、引用解析、缓存、降级、日志是否打通）
    - 作为**对照基线**：实验报告中"抽取式 vs 生成式"的答案质量对比

    能力边界（必须如实说明）：只能摘录原文句子，不具备改写、归纳、
    跨文献推理与多跳推理能力，因此方案中的推理性问题它基本答不了。
    """

    def __init__(self, *, max_sentences: int = 5, min_score: float = 0.05) -> None:
        self.name = "extractive-offline"
        self.max_sentences = max_sentences
        self.min_score = min_score

    def generate(self, messages, *, temperature=0.1, max_tokens=2048, **kwargs):
        start = time.perf_counter()
        prompt = "\n".join(m.get("content", "") for m in messages)
        text = self._extract(prompt)
        return GenerationOutput(
            text=text,
            model=self.name,
            prompt_tokens=estimate_tokens(prompt),
            completion_tokens=estimate_tokens(text),
            latency_ms=(time.perf_counter() - start) * 1000,
            finish_reason="stop",
        )

    # 从 Prompt 中还原"问题 + 带编号的资料"，再按词项重叠度挑句子
    def _extract(self, prompt: str) -> str:
        question, blocks = _parse_prompt(prompt)
        if not blocks:
            return (
                "当前知识库中未找到相关文档。\n\n"
                "（离线抽取式生成器无法调用外部知识，请上传相关文献后重试。）"
            )

        query_terms = set(tokenize(question))
        scored: List[Tuple[float, int, str]] = []
        for index, block_text in blocks:
            for sentence in split_sentences(block_text):
                # 只收完整句子：过滤 Markdown 表格行、标题行等碎片，
                # 避免把「| Model | Top-1 |」这类内容当成答案
                if len(sentence) < 15 or sentence.lstrip().startswith(("#", "|", ">", "-")):
                    continue
                terms = set(tokenize(sentence))
                if not terms:
                    continue
                overlap = len(query_terms & terms) / max(len(query_terms), 1)
                if overlap < self.min_score:
                    continue
                # 归一化长度，避免长句总是胜出
                score = overlap + min(len(terms) / 200.0, 0.05)
                scored.append((score, index, sentence.strip()))

        if not scored:
            return (
                "根据当前知识库中的资料，无法确定该问题的答案。\n\n"
                f"检索到的资料（[1] 起）与问题的词项重叠度过低，"
                "建议换用更具体的问法或上传更相关的文献。"
            )

        scored.sort(key=lambda item: -item[0])
        picked: List[Tuple[int, str]] = []
        seen: set = set()
        for _, index, sentence in scored:
            key = sentence[:40]
            if key in seen:
                continue
            seen.add(key)
            picked.append((index, sentence))
            if len(picked) >= self.max_sentences:
                break

        lines = ["以下内容摘自知识库中的相关文献：", ""]
        for index, sentence in picked:
            lines.append(f"- {sentence} [{index}]")
        lines.append("")
        lines.append(
            "（说明：本回答由离线抽取式生成器产出，仅摘录原文，"
            "未做归纳与推理；启用本地大模型后可获得综合性的回答。）"
        )
        return "\n".join(lines)


def _parse_prompt(prompt: str) -> Tuple[str, List[Tuple[int, str]]]:
    """从 Prompt 文本中解析出问题与带编号的资料块。

    只解析到「【用户问题】」之前的部分，避免把模板自身的说明文字
    （输出格式要求等）误当成资料——那会让抽取式生成器把提示词当成答案。
    """
    import re

    # 截断到用户问题之前，得到纯资料区
    doc_region = re.split(r"\n*【用户问题】", prompt, maxsplit=1)[0]
    doc_region = re.sub(r"^\s*【资料】\s*", "", doc_region)

    # 反解出问题：先尝试"【用户问题】…【资料结束】"，再退回"到下一个【"之前
    question = ""
    if "【用户问题】" in prompt:
        tail = prompt.split("【用户问题】", 1)[1]
        stop = tail.find("【资料结束】")
        if stop < 0:
            stop = tail.find("【输出格式要求】")
        question = (tail[:stop] if stop >= 0 else tail).strip()

    blocks: List[Tuple[int, str]] = []
    for chunk in re.split(r"(?m)^\s*(?=\[\d+\]\s*(?:出处|来源))", doc_region):
        header = re.match(r"\[(\d+)\]", chunk.strip())
        if not header:
            continue
        body = re.sub(r"(?m)^\s*\[\d+\]\s*(?:出处|来源)：[^\n]*\n?", "", chunk.strip())
        if body.strip():
            blocks.append((int(header.group(1)), body.strip()))
    return question, blocks


# --------------------------------------------------------------------------- #
# 实现四：永远失败（测试降级链路）
# --------------------------------------------------------------------------- #
class NoopClient(BaseLLMClient):
    """始终抛出 :class:`LLMError`，用于验证三级降级策略是否生效。"""

    def __init__(self, message: str = "模拟模型不可用") -> None:
        self.name = "noop"
        self._message = message

    def is_available(self) -> bool:
        return False

    def generate(self, messages, *, temperature=0.1, max_tokens=2048, **kwargs):
        raise LLMError(self._message, suggestion="这是测试用客户端，请勿在生产环境使用。")

    def stream(self, messages, *, temperature=0.1, max_tokens=2048, **kwargs):
        state = GenerationState(model=self.name)

        def iterator() -> Iterator[str]:
            state.error = self._message
            state.finish("error")
            raise LLMError(self._message, suggestion="这是测试用客户端。")
            yield ""            # pragma: no cover

        return iterator(), state


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #
def build_llm_client(
    provider: str = "auto",
    *,
    model: str = "qwen2.5:7b",
    base_url: str = "http://localhost:11434",
    api_key: str = "",
    remote_model: str = "qwen-plus",
    local_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    **kwargs: Any,
) -> BaseLLMClient:
    """按可用性选择客户端。

    Args:
        provider: ``auto`` / ``ollama`` / ``local``（transformers 本地生成）
            / ``remote`` / ``extractive`` / ``noop``。
        model: Ollama 模型名（provider=ollama 或 auto 时使用）。
        local_model: transformers 直接加载的模型名或本地路径。默认
            ``Qwen2.5-1.5B-Instruct``（fp16 约 2.87GB）—— 实测在 4GB 显存上可
            **整模型驻留 GPU** 达 18-22 tok/s；3B 及以上会因分层推理降到 0.5 tok/s。
        ``auto`` 顺序：Ollama（若服务可用）→ 本地 transformers（若模型已在本地缓存）
            → 云端（若配置了 Key）→ 离线抽取式。

    注意：``auto`` 不会为本地 transformers 路径联网下载模型 —— 必须先用
    ``python -m scripts.fetch_models``（``--check`` 只看本地是否有，``--small`` /
    ``--large`` 按显存档位下载，国内自动走 hf-mirror.com）把权重下到本地。
    """
    if provider == "extractive":
        return ExtractiveGenerator(**kwargs)
    if provider == "noop":
        return NoopClient()
    if provider == "remote":
        return OpenAICompatClient(remote_model or model, base_url=base_url, api_key=api_key)
    if provider == "ollama":
        return OllamaClient(model=model, base_url=base_url)
    if provider in ("local", "transformers"):
        return TransformersLLMClient(local_model, **kwargs)

    # auto —— 依次尝试可用后端
    client = OllamaClient(model=model, base_url=base_url)
    if client.is_available():
        return client

    try:
        from src.retrieval.embeddings import model_available_locally

        if model_available_locally(local_model):
            return TransformersLLMClient(local_model, **kwargs)
    except Exception:
        pass

    if api_key:
        remote = OpenAICompatClient(remote_model, base_url=base_url, api_key=api_key)
        if remote.is_available():
            return remote
    return ExtractiveGenerator()
