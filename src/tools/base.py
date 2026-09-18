"""模块三 · 工具基类与注册表（对应方案 5.3.2）。

设计要点
--------
1. **统一接口**：所有工具实现 ``name`` / ``description`` / ``parameters`` /
   ``run(**kwargs)``，ReAct 循环只认这四项，不关心工具内部实现。
2. **参数 schema 用 JSON Schema 子集**：既能把工具描述渲染进 Prompt，
   也能在调用前校验参数（小模型经常漏参数、写错类型、传别名）。
3. **容错优先**：``safe_run`` 负责参数校正、异常兜底与计时，
   永远返回 :class:`ToolResult` 而不抛异常 —— 工具失败必须变成一次
   "失败的 Observation"，让 Agent 有机会自我修正，而不是中断整个流程。
4. **跨模块数据结构统一**：工具返回的附加信息放 ``metadata``，
   且必须是可 JSON 序列化的普通数据（方案 5.4.1 要求），
   这样前端轨迹树与可观测层可以直接消费。
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

# 回填给模型的 Observation 文本上限（防止一次工具输出吃掉整个上下文）
MAX_OBSERVATION_CHARS = 1500

# 模型常见的参数别名 → 规范参数名（按工具声明，见 BaseTool.aliases）
GENERIC_ALIASES: Dict[str, str] = {
    "input": "query",
    "q": "query",
    "question": "query",
    "prompt": "query",
    "keyword": "keywords",
    "args": "arguments",
    "argument": "arguments",
    "params": "arguments",
    "tool": "name",
}


@dataclass
class ToolResult:
    """一次工具调用的结果。

    Attributes:
        ok: 是否成功。失败时 ``error`` 必须写明原因，且内容要能让模型据此修正。
        content: 给模型/用户看的正文（自然语言）。
        tool: 工具名。
        metadata: 结构化附加信息（引用列表、耗时、原始分数等），可 JSON 序列化。
        error: 失败原因（成功时为空串）。
        elapsed_ms: 本次执行耗时（毫秒）。
        attempts: 实际尝试次数（重试后 > 1）。
        truncated: 回填给模型时是否被截断。
    """

    ok: bool = True
    content: str = ""
    tool: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    elapsed_ms: float = 0.0
    attempts: int = 1
    truncated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "content": self.content,
            "tool": self.tool,
            "metadata": self.metadata,
            "error": self.error,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "attempts": self.attempts,
            "truncated": self.truncated,
        }

    def to_observation(self, max_chars: int = MAX_OBSERVATION_CHARS) -> str:
        """渲染成 ReAct 的 Observation 文本。

        失败结果也要给出可读文本 —— Agent 看到 "工具失败 + 原因 + 建议" 才可能
        换一种调用方式或改用别的工具。
        """
        if not self.ok:
            lines = [f"工具 {self.tool} 调用失败：{self.error or '未知错误'}"]
            if self.content:
                lines.append(self.content)
            return "\n".join(lines)

        text = self.content or "（工具返回空内容）"
        if max_chars and len(text) > max_chars:
            self.truncated = True
            text = text[:max_chars].rstrip() + f"…（已截断，原文 {len(self.content)} 字符）"
        return text

    @classmethod
    def failure(
        cls, tool: str, error: str, *, content: str = "", **metadata: Any
    ) -> "ToolResult":
        return cls(ok=False, tool=tool, error=error, content=content, metadata=dict(metadata))


class ToolError(RuntimeError):
    """工具内部可预期的失败（参数非法、依赖缺失、外部服务不可用等）。

    与未预期异常的区别：``ToolError`` 的文案是写给模型/用户看的，
    会被原样放进失败的 Observation；建议文案由 :attr:`suggestion` 携带。
    """

    def __init__(self, message: str, *, suggestion: str = "", retryable: bool = False) -> None:
        super().__init__(message)
        self.suggestion = suggestion
        self.retryable = retryable

    def describe(self) -> str:
        return f"{self}" + (f"（建议：{self.suggestion}）" if self.suggestion else "")


# --------------------------------------------------------------------------- #
# JSON Schema 子集校验
# --------------------------------------------------------------------------- #
_TYPE_MAP: Dict[str, tuple] = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "array": (list, tuple),
    "object": (dict,),
}


def _coerce(value: Any, expected: str) -> Any:
    """按 schema 做宽松类型转换；无法转换时原样返回（交由校验报错）。

    小模型常把数字写成字符串（``"5"``）、把布尔写成 ``"true"``，
    这里能救就救，救不了就走校验失败路径。
    """
    if value is None:
        return None
    if expected == "integer" and isinstance(value, str):
        text = value.strip()
        if text.lstrip("+-").isdigit():
            return int(text)
    if expected == "number" and isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return value
    if expected == "boolean" and isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    if expected == "array" and isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, list):
                return parsed
        if "," in text:
            return [part.strip() for part in text.split(",") if part.strip()]
    return value


def validate_value(value: Any, schema: Mapping[str, Any], *, path: str = "") -> List[str]:
    """按 schema 校验单个值，返回错误说明列表（空列表表示通过）。"""
    errors: List[str] = []
    expected = str(schema.get("type", "")).strip()

    enum = schema.get("enum")
    if enum and value not in enum:
        errors.append(f"{path or '参数'} 取值必须是 {list(enum)} 之一，实际为 {value!r}")

    if expected and expected in _TYPE_MAP:
        allowed = _TYPE_MAP[expected]
        # bool 是 int 的子类，单独处理避免 True 被当成整数通过
        if isinstance(value, bool) and expected in {"number", "integer"}:
            errors.append(f"{path or '参数'} 应为 {expected}，实际为布尔值")
            return errors
        if not isinstance(value, allowed):
            errors.append(
                f"{path or '参数'} 应为 {expected}，实际为 {type(value).__name__}（{value!r}）"
            )
            return errors

    if expected == "array" and isinstance(value, (list, tuple)):
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for index, item in enumerate(value):
                errors.extend(
                    validate_value(item, item_schema, path=f"{path or '参数'}[{index}]")
                )
        min_items = schema.get("minItems")
        if isinstance(min_items, int) and len(value) < min_items:
            errors.append(f"{path or '参数'} 至少需要 {min_items} 项，实际 {len(value)} 项")

    if expected == "object" and isinstance(value, Mapping):
        errors.extend(validate_object(value, schema, path=path))

    return errors


def validate_object(
    arguments: Mapping[str, Any], schema: Mapping[str, Any], *, path: str = ""
) -> List[str]:
    """校验对象参数：必填项、未知键、各字段类型。"""
    errors: List[str] = []
    properties = schema.get("properties") or {}
    required = schema.get("required") or []

    for key in required:
        value = arguments.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            errors.append(f"缺少必填参数 {path}{key}")

    for key, value in arguments.items():
        if key not in properties:
            if schema.get("additionalProperties", True) is False:
                errors.append(f"不支持的参数 {path}{key}，可用参数：{sorted(properties)}")
            continue
        sub_schema = properties.get(key)
        if isinstance(sub_schema, Mapping):
            errors.extend(validate_value(value, sub_schema, path=f"{path}{key}"))
    return errors


# --------------------------------------------------------------------------- #
# 工具基类
# --------------------------------------------------------------------------- #
class BaseTool(ABC):
    """工具统一接口。

    子类必须声明 ``name`` / ``description``，并实现 :meth:`run`。
    ``parameters`` 为 JSON Schema 子集，形如::

        parameters = {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "检索问题"}},
            "required": ["query"],
        }
    """

    name: str = ""
    description: str = ""
    parameters: Dict[str, Any] = {"type": "object", "properties": {}}
    # 参数别名 → 规范名（小模型常自造参数名，例如把 query 写成 input）
    aliases: Dict[str, str] = {}
    # 模型直接给了一个字符串（而非对象）时，这个字符串应该落到哪个参数上；
    # 留空表示"该工具没有天然的主参数"，此时忽略这个裸字符串、按默认参数执行
    primary_parameter: str = ""
    requires_network: bool = False
    # 是否允许并行调用（有副作用/依赖全局状态的工具应设为 False）
    parallel_safe: bool = True
    # 由 Agent 运行时注入、不需要模型填写的参数（如 session_id）——
    # 模型反复写错这类参数没有意义，交给执行器统一补齐
    context_parameters: Sequence[str] = ()
    # 是否拒绝 schema 之外的参数：默认拒绝，避免模型写了不存在的参数却以为生效
    strict_parameters: bool = True

    # ---------------- schema 辅助 ---------------- #
    @classmethod
    def property_schema(cls, key: str) -> Dict[str, Any]:
        properties = cls.parameters.get("properties") or {}
        schema = properties.get(key)
        return dict(schema) if isinstance(schema, Mapping) else {}

    @classmethod
    def required_parameters(cls) -> List[str]:
        return list(cls.parameters.get("required") or [])

    @classmethod
    def parameter_names(cls) -> List[str]:
        return list((cls.parameters.get("properties") or {}).keys())

    def spec(self) -> Dict[str, Any]:
        """工具说明（供 Prompt 渲染与前端展示）。"""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": json.loads(json.dumps(self.parameters, ensure_ascii=False)),
            "requires_network": self.requires_network,
            "available": self.is_available(),
        }

    def prompt_line(self) -> str:
        """渲染成 System Prompt 中的一行工具说明。"""
        properties = self.parameters.get("properties") or {}
        required = set(self.required_parameters())
        pieces: List[str] = []
        for key, schema in properties.items():
            kind = str(schema.get("type", "string"))
            mark = "" if key in required else "（可选）"
            pieces.append(f"{key}: {kind}{mark}")
        signature = ", ".join(pieces)
        return f"- {self.name}({signature})：{self.description}"

    def is_available(self) -> bool:
        """工具当前是否可用（缺依赖/缺模型时应返回 False 并说明原因）。"""
        return True

    def unavailable_reason(self) -> str:
        return ""

    # ---------------- 调用入口 ---------------- #
    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult:
        """执行工具。实现里可直接返回 :class:`ToolResult`，也可抛 :class:`ToolError`。"""

    def coerce_arguments(self, arguments: Any) -> Dict[str, Any]:
        """把模型给的原始 arguments 校正为规范的 kwargs。

        处理三类常见脏输入：

        1. 直接给了字符串（``"ViT 的 patch 多大"``）→ 映射到唯一必填参数；
        2. 用了别名（``input`` / ``question``）→ 换成规范名；
        3. 字符串形式的数字/布尔 → 按 schema 转成目标类型。
        """
        raw: Mapping[str, Any]
        if arguments is None:
            raw = {}
        elif isinstance(arguments, Mapping):
            raw = arguments
        elif isinstance(arguments, str):
            text = arguments.strip()
            parsed: Any = None
            if text.startswith("{"):
                try:
                    parsed = json.loads(text)
                except ValueError:
                    parsed = None
            if isinstance(parsed, Mapping):
                raw = parsed
            else:
                # 裸字符串：只有声明了主参数的工具才接收（例如 kb_search 收 query），
                # 否则忽略 —— 否则「现在几点」会被当成 current_time 的 format 参数
                target = self._bare_string_target()
                return {target: arguments} if target else {}
        else:
            return {"arguments": arguments}

        mapping = {**GENERIC_ALIASES, **self.aliases}
        properties = self.parameters.get("properties") or {}
        result: Dict[str, Any] = {}
        unknown: Dict[str, Any] = {}

        for key, value in raw.items():
            canonical = key if key in properties else mapping.get(key, key)
            if canonical not in properties:
                unknown[key] = value
                continue
            expected = str((properties.get(canonical) or {}).get("type", ""))
            result[canonical] = _coerce(value, expected) if expected else value

        # 唯一必填参数缺失、却多给了一个字符串参数时，认定为模型的参数名笔误
        required = self.required_parameters()
        if len(required) == 1 and required[0] not in result:
            for key, value in unknown.items():
                if isinstance(value, str) and value.strip():
                    result[required[0]] = value
                    unknown.pop(key)
                    break
        # 严格模式下把多余参数交回校验环节，让模型收到"你写了不存在的参数"的反馈；
        # 宽松模式则直接丢弃（工具实现里通常有 **kwargs 兜底）
        if self.strict_parameters:
            result.update(unknown)
        return result

    def _bare_string_target(self) -> Optional[str]:
        """裸字符串参数应落到哪个参数名（没有则返回 None，即忽略）。"""
        properties = self.parameters.get("properties") or {}
        if self.primary_parameter and self.primary_parameter in properties:
            return self.primary_parameter
        string_required = [
            key for key in self.required_parameters()
            if key in properties and str((properties.get(key) or {}).get("type", "")) == "string"
        ]
        return string_required[0] if len(string_required) == 1 else None

    def safe_run(self, arguments: Any = None, **kwargs: Any) -> ToolResult:
        """带参数校正、校验、异常兜底与计时的执行入口（Agent 只调这个）。"""
        started = time.perf_counter()
        merged = self.coerce_arguments(arguments)
        merged.update(kwargs)

        errors = validate_object(merged, self.validation_schema())
        if errors:
            return ToolResult.failure(
                self.name,
                "参数校验未通过：" + "；".join(errors),
                content=self.usage_hint(),
                elapsed_ms=(time.perf_counter() - started) * 1000,
                invalid_arguments=merged,
            )

        if not self.is_available():
            reason = self.unavailable_reason() or "当前环境不具备该工具的依赖"
            return ToolResult.failure(
                self.name,
                f"工具不可用：{reason}",
                content=self.usage_hint(),
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )

        try:
            result = self.run(**merged)
        except ToolError as exc:
            return ToolResult.failure(
                self.name,
                exc.describe(),
                content=self.usage_hint(),
                elapsed_ms=(time.perf_counter() - started) * 1000,
                retryable=exc.retryable,
            )
        except Exception as exc:                     # noqa: BLE001 —— 工具失败不得中断 Agent
            return ToolResult.failure(
                self.name,
                f"工具内部异常（{type(exc).__name__}）：{exc}",
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )

        if not isinstance(result, ToolResult):
            result = ToolResult(ok=True, content=str(result), tool=self.name)
        result.tool = result.tool or self.name
        result.elapsed_ms = result.elapsed_ms or (time.perf_counter() - started) * 1000
        return result

    def usage_hint(self) -> str:
        """参数错误时回给模型的用法提示。"""
        properties = self.parameters.get("properties") or {}
        required = set(self.required_parameters())
        parts = []
        for key, schema in properties.items():
            desc = schema.get("description", "")
            flag = "必填" if key in required else "可选"
            parts.append(f"{key}（{flag}，{schema.get('type', 'string')}）{desc}")
        return f"{self.name} 的参数用法：" + "；".join(parts)

    def validation_schema(self) -> Dict[str, Any]:
        """实际用于校验的 schema（严格模式下禁止 schema 之外的参数）。

        ``context_parameters`` 由 Agent 运行时注入（如 session_id），模型看不到、
        也不该在 Prompt 里要求它，因此这里临时把它们加进 schema 的允许列表 ——
        否则注入的上下文会被严格校验拦下，导致工具"莫名失败"。
        """
        if not self.strict_parameters:
            return self.parameters
        properties = dict(self.parameters.get("properties") or {})
        for key in self.context_parameters or ():
            properties.setdefault(key, {"type": "string"})
        return {**self.parameters, "properties": properties, "additionalProperties": False}


# --------------------------------------------------------------------------- #
# 注册表
# --------------------------------------------------------------------------- #
class ToolRegistry:
    """工具注册表：Agent 通过工具名查找并调用工具。"""

    def __init__(self, tools: Iterable[BaseTool] = ()) -> None:
        self._tools: Dict[str, BaseTool] = {}
        self.register_many(tools)

    # ---------------- 增删查 ---------------- #
    def register(self, tool: BaseTool, *, replace: bool = False) -> BaseTool:
        if not getattr(tool, "name", ""):
            raise ValueError("工具必须声明非空的 name")
        if tool.name in self._tools and not replace:
            raise ValueError(f"工具名重复：{tool.name}（如需覆盖请传 replace=True）")
        self._tools[tool.name] = tool
        return tool

    def register_many(self, tools: Iterable[BaseTool]) -> "ToolRegistry":
        for tool in tools:
            self.register(tool, replace=True)
        return self

    def unregister(self, name: str) -> bool:
        return self._tools.pop(name, None) is not None

    def get(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def require(self, name: str) -> BaseTool:
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"未注册的工具：{name}")
        return tool

    def names(self) -> List[str]:
        return list(self._tools.keys())

    def tools(self) -> List[BaseTool]:
        return list(self._tools.values())

    def subset(self, names: Sequence[str]) -> "ToolRegistry":
        return ToolRegistry([self.require(n) for n in names if n in self._tools])

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self) -> Iterator[BaseTool]:
        return iter(self._tools.values())

    # ---------------- 展示与调用 ---------------- #
    def describe(self) -> List[Dict[str, Any]]:
        return [tool.spec() for tool in self._tools.values()]

    def prompt_block(self, *, include_unavailable: bool = False) -> str:
        """渲染 System Prompt 里的「可用工具」段落。"""
        lines: List[str] = []
        for tool in self._tools.values():
            if not tool.is_available() and not include_unavailable:
                continue
            line = tool.prompt_line()
            if not tool.is_available():
                line += f"（当前不可用：{tool.unavailable_reason()}）"
            lines.append(line)
        return "\n".join(lines) if lines else "（当前没有可用工具）"

    def run(
        self, name: str, arguments: Any = None, *, max_chars: int = MAX_OBSERVATION_CHARS
    ) -> ToolResult:
        """按名调用工具；未知工具名返回失败结果而不是抛异常。"""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult.failure(
                name or "(空)",
                f"工具名不存在，可用工具：{self.names()}",
                content="请从可用工具中选择一个，或直接给出最终答案。",
            )
        return tool.safe_run(arguments)

    def observation_for(
        self, name: str, arguments: Any = None, *, max_chars: int = MAX_OBSERVATION_CHARS
    ) -> tuple[ToolResult, str]:
        result = self.run(name, arguments)
        return result, result.to_observation(max_chars)

    def available_names(self) -> List[str]:
        return [tool.name for tool in self._tools.values() if tool.is_available()]

    @classmethod
    def default(cls, **dependencies: Any) -> "ToolRegistry":
        """构造默认注册表（8 个工具）。实现见 ``src.tools.build_default_registry``。"""
        from src.tools import build_default_registry

        return build_default_registry(**dependencies)
