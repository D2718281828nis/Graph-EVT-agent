"""Registry of the agent's tools: every mathematical method is a named, documented, deterministic tool.

A :class:`Tool` couples a pure function with a declared parameter schema. The registry validates parameters,
calls the function and appends a :class:`ToolCall` record to its trace, so every number of a run can be traced
to the tool call that produced it. :meth:`ToolRegistry.describe` gives the schema as JSON for an LLM planner.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

KINDS = ("int", "float", "bool", "str", "choice", "ints", "floats", "strs", "pairs", "mapping", "any")


@dataclass(frozen=True)
class Param:
    """One tool parameter: its kind, default, admissible range or choices, and a one-line description."""

    kind: str
    default: Any = None
    doc: str = ""
    low: float | None = None
    high: float | None = None
    choices: tuple[Any, ...] | None = None
    required: bool = False

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown parameter kind {self.kind!r}")

    def check(self, name: str, value: Any) -> Any:
        if value is None:
            if self.required:
                raise ValueError(f"parameter {name!r} is required")
            return None
        if self.kind == "int":
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
            value = int(value)
        elif self.kind == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise ValueError(f"{name} must be a number")
            value = float(value)
        elif self.kind == "bool":
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be true or false")
            value = bool(value)
        elif self.kind in ("str", "choice"):
            if not isinstance(value, str):
                raise ValueError(f"{name} must be a string")
        elif self.kind in ("ints", "floats", "strs", "pairs"):
            if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
                raise ValueError(f"{name} must be a list")
            value = tuple(tuple(v) if self.kind == "pairs" else v for v in value)
            cast = {"ints": int, "floats": float, "strs": str}.get(self.kind)
            if cast is not None:
                value = tuple(cast(v) for v in value)
        elif self.kind == "mapping" and not isinstance(value, dict):
            raise ValueError(f"{name} must be a mapping")
        if self.choices is not None:
            items = value if self.kind in ("ints", "floats", "strs") else (value,)
            bad = [v for v in items if v not in self.choices]
            if bad:
                raise ValueError(f"{name}: {bad[0]!r} is not one of {list(self.choices)}")
        if self.kind in ("int", "float", "ints", "floats"):
            items = value if isinstance(value, tuple) else (value,)
            for v in items:
                if self.low is not None and v < self.low:
                    raise ValueError(f"{name} = {v} is below {self.low}")
                if self.high is not None and v > self.high:
                    raise ValueError(f"{name} = {v} is above {self.high}")
        return value

    def describe(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "default": _jsonable(self.default), "doc": self.doc}
        for key in ("low", "high"):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        if self.choices is not None:
            out["choices"] = list(self.choices)
        if self.required:
            out["required"] = True
        return out


@dataclass(frozen=True)
class Tool:
    """A registered tool: name ``family.method``, procedure step, summary, inputs, outputs and parameters."""

    name: str
    step: int
    summary: str
    fn: Callable[..., Any]
    inputs: tuple[str, ...]
    outputs: str
    params: dict[str, Param] = field(default_factory=dict)

    @property
    def family(self) -> str:
        return self.name.split(".", 1)[0]

    def validate(self, params: dict[str, Any]) -> dict[str, Any]:
        unknown = sorted(set(params) - set(self.params))
        if unknown:
            raise ValueError(f"{self.name}: unknown parameter(s) {unknown}")
        return {k: p.check(k, params.get(k, p.default)) for k, p in self.params.items()}

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "family": self.family, "step": self.step, "summary": self.summary,
                "inputs": list(self.inputs), "outputs": self.outputs,
                "params": {k: p.describe() for k, p in self.params.items()}}


@dataclass(frozen=True)
class ToolCall:
    """Record of one call: tool, validated parameters, input and output summaries, duration."""

    name: str
    params: dict[str, Any]
    inputs: dict[str, str]
    output: str
    seconds: float

    def as_dict(self) -> dict[str, Any]:
        return {"tool": self.name, "params": _jsonable(self.params), "inputs": self.inputs,
                "output": self.output, "seconds": round(self.seconds, 4)}


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def summarize(value: Any) -> str:
    """Short description of a tool input or output for the trace (shape and dtype, never the data)."""
    if isinstance(value, np.ndarray):
        return f"array{list(value.shape)} {value.dtype}"
    if isinstance(value, dict):
        inner = ", ".join(f"{k}: {summarize(v)}" for k, v in list(value.items())[:4])
        more = f", … {len(value)} items" if len(value) > 4 else ""
        return "{" + inner + more + "}"
    if isinstance(value, (list, tuple)):
        return f"{type(value).__name__}[{len(value)}]"
    if hasattr(value, "__dataclass_fields__"):
        return type(value).__name__
    if isinstance(value, (int, float, np.integer, np.floating, bool, str)) or value is None:
        return repr(value) if not isinstance(value, float) else f"{value:.6g}"
    return type(value).__name__


class ToolRegistry:
    """Named tools with validated parameters and a trace of every call."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self.trace: list[ToolCall] = []

    def register(self, tool: Tool) -> Tool:
        if "." not in tool.name:
            raise ValueError("tool names are 'family.method'")
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool
        return tool

    def tool(self, name: str, step: int, summary: str, inputs: tuple[str, ...], outputs: str,
             **params: Param) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator form of :meth:`register`; returns the function unchanged."""
        def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.register(Tool(name, step, summary, fn, inputs, outputs, dict(params)))
            return fn
        return wrap

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"no tool named {name!r}; see ToolRegistry.names()")
        return self._tools[name]

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return sorted(self._tools)

    def list(self, step: int | None = None, family: str | None = None) -> list[Tool]:
        return [t for _, t in sorted(self._tools.items())
                if (step is None or t.step == step) and (family is None or t.family == family)]

    def describe(self) -> list[dict[str, Any]]:
        """JSON-ready schema of every tool, ordered by procedure step (for an LLM planner)."""
        return [t.describe() for t in sorted(self._tools.values(), key=lambda t: (t.step, t.name))]

    def call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Validate the tool's parameters, call it and record the call. Other keywords are data inputs."""
        tool = self.get(name)
        params = tool.validate({k: v for k, v in kwargs.items() if k in tool.params or k not in tool.inputs})
        data = {k: v for k, v in kwargs.items() if k in tool.inputs}
        start = time.perf_counter()
        out = tool.fn(*args, **data, **{k: v for k, v in params.items() if v is not None or k in kwargs})
        inputs = {f"arg{i}": summarize(a) for i, a in enumerate(args)} | {k: summarize(v) for k, v in data.items()}
        self.trace.append(ToolCall(name, params, inputs, summarize(out), time.perf_counter() - start))
        return out

    def reset_trace(self) -> list[ToolCall]:
        trace, self.trace = self.trace, []
        return trace
