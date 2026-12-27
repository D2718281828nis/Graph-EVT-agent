"""The procedure agent: a frozen spec (a plan of tool calls), executed step by step with a trace.

A :class:`ProcedureSpec` is an ordered list of :class:`Step` objects. Each step names a registered tool, its
parameters (literals) and its inputs (references to the workspace). The spec is hashed before any data is read; the
hash, the library version and the trace of every tool call are part of the :class:`ProcedureResult`.

References: ``"name"``, ``"name.key"`` (dict key, attribute or tuple index), ``"name[:, 2]"`` (integer and slice
indexing only, never evaluated as code); dict and list inputs are resolved recursively. Literal inputs are written
``{"=": value}``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .tools import default_registry
from .tools.registry import ToolCall, ToolRegistry, _jsonable

_INDEX = re.compile(r"^([A-Za-z_][\w]*(?:\.[\w\- ]+)*)(\[[0-9:, \-]*\])?$")


@dataclass(frozen=True)
class Step:
    """One tool call: ``out = tool(*args, **inputs, **params)``; ``out`` may be a tuple of names to unpack."""

    tool: str
    out: str | tuple[str, ...]
    args: tuple[Any, ...] = ()
    inputs: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    why: str = ""

    def as_dict(self) -> dict[str, Any]:
        d = {"tool": self.tool, "out": list(self.out) if isinstance(self.out, tuple) else self.out,
             "args": list(self.args), "inputs": self.inputs, "params": _jsonable(self.params)}
        if self.why:
            d["why"] = self.why
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Step:
        out = d["out"]
        return cls(d["tool"], tuple(out) if isinstance(out, list) else out, tuple(d.get("args", ())),
                   dict(d.get("inputs", {})), dict(d.get("params", {})), d.get("why", ""))


@dataclass(frozen=True)
class ProcedureSpec:
    """A pre-registered procedure: steps, the background length, the unit of a point and the outputs to report."""

    name: str
    steps: tuple[Step, ...]
    background: int
    unit: str = "point"
    outputs: dict[str, str] = field(default_factory=dict)
    description: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "background": self.background, "unit": self.unit,
                "outputs": self.outputs, "steps": [s.as_dict() for s in self.steps]}

    def to_json(self) -> str:
        return json.dumps(self.as_dict(), ensure_ascii=False, indent=1, default=str)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProcedureSpec:
        return cls(d["name"], tuple(Step.from_dict(s) for s in d["steps"]), int(d["background"]), d.get("unit", "point"),
                   dict(d.get("outputs", {})), d.get("description", ""))

    @classmethod
    def from_json(cls, text: str) -> ProcedureSpec:
        return cls.from_dict(json.loads(text))

    def hash(self) -> str:
        """SHA-256 of the canonical JSON of the spec (descriptions and 'why' notes excluded)."""
        d = self.as_dict()
        d.pop("description")
        for s in d["steps"]:
            s.pop("why", None)
        return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()

    def validate(self, registry: ToolRegistry) -> None:
        """Every tool exists and every parameter is admissible; raises ``ValueError`` otherwise."""
        for i, s in enumerate(self.steps):
            if s.tool not in registry:
                raise ValueError(f"step {i}: unknown tool {s.tool!r}")
            registry.get(s.tool).validate(s.params)

    @classmethod
    def legacy_v02(cls, evt: Any = None, graph: Any = None, onset: Any = None) -> ProcedureSpec:
        """The 0.2.0 pipeline as one step: ``GraphEVTPipeline.run_detailed`` with the given configs."""
        from dataclasses import asdict
        params = {"evt": asdict(evt) if evt is not None else None, "graph": asdict(graph) if graph is not None else None,
                  "onset": asdict(onset) if onset is not None else None}
        return cls("legacy_v02", (Step("pipeline.graph_evt", "run", ("values",), params=params,
                                       why="the 0.2.0 chain: robust z → top-k → POT/GPD → r in a row; graph; ranking"),),
                   background=(evt.baseline_size if evt is not None else 400), outputs={"run": "run"})


@dataclass
class ProcedureResult:
    """Outputs, workspace, trace and provenance of one run."""

    spec_name: str
    spec_hash: str
    outputs: dict[str, Any]
    workspace: dict[str, Any]
    trace: list[ToolCall]
    provenance: dict[str, Any]
    stop_reason: str | None = None

    def evidence(self) -> dict[str, Any]:
        """JSON-ready evidence for reviewers: spec hash, provenance, trace and the reported outputs."""
        return {"spec": self.spec_name, "spec_hash": self.spec_hash, "provenance": self.provenance,
                "stop_reason": self.stop_reason, "outputs": _jsonable(_plain(self.outputs)),
                "trace": [c.as_dict() for c in self.trace]}


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {(" ".join(map(str, k)) if isinstance(k, tuple) else str(k)): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, slice):
        return [value.start, value.stop]
    if isinstance(value, np.ndarray) and value.size > 50:
        return {"shape": list(value.shape), "min": float(np.nanmin(value)), "max": float(np.nanmax(value))}
    return value


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001 — installed without git
        return None


def _index(value: Any, expr: str) -> Any:
    parts = []
    for p in expr.strip("[]").split(","):
        p = p.strip()
        if ":" in p:
            a = [int(v) if v.strip() else None for v in p.split(":")]
            parts.append(slice(*a))
        else:
            parts.append(int(p))
    return value[tuple(parts)]


class ProcedureAgent:
    """Plan → act → observe over a frozen :class:`ProcedureSpec`; numbers come only from registered tools."""

    def __init__(self, spec: ProcedureSpec, registry: ToolRegistry | None = None):
        self.registry = registry or default_registry()
        spec.validate(self.registry)
        self.spec = copy.deepcopy(spec)
        self.frozen_hash = self.spec.hash()

    def plan(self) -> list[str]:
        """The tool calls in order, as text."""
        return [f"{i:02d} {s.tool} → {s.out}" for i, s in enumerate(self.spec.steps)]

    def _resolve(self, ref: Any, ws: dict[str, Any]) -> Any:
        if isinstance(ref, dict):
            if set(ref) == {"="}:
                return ref["="]
            return {k: self._resolve(v, ws) for k, v in ref.items()}
        if isinstance(ref, (list, tuple)):
            return [self._resolve(v, ws) for v in ref]
        if not isinstance(ref, str):
            return ref
        m = _INDEX.match(ref)
        if not m:
            raise ValueError(f"bad reference {ref!r}")
        path, index = m.group(1).split("."), m.group(2)
        if path[0] not in ws:
            raise KeyError(f"reference {ref!r}: {path[0]!r} is not in the workspace")
        value = ws[path[0]]
        for key in path[1:]:
            if isinstance(value, dict):
                value = value[key] if key in value else value[int(key)] if key.lstrip("-").isdigit() else value[key]
            elif isinstance(value, (list, tuple)) and key.lstrip("-").isdigit():
                value = value[int(key)]
            else:
                value = getattr(value, key)
        return _index(value, index) if index else value

    def run(self, data: dict[str, Any], *, expected_hash: str | None = None,
            checksums: dict[str, str] | None = None) -> ProcedureResult:
        """Execute every step on ``data`` (the initial workspace). Refuses to run a spec that changed after freezing."""
        if self.spec.hash() != self.frozen_hash:
            raise RuntimeError("the spec changed after it was frozen; build a new ProcedureAgent")
        if expected_hash is not None and expected_hash != self.frozen_hash:
            raise RuntimeError(f"spec hash {self.frozen_hash[:12]} differs from the pre-registered {expected_hash[:12]}")
        ws = dict(data)
        self.registry.reset_trace()
        for step in self.spec.steps:
            args = [self._resolve(a, ws) for a in step.args]
            inputs = {k: self._resolve(v, ws) for k, v in step.inputs.items()}
            out = self.registry.call(step.tool, *args, **inputs, **step.params)
            if isinstance(step.out, tuple):
                for name, value in zip(step.out, out):
                    ws[name] = value
            else:
                ws[step.out] = out
        outputs = {k: self._resolve(v, ws) for k, v in self.spec.outputs.items()}
        stop = None
        if "events" in outputs and not outputs["events"]:
            stop = "no_evt_detected"
        from . import __version__
        prov = {"library_version": __version__, "git_commit": _git_commit(), "spec_hash": self.frozen_hash,
                "data_checksums": checksums or {}}
        return ProcedureResult(self.spec.name, self.frozen_hash, outputs, ws, self.registry.reset_trace(), prov, stop)


class SpecAdvisor:
    """Optional LLM planner: proposes a spec from the tool schema, the input profile and the background only.

    The proposal is parsed, checked against the registry and returned frozen; it never sees the test part of the
    series, and the agent that runs it records its hash.
    """

    SYSTEM = ("You plan an extreme-value analysis. Use only the tools listed, with admissible parameters. "
              "Reply with one JSON object: {name, background, unit, outputs, steps: [{tool, out, args, inputs, params, why}]}. "
              "Never invent numbers; parameters come from the schema and the background summary.")

    def __init__(self, client: Any, registry: ToolRegistry | None = None):
        self.client = client
        self.registry = registry or default_registry()

    def propose(self, background: np.ndarray, unit: str = "point", task: str = "detect extreme events") -> ProcedureSpec:
        b = np.asarray(background, float)
        b2 = b[:, None] if b.ndim == 1 else b.reshape(len(b), -1)
        summary = {"background_points": len(b2), "units": int(b2.shape[1]), "unit_of_a_point": unit,
                   "median": float(np.median(b2)), "mad": float(np.median(np.abs(b2 - np.median(b2)))),
                   "max_abs": float(np.abs(b2).max())}
        text = self.client.complete(self.SYSTEM, json.dumps({"task": task, "tools": self.registry.describe(),
                                                             "background_summary": summary}, ensure_ascii=False))
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < 0:
            raise ValueError("the advisor did not return a JSON spec")
        spec = ProcedureSpec.from_json(text[start:end + 1])
        spec.validate(self.registry)
        return spec
