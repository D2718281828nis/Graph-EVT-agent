"""Tools of the agent: every mathematical method of the procedure as a registered, deterministic function.

``default_registry()`` returns a registry with all of them; ``ToolRegistry.describe()`` lists them by step.
The functions can also be called directly from the submodules: ``signal``, ``indicators``, ``processing``, ``where``.
"""
from .catalog import default_registry
from .registry import Param, Tool, ToolCall, ToolRegistry

__all__ = ["Param", "Tool", "ToolCall", "ToolRegistry", "default_registry"]
