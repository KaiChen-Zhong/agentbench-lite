"""Base TaskEnvironment protocol and ToolSpecification definition."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from agentbench.sandbox.base import BaseSandbox
from agentbench.schemas.task import TaskSpec


ToolHandler = Callable[[dict[str, Any]], Awaitable[Any]]


@dataclass(slots=True)
class ToolDefinition:
    """Executable tool exposed to Agent Runner with JSON Schema contract."""

    name: str
    description: str
    parameters_schema: dict[str, Any]
    handler: ToolHandler

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


class BaseTaskEnvironment(ABC):
    """Scenario-specific environment bound to a leased sandbox instance."""

    def __init__(self, task: TaskSpec, sandbox: BaseSandbox) -> None:
        self.task = task
        self.sandbox = sandbox
        self._all_tools: dict[str, ToolDefinition] = {}
        self._register_tools()

    @abstractmethod
    def _register_tools(self) -> None:
        """Populate `self._all_tools`."""

    def get_exposed_tools(self) -> dict[str, ToolDefinition]:
        """Return tools allowed by `task.instruction.available_tools` (or all if unspecified)."""
        allowed = self.task.instruction.available_tools
        if not allowed:
            return dict(self._all_tools)
        return {name: self._all_tools[name] for name in allowed if name in self._all_tools}

    def get_tool(self, name: str) -> ToolDefinition | None:
        exposed = self.get_exposed_tools()
        return exposed.get(name)
