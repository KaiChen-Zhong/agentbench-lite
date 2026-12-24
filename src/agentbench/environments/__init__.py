"""Environment factory and exports."""

from __future__ import annotations

from agentbench.environments.api_env import APIToolEnvironment
from agentbench.environments.base import BaseTaskEnvironment, ToolDefinition
from agentbench.environments.coding_env import CodingEnvironment
from agentbench.environments.web_env import (
    PlaywrightWebBrowserEnvironment,
    WebBrowserEnvironment,
    resolve_web_environment,
)
from agentbench.sandbox.base import BaseSandbox
from agentbench.schemas.task import TaskSpec


def create_task_environment(task: TaskSpec, sandbox: BaseSandbox) -> BaseTaskEnvironment:
    """Instantiate scenario-matched environment bound to `sandbox`."""
    if task.scenario == "coding":
        return CodingEnvironment(task, sandbox)
    if task.scenario == "api_tool":
        return APIToolEnvironment(task, sandbox)
    if task.scenario == "web_browser":
        return resolve_web_environment(task, sandbox)
    raise ValueError(f"Unsupported task scenario: {task.scenario}")


__all__ = [
    "BaseTaskEnvironment",
    "ToolDefinition",
    "CodingEnvironment",
    "APIToolEnvironment",
    "WebBrowserEnvironment",
    "PlaywrightWebBrowserEnvironment",
    "resolve_web_environment",
    "create_task_environment",
]
