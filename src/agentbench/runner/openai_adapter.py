"""OpenAI-compatible Function Calling Agent Adapter (OpenAI / DeepSeek / Qwen / vLLM)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from agentbench.environments.base import BaseTaskEnvironment
from agentbench.runner.base import BaseAgentAdapter, RunnerOutput
from agentbench.runner.tool_gateway import ToolGateway
from agentbench.schemas.task import TaskSpec
from agentbench.tracing.collector import TrialTraceCollector


class OpenAIAgentsAdapter(BaseAgentAdapter):
    """Executes tool-calling loop against any OpenAI Chat Completions compatible endpoint."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.2,
        client: Any | None = None,
    ) -> None:
        super().__init__(agent_name=f"openai:{model}")
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.temperature = temperature
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=60.0,
                max_retries=3,
            )
        return self._client

    async def execute(
        self,
        task: TaskSpec,
        env: BaseTaskEnvironment,
        gateway: ToolGateway,
        collector: TrialTraceCollector,
        trial_index: int = 0,
    ) -> RunnerOutput:
        client = self._get_client()
        tools_payload = [t.to_openai_tool() for t in env.get_exposed_tools().values()]
        sys_prompt = (
            task.instruction.system_prompt
            or "You are an autonomous AI Agent. Think step-by-step, verify preconditions before mutating state, "
            "handle transient tool errors via retry or fallback tools, and provide a concise final response."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": task.instruction.prompt},
        ]

        max_steps = task.environment.resources.max_steps
        max_tokens = task.environment.resources.max_tokens

        for _step_num in range(1, max_steps + 1):
            if collector.total_tokens >= max_tokens:
                return RunnerOutput(final_answer="", terminated_reason="budget_exceeded")

            with collector.start_span("llm.chat_completion", kind="LLM"):
                resp = None
                for attempt in range(3):
                    try:
                        resp = await client.chat.completions.create(
                            model=self.model,
                            messages=messages,
                            tools=tools_payload if tools_payload else None,
                            temperature=self.temperature,
                            seed=task.instruction.seed + trial_index,
                        )
                        break
                    except Exception as exc:
                        if attempt < 2 and any(k in str(exc).lower() for k in ("429", "rate", "timeout", "502", "503")):
                            await asyncio.sleep(1.5 * (attempt + 1))
                            continue
                        raise

            choice = resp.choices[0].message
            usage = getattr(resp, "usage", None)
            p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            reasoning_text = str(getattr(choice, "reasoning_content", "") or "").strip()
            thought_text = (choice.content or reasoning_text or "").strip()

            tool_calls = getattr(choice, "tool_calls", None) or []
            if not tool_calls:
                collector.total_prompt_tokens += p_tok
                collector.total_completion_tokens += c_tok
                return RunnerOutput(final_answer=thought_text, terminated_reason="completed")

            messages.append(
                {
                    "role": "assistant",
                    "content": choice.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for idx, tc in enumerate(tool_calls):
                try:
                    parsed_args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    parsed_args = {"_raw_unparseable": tc.function.arguments}

                outcome = await gateway.invoke(
                    thought=thought_text if idx == 0 else "",
                    tool_name=tc.function.name,
                    args=parsed_args,
                    prompt_tokens=p_tok if idx == 0 else 0,
                    completion_tokens=c_tok if idx == 0 else 0,
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": outcome.observation,
                    }
                )

        return RunnerOutput(final_answer="Reached max_steps limit.", terminated_reason="max_steps")
