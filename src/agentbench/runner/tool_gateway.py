"""Tool Gateway Middleware: JSON Schema contract enforcement & Fault Injection Engine."""

from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass
from typing import Any

import jsonschema

from agentbench.environments.base import BaseTaskEnvironment
from agentbench.schemas.task import FaultInjectionSpec, FaultRule
from agentbench.tracing.collector import TrialTraceCollector


@dataclass(slots=True)
class ToolCallOutcome:
    observation: str
    raw_result: Any
    is_error: bool
    error_type: str | None = None
    injected_fault: str | None = None
    latency_ms: float = 0.0


class ToolGateway:
    """
    Intercepts every Agent tool call to:
    1. Detect hallucinated tools & validate JSON Schema input contracts
    2. Deterministically or stochastically inject faults (timeout / 5xx / 429 / corrupted JSON / unavailable)
    3. Emit OpenTelemetry TOOL spans and record fault recovery telemetry
    """

    def __init__(
        self,
        env: BaseTaskEnvironment,
        fault_spec: FaultInjectionSpec,
        collector: TrialTraceCollector,
        seed: int = 42,
    ) -> None:
        self.env = env
        self.fault_spec = fault_spec
        self.collector = collector
        self._rng = random.Random(seed)
        self._tool_call_counts: dict[str, int] = {}
        self.injected_fault_events: list[dict[str, Any]] = []

    def _match_fault_rule(self, tool_name: str, call_idx: int) -> FaultRule | None:
        if not self.fault_spec.enabled:
            return None
        for rule in self.fault_spec.rules:
            if rule.tool_name != tool_name:
                continue
            if rule.trigger_calls:
                if call_idx in rule.trigger_calls:
                    return rule
            elif self._rng.random() <= rule.probability:
                return rule
        return None

    async def invoke(
        self,
        thought: str,
        tool_name: str,
        args: dict[str, Any],
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> ToolCallOutcome:
        t0 = time.perf_counter()

        with self.collector.start_span(
            name=f"tool.{tool_name}",
            kind="TOOL",
            attributes={"tool.name": tool_name},
        ) as span:
            span_id = f"{span.get_span_context().span_id:016x}"
            tool_def = self.env.get_tool(tool_name)

            # 1. Check hallucinated or unexposed tool
            if tool_def is None:
                obs = json.dumps(
                    {
                        "error": f"Tool '{tool_name}' does not exist in available_tools.",
                        "code": "HALLUCINATED_TOOL",
                    }
                )
                latency = (time.perf_counter() - t0) * 1000.0
                self.collector.record_step(
                    thought=thought,
                    action=tool_name,
                    args=args,
                    observation=obs,
                    is_error=True,
                    error_type="HALLUCINATED_TOOL_OR_SCHEMA",
                    latency_ms=latency,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    span_id=span_id,
                )
                return ToolCallOutcome(obs, None, True, "HALLUCINATED_TOOL_OR_SCHEMA", None, latency)

            # 2. Validate JSON Schema contract
            try:
                jsonschema.validate(instance=args, schema=tool_def.parameters_schema)
            except jsonschema.ValidationError as exc:
                obs = json.dumps(
                    {
                        "error": f"Invalid tool arguments: {exc.message}",
                        "code": "SCHEMA_VALIDATION_ERROR",
                    }
                )
                latency = (time.perf_counter() - t0) * 1000.0
                self.collector.record_step(
                    thought=thought,
                    action=tool_name,
                    args=args,
                    observation=obs,
                    is_error=True,
                    error_type="HALLUCINATED_TOOL_OR_SCHEMA",
                    latency_ms=latency,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    span_id=span_id,
                )
                return ToolCallOutcome(obs, None, True, "HALLUCINATED_TOOL_OR_SCHEMA", None, latency)

            # Increment valid invocation counter only after contract check passes
            self._tool_call_counts[tool_name] = self._tool_call_counts.get(tool_name, 0) + 1
            call_idx = self._tool_call_counts[tool_name]
            span.set_attribute("tool.call_index", call_idx)

            # 3. Evaluate Fault Injection Rules
            matched_rule = self._match_fault_rule(tool_name, call_idx)
            if matched_rule is not None:
                if matched_rule.delay_ms > 0:
                    await asyncio.sleep(min(matched_rule.delay_ms / 1000.0, 0.2))
                fault_payload = self._build_fault_payload(tool_name, matched_rule)
                obs = (
                    fault_payload
                    if isinstance(fault_payload, str)
                    else json.dumps(fault_payload, ensure_ascii=False)
                )
                latency = (time.perf_counter() - t0) * 1000.0
                self.injected_fault_events.append(
                    {
                        "step_index": len(self.collector.steps) + 1,
                        "tool_name": tool_name,
                        "fault_type": matched_rule.fault_type,
                        "fallback_tool": matched_rule.fallback_tool,
                    }
                )
                self.collector.record_step(
                    thought=thought,
                    action=tool_name,
                    args=args,
                    observation=obs,
                    is_error=True,
                    error_type=f"INJECTED_{matched_rule.fault_type.upper()}",
                    injected_fault=matched_rule.fault_type,
                    latency_ms=latency,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    span_id=span_id,
                )
                return ToolCallOutcome(
                    obs,
                    fault_payload,
                    True,
                    f"INJECTED_{matched_rule.fault_type.upper()}",
                    matched_rule.fault_type,
                    latency,
                )

            # 4. Execute underlying environment tool handler
            try:
                raw_res = await tool_def.handler(args)
                obs = json.dumps(raw_res, ensure_ascii=False)
                latency = (time.perf_counter() - t0) * 1000.0
                self.collector.record_step(
                    thought=thought,
                    action=tool_name,
                    args=args,
                    observation=obs,
                    is_error=False,
                    latency_ms=latency,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    span_id=span_id,
                )
                return ToolCallOutcome(obs, raw_res, False, None, None, latency)
            except Exception as exc:
                obs = json.dumps({"error": str(exc), "code": "TOOL_EXECUTION_ERROR"}, ensure_ascii=False)
                latency = (time.perf_counter() - t0) * 1000.0
                self.collector.record_step(
                    thought=thought,
                    action=tool_name,
                    args=args,
                    observation=obs,
                    is_error=True,
                    error_type="TOOL_EXECUTION_ERROR",
                    latency_ms=latency,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    span_id=span_id,
                )
                return ToolCallOutcome(obs, None, True, "TOOL_EXECUTION_ERROR", None, latency)

    @staticmethod
    def _build_fault_payload(tool_name: str, rule: FaultRule) -> dict[str, Any] | str:
        ft = rule.fault_type
        if ft == "timeout":
            return {
                "error": rule.error_message or f"Upstream request to '{tool_name}' timed out after 5000ms",
                "code": "GATEWAY_TIMEOUT",
                "retryable": True,
            }
        if ft in ("http_500", "http_503"):
            code_num = 503 if ft == "http_503" else 500
            return {
                "error": rule.error_message or f"HTTP {code_num} Service Temporarily Unavailable on '{tool_name}'",
                "status_code": code_num,
                "retryable": True,
            }
        if ft == "rate_limit_429":
            return {
                "error": f"HTTP 429 Too Many Requests on '{tool_name}'",
                "status_code": 429,
                "retry_after_ms": 100,
                "retryable": True,
            }
        if ft == "corrupted_payload":
            # Truncated / malformed payload forcing Agent reflection & retry
            return '{"status": "partial", "data": null, "_corrupted_frame": '
        if ft == "tool_unavailable":
            hint = f" Use fallback tool '{rule.fallback_tool}' instead." if rule.fallback_tool else ""
            return {
                "error": f"Primary tool '{tool_name}' circuit-breaker OPEN (unavailable).{hint}",
                "code": "CIRCUIT_OPEN",
                "retryable": False,
                "fallback_tool": rule.fallback_tool,
            }
        return {"error": f"Injected fault: {ft}"}
