"""OpenTelemetry Span Tree Collector normalizing multi-framework executions into AgentTrace."""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Status, StatusCode

from agentbench.schemas.trace import AgentTrace, OTelSpanRecord, TrajectoryStep


class _InMemoryTrialExporter(SpanExporter):
    """Captures OpenTelemetry ReadableSpans in memory per TracerProvider."""

    def __init__(self) -> None:
        self.spans: list[ReadableSpan] = []

    def export(self, spans: list[ReadableSpan]) -> SpanExportResult:
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


class TrialTraceCollector:
    """Collects OpenTelemetry spans and normalized Thought/Action/Observation trajectory steps."""

    def __init__(
        self,
        task_id: str,
        trial_index: int = 0,
        agent_name: str = "default-agent",
    ) -> None:
        self.trace_id = uuid.uuid4().hex
        self.task_id = task_id
        self.trial_index = trial_index
        self.agent_name = agent_name
        self._exporter = _InMemoryTrialExporter()
        self._provider = TracerProvider()
        self._provider.add_span_processor(SimpleSpanProcessor(self._exporter))
        self._tracer = self._provider.get_tracer("agentbench.harness", "0.1.0")
        self.steps: list[TrajectoryStep] = []
        self._t0 = time.perf_counter()
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    @contextmanager
    def start_span(
        self,
        name: str,
        kind: str = "TOOL",
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[Any]:
        with self._tracer.start_as_current_span(name) as span:
            span.set_attribute("agentbench.span.kind", kind)
            span.set_attribute("agentbench.task_id", self.task_id)
            span.set_attribute("agentbench.trial_index", self.trial_index)
            if attributes:
                for k, v in attributes.items():
                    if isinstance(v, (str, bool, int, float)):
                        span.set_attribute(k, v)
                    else:
                        span.set_attribute(k, str(v)[:1000])
            try:
                yield span
                span.set_status(Status(StatusCode.OK))
            except Exception as exc:
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise

    def record_step(
        self,
        thought: str,
        action: str,
        args: dict[str, Any],
        observation: str,
        is_error: bool = False,
        error_type: str | None = None,
        injected_fault: str | None = None,
        latency_ms: float = 0.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        span_id: str = "",
    ) -> TrajectoryStep:
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        step = TrajectoryStep(
            step_index=len(self.steps) + 1,
            span_id=span_id or uuid.uuid4().hex[:16],
            thought=thought,
            action=action,
            args=args,
            observation=observation[:4000],
            is_error=is_error,
            error_type=error_type,
            injected_fault=injected_fault,
            latency_ms=round(latency_ms, 3),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            timestamp_ms=int(time.time() * 1000),
        )
        self.steps.append(step)
        return step

    def build_trace(
        self,
        final_answer: str,
        terminated_reason: str = "completed",
        env_initial_fingerprint: str = "",
        env_final_fingerprint: str = "",
        sandbox_reset_ms: float = 0.0,
    ) -> AgentTrace:
        total_latency_ms = (time.perf_counter() - self._t0) * 1000.0
        span_records: list[OTelSpanRecord] = []
        for s in self._exporter.spans:
            ctx = s.get_span_context()
            parent_id = f"{s.parent.span_id:016x}" if s.parent else None
            attrs = dict(s.attributes or {})
            kind = str(attrs.get("agentbench.span.kind", "TOOL"))
            if kind not in ("TRIAL", "LLM", "TOOL", "GRADER", "SANDBOX"):
                kind = "TOOL"
            status_str = "ERROR" if s.status.status_code == StatusCode.ERROR else "OK"
            span_records.append(
                OTelSpanRecord(
                    trace_id=f"{ctx.trace_id:032x}",
                    span_id=f"{ctx.span_id:016x}",
                    parent_span_id=parent_id,
                    name=s.name,
                    kind=kind,  # type: ignore[arg-type]
                    start_time_ns=s.start_time or 0,
                    end_time_ns=s.end_time or 0,
                    status_code=status_str,  # type: ignore[arg-type]
                    attributes=attrs,
                )
            )

        # Standard token cost pricing approximation ($0.15 / 1M input, $0.60 / 1M output)
        est_cost = (
            self.total_prompt_tokens * 0.15 + self.total_completion_tokens * 0.60
        ) / 1_000_000.0

        return AgentTrace(
            trace_id=self.trace_id,
            task_id=self.task_id,
            trial_index=self.trial_index,
            agent_name=self.agent_name,
            env_initial_fingerprint=env_initial_fingerprint,
            env_final_fingerprint=env_final_fingerprint,
            sandbox_reset_ms=round(sandbox_reset_ms, 3),
            steps=self.steps,
            spans=span_records,
            final_answer=final_answer,
            terminated_reason=terminated_reason,  # type: ignore[arg-type]
            total_latency_ms=round(total_latency_ms, 3),
            total_prompt_tokens=self.total_prompt_tokens,
            total_completion_tokens=self.total_completion_tokens,
            estimated_cost_usd=round(est_cost, 6),
        )
