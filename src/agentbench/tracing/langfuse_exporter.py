"""JSONL Trace Writer and Langfuse OpenTelemetry/Batch Ingestion Exporter."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import httpx

from agentbench.schemas.trace import AgentTrace


class TraceExporter:
    """Persists AgentTrace records to local JSONL files and optionally syncs to Langfuse."""

    def __init__(
        self,
        traces_dir: Path,
        langfuse_host: str | None = None,
        langfuse_public_key: str | None = None,
        langfuse_secret_key: str | None = None,
    ) -> None:
        self.traces_dir = traces_dir
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.langfuse_host = (langfuse_host or "").rstrip("/")
        self.langfuse_public_key = langfuse_public_key
        self.langfuse_secret_key = langfuse_secret_key

    def write_jsonl(self, run_id: str, trace: AgentTrace) -> Path:
        out_path = self.traces_dir / f"{run_id}.jsonl"
        line = json.dumps(trace.model_dump(mode="json"), ensure_ascii=False)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        return out_path

    def build_langfuse_batch_payload(self, run_id: str, trace: AgentTrace) -> dict[str, Any]:
        """Format AgentTrace into Langfuse `/api/public/ingestion` batch structure."""
        events: list[dict[str, Any]] = [
            {
                "id": uuid.uuid4().hex,
                "type": "trace-create",
                "body": {
                    "id": trace.trace_id,
                    "name": f"{run_id}:{trace.task_id}",
                    "userId": trace.agent_name,
                    "metadata": {
                        "run_id": run_id,
                        "task_id": trace.task_id,
                        "trial_index": trace.trial_index,
                        "terminated_reason": trace.terminated_reason,
                        "sandbox_reset_ms": trace.sandbox_reset_ms,
                    },
                    "output": trace.final_answer,
                },
            }
        ]
        for step in trace.steps:
            events.append(
                {
                    "id": uuid.uuid4().hex,
                    "type": "span-create",
                    "body": {
                        "id": step.span_id,
                        "traceId": trace.trace_id,
                        "name": f"step_{step.step_index}:{step.action}",
                        "input": {"thought": step.thought, "args": step.args},
                        "output": {"observation": step.observation},
                        "level": "ERROR" if step.is_error else "DEFAULT",
                        "statusMessage": step.error_type or step.injected_fault,
                    },
                }
            )
        return {"batch": events}

    async def export_to_langfuse(self, run_id: str, trace: AgentTrace) -> bool:
        if not (self.langfuse_host and self.langfuse_public_key and self.langfuse_secret_key):
            return False
        payload = self.build_langfuse_batch_payload(run_id, trace)
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{self.langfuse_host}/api/public/ingestion",
                json=payload,
                auth=(self.langfuse_public_key, self.langfuse_secret_key),
            )
            return resp.status_code < 300
