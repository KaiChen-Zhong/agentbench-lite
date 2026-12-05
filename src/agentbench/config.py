"""Global configuration for AgentBench-Lite supporting Dual-Mode (Local Native & Cloud-Native)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(slots=True)
class HarnessConfig:
    """Centralized configuration for scheduler, sandboxes, tracing, graders, and CI gate."""

    # Execution & Infrastructure Backends
    sandbox_backend: Literal["local", "docker_gvisor", "k8s_job"] = field(
        default_factory=lambda: os.getenv("AGENTBENCH_SANDBOX_BACKEND", "local")  # type: ignore[return-value]
    )
    queue_backend: Literal["memory", "redis"] = field(
        default_factory=lambda: os.getenv("AGENTBENCH_QUEUE_BACKEND", "memory")  # type: ignore[return-value]
    )
    max_concurrency: int = field(
        default_factory=lambda: int(os.getenv("AGENTBENCH_MAX_CONCURRENCY", "64"))
    )
    sandbox_pool_size: int = field(
        default_factory=lambda: int(os.getenv("AGENTBENCH_SANDBOX_POOL_SIZE", "64"))
    )

    # Storage & Artifacts
    workspace_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("AGENTBENCH_WORKSPACE_DIR", str(PROJECT_ROOT / ".agentbench_data"))
        )
    )
    tasks_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("AGENTBENCH_TASKS_DIR", str(PROJECT_ROOT / "tasks"))
        )
    )
    redis_url: str = field(
        default_factory=lambda: os.getenv("AGENTBENCH_REDIS_URL", "redis://localhost:6379/0")
    )

    # Docker + gVisor Settings
    docker_base_image: str = field(
        default_factory=lambda: os.getenv("AGENTBENCH_DOCKER_IMAGE", "python:3.11-slim")
    )
    docker_runtime: str = field(
        default_factory=lambda: os.getenv("AGENTBENCH_DOCKER_RUNTIME", "runsc")
    )
    docker_network: str = field(
        default_factory=lambda: os.getenv("AGENTBENCH_DOCKER_NETWORK", "agentbench-restricted-net")
    )

    # LLM / Judge Settings
    openai_api_key: str | None = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY")
    )
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    judge_model: str = field(
        default_factory=lambda: os.getenv("AGENTBENCH_JUDGE_MODEL", "gpt-4o-mini")
    )
    judge_pairwise_swap: bool = field(
        default_factory=lambda: os.getenv("AGENTBENCH_JUDGE_PAIRWISE_SWAP", "true").lower() == "true"
    )

    # Observability Settings
    langfuse_public_key: str | None = field(
        default_factory=lambda: os.getenv("LANGFUSE_PUBLIC_KEY")
    )
    langfuse_secret_key: str | None = field(
        default_factory=lambda: os.getenv("LANGFUSE_SECRET_KEY")
    )
    langfuse_host: str = field(
        default_factory=lambda: os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
    )

    # Statistical CI Gate Defaults
    gate_max_drop: float = field(
        default_factory=lambda: float(os.getenv("AGENTBENCH_GATE_MAX_DROP", "0.04"))
    )
    gate_confidence_level: float = field(
        default_factory=lambda: float(os.getenv("AGENTBENCH_GATE_CONFIDENCE", "0.95"))
    )
    gate_bootstrap_resamples: int = field(
        default_factory=lambda: int(os.getenv("AGENTBENCH_GATE_RESAMPLES", "10000"))
    )

    @property
    def db_path(self) -> Path:
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        return self.workspace_dir / "agentbench.sqlite3"

    @property
    def traces_dir(self) -> Path:
        p = self.workspace_dir / "traces"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def snapshots_dir(self) -> Path:
        p = self.workspace_dir / "snapshots"
        p.mkdir(parents=True, exist_ok=True)
        return p
