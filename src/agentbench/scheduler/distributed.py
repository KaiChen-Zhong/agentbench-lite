"""Distributed Worker Queue (Redis Streams + Consumer Group XAUTOCLAIM Lease Recovery) & Worker Process."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

from agentbench.config import HarnessConfig
from agentbench.runner import create_agent_adapter
from agentbench.schemas.task import TaskSpec, load_tasks_from_dir
from agentbench.storage import ResultRepository


@dataclass(slots=True)
class TrialWorkItem:
    """Single unit of distributed work dispatched across horizontal Eval Workers."""

    run_id: str
    job_id: str
    task_id: str
    trial_index: int
    agent_spec: str
    suite: str
    force_no_short_circuit: bool = False

    def to_fields(self) -> dict[str, str]:
        return {"payload": json.dumps(asdict(self), ensure_ascii=False)}

    @classmethod
    def from_fields(cls, fields: dict[str, Any]) -> "TrialWorkItem":
        raw = fields.get("payload") or fields.get(b"payload")
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return cls(**json.loads(str(raw)))


class BaseWorkQueue(ABC):
    """Consumer-group work queue contract with at-least-once delivery & stale-lease recovery."""

    @abstractmethod
    async def enqueue_batch(self, items: list[TrialWorkItem]) -> list[str]:
        """Push trial items to stream and return message IDs."""

    @abstractmethod
    async def claim_next(
        self,
        consumer_name: str,
        block_ms: int = 500,
    ) -> tuple[str, TrialWorkItem] | None:
        """Read next unassigned item into consumer's Pending Entry List (PEL)."""

    @abstractmethod
    async def ack(self, msg_id: str) -> None:
        """Acknowledge completion, removing entry from PEL."""

    @abstractmethod
    async def reclaim_stale_pending(
        self,
        consumer_name: str,
        min_idle_ms: int = 30000,
    ) -> list[tuple[str, TrialWorkItem]]:
        """Reclaim entries whose owning worker crashed/timed out (dead-worker lease recovery)."""


class InMemoryStreamWorkQueue(BaseWorkQueue):
    """In-memory exact mirror of Redis Streams Consumer Group + PEL + XAUTOCLAIM semantics."""

    def __init__(self) -> None:
        self._ready: deque[tuple[str, TrialWorkItem]] = deque()
        # msg_id -> (consumer_name, claimed_ts_ms, item)
        self._pel: dict[str, tuple[str, float, TrialWorkItem]] = {}
        self._seq = 0
        self._lock = asyncio.Lock()

    async def enqueue_batch(self, items: list[TrialWorkItem]) -> list[str]:
        async with self._lock:
            ids: list[str] = []
            for item in items:
                self._seq += 1
                mid = f"{int(time.time() * 1000)}-{self._seq}"
                self._ready.append((mid, item))
                ids.append(mid)
            return ids

    async def claim_next(
        self,
        consumer_name: str,
        block_ms: int = 500,
    ) -> tuple[str, TrialWorkItem] | None:
        deadline = time.monotonic() + block_ms / 1000.0
        while True:
            async with self._lock:
                if self._ready:
                    mid, item = self._ready.popleft()
                    self._pel[mid] = (consumer_name, time.monotonic() * 1000.0, item)
                    return mid, item
            if time.monotonic() >= deadline:
                return None
            await asyncio.sleep(0.01)

    async def ack(self, msg_id: str) -> None:
        async with self._lock:
            self._pel.pop(msg_id, None)

    async def reclaim_stale_pending(
        self,
        consumer_name: str,
        min_idle_ms: int = 30000,
    ) -> list[tuple[str, TrialWorkItem]]:
        now_ms = time.monotonic() * 1000.0
        reclaimed: list[tuple[str, TrialWorkItem]] = []
        async with self._lock:
            for mid, (_old_owner, claimed_ms, item) in list(self._pel.items()):
                if now_ms - claimed_ms >= min_idle_ms:
                    self._pel[mid] = (consumer_name, now_ms, item)
                    reclaimed.append((mid, item))
        return reclaimed

    @property
    def pending_count(self) -> int:
        return len(self._pel)


class RedisStreamWorkQueue(BaseWorkQueue):
    """Production Redis Streams Consumer Group queue using XADD / XREADGROUP / XACK / XAUTOCLAIM."""

    def __init__(
        self,
        redis_url: str,
        stream_key: str = "agentbench:trials:stream",
        consumer_group: str = "agentbench-workers",
    ) -> None:
        self.redis_url = redis_url
        self.stream_key = stream_key
        self.consumer_group = consumer_group
        self._client: Any | None = None
        self._group_ready = False

    async def _get_client(self) -> Any:
        if self._client is None:
            import redis.asyncio as aioredis

            self._client = aioredis.from_url(self.redis_url, decode_responses=True)
        if not self._group_ready:
            try:
                await self._client.xgroup_create(
                    name=self.stream_key,
                    groupname=self.consumer_group,
                    id="0",
                    mkstream=True,
                )
            except Exception as exc:
                if "BUSYGROUP" not in str(exc):
                    raise
            self._group_ready = True
        return self._client

    async def enqueue_batch(self, items: list[TrialWorkItem]) -> list[str]:
        client = await self._get_client()
        pipe = client.pipeline()
        for item in items:
            pipe.xadd(self.stream_key, item.to_fields())
        return list(await pipe.execute())

    async def claim_next(
        self,
        consumer_name: str,
        block_ms: int = 1000,
    ) -> tuple[str, TrialWorkItem] | None:
        client = await self._get_client()
        resp = await client.xreadgroup(
            groupname=self.consumer_group,
            consumername=consumer_name,
            streams={self.stream_key: ">"},
            count=1,
            block=block_ms,
        )
        if not resp:
            return None
        _stream, entries = resp[0]
        if not entries:
            return None
        msg_id, fields = entries[0]
        return str(msg_id), TrialWorkItem.from_fields(fields)

    async def ack(self, msg_id: str) -> None:
        client = await self._get_client()
        await client.xack(self.stream_key, self.consumer_group, msg_id)

    async def reclaim_stale_pending(
        self,
        consumer_name: str,
        min_idle_ms: int = 30000,
    ) -> list[tuple[str, TrialWorkItem]]:
        client = await self._get_client()
        res = await client.xautoclaim(
            name=self.stream_key,
            groupname=self.consumer_group,
            consumername=consumer_name,
            min_idle_time=min_idle_ms,
            start_id="0-0",
            count=16,
        )
        # redis-py returns (next_start_id, [(msg_id, fields), ...], deleted_ids)
        entries = res[1] if isinstance(res, (list, tuple)) and len(res) >= 2 else []
        return [(str(mid), TrialWorkItem.from_fields(fields)) for mid, fields in entries]


class DistributedEvalWorker:
    """
    Independent horizontal worker consuming TrialWorkItems from Redis/InMemory Stream,
    executing isolated sandbox trials, checkpointing to DB + ArtifactStore, and ACKing entries.
    """

    def __init__(
        self,
        config: HarnessConfig,
        queue: BaseWorkQueue,
        repository: ResultRepository | None = None,
        consumer_name: str | None = None,
        tasks_by_id: dict[str, TaskSpec] | None = None,
    ) -> None:
        self.config = config
        self.queue = queue
        self.repository = repository or ResultRepository(config.db_path)
        self.consumer_name = consumer_name or f"worker-{uuid.uuid4().hex[:6]}"
        self._tasks_by_id = tasks_by_id
        self.processed_count = 0

    def _resolve_task(self, task_id: str) -> TaskSpec:
        if self._tasks_by_id is None:
            all_tasks = load_tasks_from_dir(self.config.tasks_dir)
            self._tasks_by_id = {t.task_id: t for t in all_tasks}
        if task_id not in self._tasks_by_id:
            raise KeyError(f"Task '{task_id}' not found in {self.config.tasks_dir}")
        return self._tasks_by_id[task_id]

    async def run_loop(
        self,
        max_items: int | None = None,
        idle_exit_after_polls: int | None = None,
        stale_reclaim_ms: int = 30000,
    ) -> int:
        from agentbench.scheduler.engine import EvaluationScheduler

        scheduler = EvaluationScheduler(self.config, repository=self.repository)
        empty_polls = 0
        processed = 0

        while True:
            if max_items is not None and processed >= max_items:
                break

            # 1. Reclaim any orphaned trials from crashed workers
            reclaimed = await self.queue.reclaim_stale_pending(
                self.consumer_name, min_idle_ms=stale_reclaim_ms
            )
            work_batch = list(reclaimed)
            if not work_batch:
                claimed = await self.queue.claim_next(self.consumer_name, block_ms=200)
                if claimed is not None:
                    work_batch.append(claimed)

            if not work_batch:
                empty_polls += 1
                if idle_exit_after_polls is not None and empty_polls >= idle_exit_after_polls:
                    break
                continue

            empty_polls = 0
            for msg_id, item in work_batch:
                # Idempotent checkpoint check: skip if already completed before previous crash
                completed = await self.repository.get_completed_trial_keys(item.run_id)
                if (item.task_id, item.trial_index) in completed:
                    await self.queue.ack(msg_id)
                    continue

                task = self._resolve_task(item.task_id)
                agent = create_agent_adapter(item.agent_spec, self.config)
                trial = await scheduler.execute_single_isolated_trial(
                    run_id=item.run_id,
                    task=task,
                    agent=agent,
                    trial_index=item.trial_index,
                    force_no_short_circuit=item.force_no_short_circuit,
                )
                await self.repository.save_single_trial(trial)
                await self.queue.ack(msg_id)
                processed += 1
                self.processed_count += 1
                if max_items is not None and processed >= max_items:
                    break

        return processed
