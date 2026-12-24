"""Pluggable Trace & Screenshot Artifact Store (Gzipped LocalFS + S3/MinIO HTTP Adapter)."""

from __future__ import annotations

import gzip
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx


class BaseArtifactStore(ABC):
    """Offloads bulky OTel spans, DOM snapshots, and screenshots out of relational DB rows."""

    @abstractmethod
    async def put_json(self, key: str, payload: dict[str, Any]) -> str:
        """Persist JSON payload compressed and return immutable artifact URI."""

    @abstractmethod
    async def get_json(self, uri: str) -> dict[str, Any]:
        """Load JSON payload by artifact URI."""


class LocalFSArtifactStore(BaseArtifactStore):
    """Stores gzip-compressed JSON blobs on local filesystem (~80% space reduction)."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)

    async def put_json(self, key: str, payload: dict[str, Any]) -> str:
        safe_key = key.lstrip("/").replace("..", "_")
        dest = self.root_dir / f"{safe_key}.json.gz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        dest.write_bytes(gzip.compress(raw, compresslevel=6))
        return f"file://{dest.resolve()}"

    async def get_json(self, uri: str) -> dict[str, Any]:
        path_str = uri.removeprefix("file://")
        raw = gzip.decompress(Path(path_str).read_bytes())
        return json.loads(raw.decode("utf-8"))


class S3MinIOArtifactStore(BaseArtifactStore):
    """S3/MinIO compatible HTTP object storage adapter for distributed cloud deployments."""

    def __init__(
        self,
        endpoint: str,
        bucket: str = "agentbench-artifacts",
        bearer_token: str | None = None,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.bucket = bucket
        self.bearer_token = bearer_token

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", "Content-Encoding": "gzip"}
        if self.bearer_token:
            h["Authorization"] = f"Bearer {self.bearer_token}"
        return h

    async def put_json(self, key: str, payload: dict[str, Any]) -> str:
        safe_key = f"{key.lstrip('/')}.json.gz"
        url = f"{self.endpoint}/{self.bucket}/{safe_key}"
        compressed = gzip.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.put(url, content=compressed, headers=self._headers())
            resp.raise_for_status()
        return f"s3://{self.bucket}/{safe_key}"

    async def get_json(self, uri: str) -> dict[str, Any]:
        rel = uri.removeprefix(f"s3://{self.bucket}/")
        url = f"{self.endpoint}/{self.bucket}/{rel}"
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, headers=self._headers())
            resp.raise_for_status()
            body = resp.content
            try:
                body = gzip.decompress(body)
            except OSError:
                pass
            return json.loads(body.decode("utf-8"))


def create_artifact_store(workspace_dir: Path, s3_endpoint: str | None = None, s3_bucket: str = "agentbench-artifacts") -> BaseArtifactStore:
    if s3_endpoint:
        return S3MinIOArtifactStore(endpoint=s3_endpoint, bucket=s3_bucket)
    return LocalFSArtifactStore(workspace_dir / "artifacts")
