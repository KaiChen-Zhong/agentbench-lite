"""Kubernetes Batch v1 Job manifest builder & remote sandbox adapter for cluster-scale evaluation."""

from __future__ import annotations

from typing import Any

from agentbench.schemas.task import TaskSpec


def build_k8s_eval_job_manifest(
    run_id: str,
    task: TaskSpec,
    trial_index: int = 0,
    namespace: str = "agentbench-eval",
    runner_image: str = "ghcr.io/agentbench/runner:0.1.0",
    runtime_class_name: str = "gvisor",
) -> dict[str, Any]:
    """Build hardened Kubernetes Job spec running under gVisor RuntimeClass."""
    res = task.environment.resources
    job_name = f"ab-{run_id[:8]}-{task.task_id.lower().replace('_', '-')[:28]}-t{trial_index}"

    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": job_name,
            "namespace": namespace,
            "labels": {
                "app.kubernetes.io/name": "agentbench-lite",
                "agentbench.io/run-id": run_id,
                "agentbench.io/task-id": task.task_id,
                "agentbench.io/scenario": task.scenario,
            },
        },
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 300,
            "activeDeadlineSeconds": int(res.timeout_sec) + 30,
            "template": {
                "metadata": {
                    "labels": {
                        "agentbench.io/job": job_name,
                    }
                },
                "spec": {
                    "runtimeClassName": runtime_class_name,
                    "restartPolicy": "Never",
                    "automountServiceAccountToken": False,
                    "securityContext": {
                        "runAsNonRoot": True,
                        "runAsUser": 10001,
                        "seccompProfile": {"type": "RuntimeDefault"},
                    },
                    "containers": [
                        {
                            "name": "trial-runner",
                            "image": runner_image,
                            "args": [
                                "agentbench",
                                "run-single",
                                "--task-id",
                                task.task_id,
                                "--trial-index",
                                str(trial_index),
                            ],
                            "securityContext": {
                                "allowPrivilegeEscalation": False,
                                "capabilities": {"drop": ["ALL"]},
                                "readOnlyRootFilesystem": False,
                            },
                            "resources": {
                                "requests": {
                                    "cpu": f"{max(0.25, res.cpu_cores / 2):.2f}",
                                    "memory": f"{res.memory_mb}Mi",
                                },
                                "limits": {
                                    "cpu": f"{res.cpu_cores:.2f}",
                                    "memory": f"{res.memory_mb}Mi",
                                },
                            },
                        }
                    ],
                },
            },
        },
    }
