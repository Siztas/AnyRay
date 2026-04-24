"""Ray Jobs management — training, fine-tuning, and batch job submission."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from anyray.models import JobHandle, JobSpec, JobStatus
from anyray.services.docker import ContainerConfig, ContainerInfo, DockerRuntime

log = logging.getLogger(__name__)


class JobManager:
    """
    Manages training/fine-tuning/batch jobs via Ray Jobs API.
    Jobs run inside Docker containers on Ray worker nodes.

    Supports two modes:
    - Normal: container starts and executes entrypoint immediately
    - Interactive: container starts with shell, user attaches to configure manually
    """

    def __init__(
        self,
        head_address: str = "auto",
        docker_runtime: DockerRuntime | None = None,
    ) -> None:
        self._head_address = head_address
        self._docker = docker_runtime or DockerRuntime()
        self._jobs: dict[str, _TrackedJob] = {}

    def submit(
        self,
        spec: JobSpec,
        node_host: str = "",
        ssh_user: str = "root",
        ssh_key: str = "",
    ) -> JobHandle:
        job_id = f"job-{uuid.uuid4().hex[:12]}"

        handle = JobHandle(job_id=job_id, spec=spec)

        if node_host:
            container = self._launch_container(
                job_id=job_id,
                spec=spec,
                host=node_host,
                ssh_user=ssh_user,
                ssh_key=ssh_key,
            )
            handle.container_id = container.container_id
            handle.node_id = node_host
            handle.status = JobStatus.RUNNING
        else:
            if self._is_ray_available():
                submission_id = self._submit_via_ray_jobs(job_id, spec)
                handle.container_id = submission_id
                handle.status = JobStatus.RUNNING
            else:
                log.warning("No target node specified and Ray not available. Job registered but not started.")
                handle.status = JobStatus.PENDING

        self._jobs[job_id] = _TrackedJob(handle=handle, spec=spec)

        mode = "interactive" if spec.interactive else "normal"
        log.info(f"Job submitted: {job_id} ({spec.name}, mode={mode}, host={node_host or 'ray'})")
        return handle

    def get_status(self, job_id: str) -> JobStatus:
        tracked = self._jobs.get(job_id)
        if tracked is None:
            raise KeyError(f"Job '{job_id}' not found")

        if self._is_ray_available() and not tracked.handle.node_id:
            return self._query_ray_job_status(tracked.handle.container_id)

        if tracked.handle.node_id and tracked.handle.container_id:
            state = self._docker.get_container_state(
                tracked.handle.node_id,
                tracked.handle.container_id,
            )
            from anyray.services.docker import ContainerState

            state_map = {
                ContainerState.RUNNING: JobStatus.RUNNING,
                ContainerState.EXITED: JobStatus.SUCCEEDED,
                ContainerState.DEAD: JobStatus.FAILED,
                ContainerState.CREATED: JobStatus.PENDING,
            }
            return state_map.get(state, JobStatus.RUNNING)

        return tracked.handle.status

    def cancel(self, job_id: str) -> None:
        tracked = self._jobs.get(job_id)
        if tracked is None:
            raise KeyError(f"Job '{job_id}' not found")

        if tracked.handle.node_id and tracked.handle.container_id:
            self._docker.stop_container(
                tracked.handle.node_id,
                tracked.handle.container_id,
            )
            self._docker.remove_container(
                tracked.handle.node_id,
                tracked.handle.container_id,
                force=True,
            )
        elif self._is_ray_available():
            self._cancel_ray_job(tracked.handle.container_id)

        tracked.handle.status = JobStatus.CANCELLED
        log.info(f"Job cancelled: {job_id}")

    def attach_command(self, job_id: str) -> str:
        """Return the SSH+docker exec command string for attaching to an interactive job."""
        tracked = self._jobs.get(job_id)
        if tracked is None:
            raise KeyError(f"Job '{job_id}' not found")

        if not tracked.spec.interactive:
            raise ValueError(f"Job '{job_id}' is not in interactive mode")

        if not tracked.handle.node_id or not tracked.handle.container_id:
            raise RuntimeError(f"Job '{job_id}' has no running container")

        return self._docker.get_attach_command(
            tracked.handle.node_id,
            tracked.handle.container_id,
        )

    def start_entrypoint(self, job_id: str) -> None:
        """For interactive jobs: execute the original entrypoint after manual configuration."""
        tracked = self._jobs.get(job_id)
        if tracked is None:
            raise KeyError(f"Job '{job_id}' not found")

        if not tracked.spec.interactive:
            raise ValueError(f"Job '{job_id}' is not interactive")

        if tracked.handle.node_id and tracked.handle.container_id:
            self._docker.exec_in_container(
                tracked.handle.node_id,
                tracked.handle.container_id,
                f"nohup {tracked.spec.entrypoint} > /tmp/job.log 2>&1 &",
            )
            log.info(f"Entrypoint started for interactive job: {job_id}")

    def list_jobs(self) -> list[JobHandle]:
        return [t.handle for t in self._jobs.values()]

    def _launch_container(
        self,
        job_id: str,
        spec: JobSpec,
        host: str,
        ssh_user: str,
        ssh_key: str,
    ) -> ContainerInfo:
        env: dict[str, str] = {}
        if spec.runtime_env:
            for k, v in spec.runtime_env.items():
                if isinstance(v, str):
                    env[k] = v

        container_name = f"anyray-{job_id}"

        if spec.interactive:
            command = ""  # ContainerConfig handles interactive via sleep infinity
        else:
            command = spec.entrypoint

        config = ContainerConfig(
            image=spec.docker_image,
            name=container_name,
            command=command,
            interactive=spec.interactive,
            environment=env,
        )

        return self._docker.run_container(host, config, ssh_user, ssh_key)

    def _submit_via_ray_jobs(self, job_id: str, spec: JobSpec) -> str:
        try:
            from ray.job_submission import JobSubmissionClient

            dashboard_url = self._head_address
            if dashboard_url == "auto":
                dashboard_url = "http://127.0.0.1:8265"
            elif not dashboard_url.startswith("http"):
                dashboard_url = f"http://{dashboard_url}:8265"

            client = JobSubmissionClient(dashboard_url)

            runtime_env: dict[str, Any] = spec.runtime_env or {}
            if spec.docker_image:
                runtime_env.setdefault("container", {"image": spec.docker_image})

            submission_id = client.submit_job(
                entrypoint=spec.entrypoint,
                submission_id=job_id,
                runtime_env=runtime_env if runtime_env else None,
                entrypoint_num_gpus=spec.num_gpus,
            )

            log.info(f"Ray job submitted: {submission_id}")
            return submission_id

        except ImportError:
            raise RuntimeError("ray package not installed, cannot submit via Ray Jobs API")

    def _query_ray_job_status(self, submission_id: str) -> JobStatus:
        try:
            from ray.job_submission import JobSubmissionClient, JobStatus as RayJobStatus

            dashboard_url = self._head_address
            if dashboard_url == "auto":
                dashboard_url = "http://127.0.0.1:8265"
            elif not dashboard_url.startswith("http"):
                dashboard_url = f"http://{dashboard_url}:8265"

            client = JobSubmissionClient(dashboard_url)
            status = client.get_job_status(submission_id)

            ray_to_anyray = {
                RayJobStatus.PENDING: JobStatus.PENDING,
                RayJobStatus.RUNNING: JobStatus.RUNNING,
                RayJobStatus.SUCCEEDED: JobStatus.SUCCEEDED,
                RayJobStatus.FAILED: JobStatus.FAILED,
                RayJobStatus.STOPPED: JobStatus.CANCELLED,
            }
            return ray_to_anyray.get(status, JobStatus.RUNNING)
        except Exception:
            log.exception("Failed to query Ray job status")
            return JobStatus.RUNNING

    def _cancel_ray_job(self, submission_id: str) -> None:
        try:
            from ray.job_submission import JobSubmissionClient

            dashboard_url = self._head_address
            if dashboard_url == "auto":
                dashboard_url = "http://127.0.0.1:8265"
            elif not dashboard_url.startswith("http"):
                dashboard_url = f"http://{dashboard_url}:8265"

            client = JobSubmissionClient(dashboard_url)
            client.stop_job(submission_id)
        except Exception:
            log.exception(f"Failed to cancel Ray job {submission_id}")

    @staticmethod
    def _is_ray_available() -> bool:
        try:
            import ray

            return ray.is_initialized()
        except ImportError:
            return False


class _TrackedJob:
    __slots__ = ("handle", "spec")

    def __init__(self, handle: JobHandle, spec: JobSpec) -> None:
        self.handle = handle
        self.spec = spec
