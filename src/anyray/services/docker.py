"""Docker runtime management — container lifecycle for training/inference workloads."""

from __future__ import annotations

import logging
import subprocess
import shlex
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

log = logging.getLogger(__name__)


class ContainerState(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    PAUSED = "paused"
    EXITED = "exited"
    DEAD = "dead"
    UNKNOWN = "unknown"


@dataclass
class ContainerConfig:
    """Configuration for launching a Docker container on a remote node."""

    image: str
    name: str = ""
    command: str = ""
    gpus: str = "all"
    network: str = "host"
    environment: dict[str, str] = field(default_factory=dict)
    volumes: dict[str, str] = field(default_factory=dict)
    ports: dict[int, int] = field(default_factory=dict)
    shm_size: str = "16g"
    interactive: bool = False
    detach: bool = True
    extra_args: list[str] = field(default_factory=list)

    def to_docker_args(self) -> list[str]:
        args = ["docker", "run"]

        if self.detach:
            args.append("-d")
        if self.name:
            args.extend(["--name", self.name])
        if self.gpus:
            args.extend(["--gpus", self.gpus])
        if self.network:
            args.extend(["--network", self.network])
        if self.shm_size:
            args.extend(["--shm-size", self.shm_size])

        for key, val in self.environment.items():
            args.extend(["-e", f"{key}={val}"])

        for host_path, container_path in self.volumes.items():
            args.extend(["-v", f"{host_path}:{container_path}"])

        for host_port, container_port in self.ports.items():
            args.extend(["-p", f"{host_port}:{container_port}"])

        args.extend(self.extra_args)
        args.append(self.image)

        if self.interactive and not self.command:
            args.extend(["/bin/bash", "-c", "sleep infinity"])
        elif self.command:
            args.extend(shlex.split(self.command))

        return args


@dataclass
class ContainerInfo:
    container_id: str
    name: str
    image: str
    state: ContainerState
    host: str


class DockerRuntime:
    """
    Manages Docker container lifecycle on remote nodes via SSH.
    All operations are synchronous and executed through subprocess + SSH.
    """

    def __init__(self, ssh_timeout: int = 30) -> None:
        self._ssh_timeout = ssh_timeout

    def run_container(
        self,
        host: str,
        config: ContainerConfig,
        ssh_user: str = "root",
        ssh_key: str = "",
    ) -> ContainerInfo:
        docker_args = config.to_docker_args()
        cmd_str = " ".join(shlex.quote(a) for a in docker_args)
        output = self._ssh_exec(host, cmd_str, ssh_user, ssh_key)
        container_id = output.strip()[:12]

        log.info(f"Container started on {host}: {container_id} (image={config.image})")
        return ContainerInfo(
            container_id=container_id,
            name=config.name or container_id,
            image=config.image,
            state=ContainerState.RUNNING,
            host=host,
        )

    def stop_container(
        self,
        host: str,
        container_id: str,
        ssh_user: str = "root",
        ssh_key: str = "",
        timeout: int = 10,
    ) -> None:
        self._ssh_exec(host, f"docker stop -t {timeout} {container_id}", ssh_user, ssh_key)
        log.info(f"Container stopped on {host}: {container_id}")

    def remove_container(
        self,
        host: str,
        container_id: str,
        ssh_user: str = "root",
        ssh_key: str = "",
        force: bool = False,
    ) -> None:
        force_flag = "-f " if force else ""
        self._ssh_exec(host, f"docker rm {force_flag}{container_id}", ssh_user, ssh_key)
        log.info(f"Container removed on {host}: {container_id}")

    def get_container_state(
        self,
        host: str,
        container_id: str,
        ssh_user: str = "root",
        ssh_key: str = "",
    ) -> ContainerState:
        try:
            output = self._ssh_exec(
                host,
                f"docker inspect -f '{{{{.State.Status}}}}' {container_id}",
                ssh_user,
                ssh_key,
            )
            state_str = output.strip().strip("'")
            return ContainerState(state_str) if state_str in ContainerState.__members__.values() else ContainerState.UNKNOWN
        except RuntimeError:
            return ContainerState.UNKNOWN

    def exec_in_container(
        self,
        host: str,
        container_id: str,
        command: str,
        ssh_user: str = "root",
        ssh_key: str = "",
    ) -> str:
        return self._ssh_exec(
            host,
            f"docker exec {container_id} {command}",
            ssh_user,
            ssh_key,
        )

    def get_attach_command(
        self,
        host: str,
        container_id: str,
        ssh_user: str = "root",
        ssh_key: str = "",
    ) -> str:
        """Return the SSH + docker exec command for user to manually attach."""
        key_arg = f"-i {ssh_key} " if ssh_key else ""
        return (
            f"ssh {key_arg}{ssh_user}@{host} -t "
            f"'docker exec -it {container_id} /bin/bash'"
        )

    def pull_image(
        self,
        host: str,
        image: str,
        ssh_user: str = "root",
        ssh_key: str = "",
    ) -> None:
        log.info(f"Pulling image {image} on {host}...")
        self._ssh_exec(host, f"docker pull {image}", ssh_user, ssh_key)
        log.info(f"Image pulled: {image} on {host}")

    def start_ray_worker_container(
        self,
        host: str,
        image: str,
        head_address: str,
        ray_auth_token: str = "",
        node_name: str = "",
        num_gpus: int = 1,
        ssh_user: str = "root",
        ssh_key: str = "",
        extra_env: dict[str, str] | None = None,
    ) -> ContainerInfo:
        """Launch a Ray worker container that auto-joins the cluster."""
        env: dict[str, str] = {
            "RAY_HEAD_ADDRESS": head_address,
            **(extra_env or {}),
        }
        if ray_auth_token:
            env["RAY_AUTH_TOKEN"] = ray_auth_token

        container_name = node_name or f"anyray-worker-{host.replace('.', '-')}"
        ray_start_cmd = (
            f"ray start --address={head_address} "
            f"--num-gpus={num_gpus} --block"
        )

        config = ContainerConfig(
            image=image,
            name=container_name,
            command=ray_start_cmd,
            environment=env,
        )

        return self.run_container(host, config, ssh_user, ssh_key)

    def _ssh_exec(
        self,
        host: str,
        command: str,
        ssh_user: str = "root",
        ssh_key: str = "",
    ) -> str:
        ssh_cmd: list[str] = ["ssh"]
        if ssh_key:
            ssh_cmd.extend(["-i", ssh_key])
        ssh_cmd.extend([
            "-o", "StrictHostKeyChecking=no",
            "-o", f"ConnectTimeout={self._ssh_timeout}",
            f"{ssh_user}@{host}",
            command,
        ])

        log.debug(f"SSH exec on {host}: {command}")
        result = subprocess.run(
            ssh_cmd,
            capture_output=True,
            text=True,
            timeout=self._ssh_timeout + 60,
        )

        if result.returncode != 0:
            error_msg = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(
                f"SSH command failed on {host} (exit={result.returncode}): {error_msg}"
            )

        return result.stdout
