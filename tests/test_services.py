"""Tests for Docker runtime, ServeManager, and JobManager."""

from __future__ import annotations

import pytest

from anyray.services.docker import ContainerConfig, ContainerState
from anyray.services.serve import ServeDeployment, ServeManager
from anyray.services.jobs import JobManager
from anyray.models import DeploymentSpec, JobSpec


class TestContainerConfig:
    def test_basic_docker_args(self) -> None:
        config = ContainerConfig(
            image="nvidia/cuda:12.0-base",
            name="test-container",
            command="python train.py",
        )
        args = config.to_docker_args()
        assert args[0] == "docker"
        assert args[1] == "run"
        assert "-d" in args
        assert "--name" in args
        assert "test-container" in args
        assert "--gpus" in args
        assert "all" in args
        assert "nvidia/cuda:12.0-base" in args
        assert "python" in args
        assert "train.py" in args

    def test_interactive_mode_adds_sleep(self) -> None:
        config = ContainerConfig(
            image="my-image:latest",
            interactive=True,
        )
        args = config.to_docker_args()
        joined = " ".join(args)
        assert "sleep infinity" in joined

    def test_environment_vars(self) -> None:
        config = ContainerConfig(
            image="img:latest",
            environment={"KEY": "VALUE", "FOO": "BAR"},
        )
        args = config.to_docker_args()
        assert "-e" in args
        assert "KEY=VALUE" in args
        assert "FOO=BAR" in args

    def test_volumes(self) -> None:
        config = ContainerConfig(
            image="img:latest",
            volumes={"/host/data": "/container/data"},
        )
        args = config.to_docker_args()
        assert "-v" in args
        assert "/host/data:/container/data" in args

    def test_ports(self) -> None:
        config = ContainerConfig(
            image="img:latest",
            ports={8080: 80},
        )
        args = config.to_docker_args()
        assert "-p" in args
        assert "8080:80" in args

    def test_shm_size(self) -> None:
        config = ContainerConfig(image="img:latest", shm_size="32g")
        args = config.to_docker_args()
        assert "--shm-size" in args
        assert "32g" in args


class TestServeManager:
    def test_deploy_scale_to_zero(self) -> None:
        mgr = ServeManager(head_address="auto")
        spec = DeploymentSpec(
            name="test-svc",
            docker_image="img:latest",
            import_path="my_model:Deployment",
            min_replicas=0,
            max_replicas=4,
            idle_timeout_s=300,
        )
        deployment = mgr.deploy(spec)
        assert deployment.is_scale_to_zero
        assert not deployment.is_keepalive
        assert deployment.spec.name == "test-svc"

    def test_deploy_keepalive(self) -> None:
        mgr = ServeManager()
        spec = DeploymentSpec(
            name="keepalive-svc",
            docker_image="img:latest",
            import_path="my_model:Deployment",
            min_replicas=2,
            max_replicas=8,
            keepalive=True,
        )
        deployment = mgr.deploy(spec)
        assert not deployment.is_scale_to_zero
        assert deployment.is_keepalive
        assert deployment.current_replicas == 2

    def test_list_and_get(self) -> None:
        mgr = ServeManager()
        spec1 = DeploymentSpec(
            name="svc-a", docker_image="img", import_path="a:A",
        )
        spec2 = DeploymentSpec(
            name="svc-b", docker_image="img", import_path="b:B",
        )
        mgr.deploy(spec1)
        mgr.deploy(spec2)

        assert len(mgr.list_deployments()) == 2
        assert mgr.get("svc-a").spec.name == "svc-a"

    def test_delete(self) -> None:
        mgr = ServeManager()
        spec = DeploymentSpec(
            name="to-delete", docker_image="img", import_path="x:X",
        )
        mgr.deploy(spec)
        mgr.delete("to-delete")
        assert len(mgr.list_deployments()) == 0

    def test_delete_missing_raises(self) -> None:
        mgr = ServeManager()
        with pytest.raises(KeyError):
            mgr.delete("nonexistent")

    def test_serve_config_scale_to_zero(self) -> None:
        mgr = ServeManager()
        spec = DeploymentSpec(
            name="zero",
            docker_image="img",
            import_path="m:M",
            min_replicas=0,
            max_replicas=10,
            idle_timeout_s=900,
            gpu_per_replica=2,
        )
        config = mgr._build_serve_config(spec)
        assert config["autoscaling_config"]["min_replicas"] == 0
        assert config["autoscaling_config"]["downscale_delay_s"] == 900
        assert config["autoscaling_config"]["upscale_delay_s"] == 0
        assert config["ray_actor_options"]["num_gpus"] == 2


class TestJobManager:
    def test_submit_without_ray_or_host(self) -> None:
        jm = JobManager(head_address="auto")
        spec = JobSpec(
            name="test-train",
            docker_image="train:latest",
            entrypoint="python train.py",
            num_gpus=2,
        )
        handle = jm.submit(spec)
        assert handle.job_id.startswith("job-")
        assert handle.spec.name == "test-train"

    def test_list_jobs(self) -> None:
        jm = JobManager()
        spec1 = JobSpec(name="j1", docker_image="img", entrypoint="echo 1")
        spec2 = JobSpec(name="j2", docker_image="img", entrypoint="echo 2")
        jm.submit(spec1)
        jm.submit(spec2)
        assert len(jm.list_jobs()) == 2

    def test_interactive_flag(self) -> None:
        jm = JobManager()
        spec = JobSpec(
            name="interactive-job",
            docker_image="img:latest",
            entrypoint="python train.py",
            interactive=True,
        )
        handle = jm.submit(spec)
        assert handle.spec.interactive

    def test_cancel_missing_raises(self) -> None:
        jm = JobManager()
        with pytest.raises(KeyError):
            jm.cancel("nonexistent-job")

    def test_attach_non_interactive_raises(self) -> None:
        jm = JobManager()
        spec = JobSpec(name="normal", docker_image="img", entrypoint="echo 1")
        handle = jm.submit(spec)
        with pytest.raises(ValueError, match="not in interactive mode"):
            jm.attach_command(handle.job_id)
