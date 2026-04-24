<div align="center">

# ⚡ AnyRay

**Multi-platform GPU Elastic Compute Orchestration**

*在 AutoDL、UCloud 等多个 GPU 云平台之间建立统一的弹性调度集群*

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![Ray](https://img.shields.io/badge/Ray-2.10%2B-00b4d8)](https://ray.io)
[![Tests](https://img.shields.io/badge/Tests-105%20passed-brightgreen)](#测试)

</div>

---

## 概述

AnyRay 是一个基于 [Ray](https://ray.io) 的轻量级分布式 GPU 调度框架。它通过插件式 Provider 架构，将不同 GPU 云平台（AutoDL、UCloud 等）和自有节点统一纳管，实现：

- **弹性伸缩** — 需求来临时自动租用 GPU 实例，空闲时自动释放
- **Serverless 推理** — scale-to-zero，请求到达时冷启动，空闲超时后归零
- **多策略调度** — 成本优先 / 优先级 / 综合评分 / 轮询，四种策略可选
- **容器化工作负载** — Docker 隔离，支持交互式配置（`attach`进入容器手动调参）
- **预约与预热** — 定时预约 GPU 资源，WarmPool 减少冷启动延迟
- **安全与审计** — API Key / JWT 认证，Fernet 凭证加密，全链路审计日志
- **Web Dashboard** — FastAPI REST API，实时查看集群状态

## 架构

```
┌─────────────────────────────────────────────────────────┐
│                      AnyRay Core                        │
│                     (core.py facade)                    │
├──────────┬──────────┬──────────┬──────────┬─────────────┤
│ Provider │ Services │ Security │ Schedule │ Observ.     │
│──────────│──────────│──────────│──────────│─────────────│
│ AutoDL   │ Docker   │ API Key  │ Scheduler│ Audit Log   │
│ UCloud   │ Serve    │ JWT      │ Reserve  │ Wallet      │
│ Static   │ Jobs     │ Fernet   │ WarmPool │ Dashboard   │
│ Custom.. │          │ TLS      │          │             │
└──────────┴──────────┴──────────┴──────────┴─────────────┘
```

## 快速开始

### 安装

```bash
# 推荐使用 uv
uv sync
uv sync --extra dev   # 含测试依赖

# 或 pip
pip install -e ".[dev]"
```

### 配置

复制配置模板并编辑：

```bash
cp anyray.example.toml anyray.toml
```

```toml
[cluster]
head_address = "auto"

[nodes.keepalive]
hosts = ["192.168.1.100"]

[nodes.static]
hosts = ["192.168.1.101"]

[providers.autodl]
module = "anyray.providers.backends.autodl.AutoDLProvider"
token_encrypted = ""    # 通过 CredentialVault 加密后填入

[providers.ucloud]
module = "anyray.providers.backends.ucloud.UCloudProvider"
public_key = ""
private_key = ""
region = "cn-bj2"

[scheduler]
provider_priority = ["static", "autodl", "ucloud"]
strategy = "balanced"   # cost | priority | balanced | round_robin
max_daily_budget = 100.0
```

### 运行

```bash
# 查看集群状态
anyray status

# 查看已注册 Provider
anyray providers

# 查看节点
anyray nodes
```

## 使用示例

### Python API

```python
from anyray.core import AnyRay
from anyray.providers.backends.autodl import AutoDLProvider

# 初始化
cluster = AnyRay.from_config("anyray.toml")

# 按需注册 Provider
cluster.register_provider(AutoDLProvider(token="your_token"))

# 部署 Serverless 推理服务 (scale-to-zero)
cluster.deploy_serve(
    name="llm-inference",
    import_path="my_model:LLMDeployment",
    platform_image_id="image-pytorch-2.1.0-cuda12.1",
    docker_image="my-registry/llm-server:latest",
    min_replicas=0,
    max_replicas=4,
    idle_timeout_s=600,
    gpu_per_replica=1,
)

# 提交训练任务
handle = cluster.submit_job(
    name="finetune-bert",
    entrypoint="python train.py --epochs 10",
    platform_image_id="image-pytorch-2.1.0-cuda12.1",
    docker_image="my-registry/train:latest",
    num_gpus=4,
)

# 交互式任务 — 进入容器手动配置
handle = cluster.submit_job(
    name="debug-session",
    entrypoint="python train.py",
    docker_image="my-registry/debug:latest",
    interactive=True,
)
print(cluster.attach(handle.job_id))  # 获取 docker exec 命令
```

### 调度 & 预约

```python
# 查看各 Provider 评分
scores = cluster.scheduler.evaluate(gpu_type="A100", estimated_hours=2.0)
for s in scores:
    print(f"{s.provider_name}: score={s.score:.2f}, cost={s.cost_per_hour}/h")

# 预约未来资源
rsv = cluster.reservations.create(
    name="weekly-training",
    gpu_type="A100",
    gpu_count=8,
    provider="autodl",
    start_at=datetime(2025, 1, 15, 2, 0),
    duration_hours=12.0,
)
```

### Dashboard API

```bash
# 启动 Dashboard
uvicorn anyray.dashboard.app:create_dashboard_app --factory --port 8080

# 主要端点
GET /api/v1/health          # 健康检查（免认证）
GET /api/v1/overview        # 集群概览
GET /api/v1/providers       # Provider 列表 + 余额 + 镜像
GET /api/v1/nodes           # 节点状态
GET /api/v1/deployments     # Serve 部署列表
GET /api/v1/jobs            # 任务列表
GET /api/v1/wallet          # 预算与花费
GET /api/v1/audit           # 审计日志
```

认证方式（二选一）：
```bash
# API Key
curl -H "X-API-Key: anyray_xxxx" http://localhost:8080/api/v1/overview

# JWT Bearer
curl -H "Authorization: Bearer <token>" http://localhost:8080/api/v1/overview
```

## 自定义 Provider

实现 `CloudProvider` Protocol 即可接入任意 GPU 平台：

```python
from anyray.models import *
from anyray.providers.protocol import CloudProvider

class MyGPUProvider:
    """只需实现以下方法即可自动满足 CloudProvider Protocol。"""

    @property
    def name(self) -> str:
        return "my_platform"

    def create_instance(self, spec: InstanceSpec) -> InstanceHandle: ...
    def terminate_instance(self, handle: InstanceHandle) -> None: ...
    def list_instances(self) -> list[InstanceHandle]: ...
    def get_status(self, handle: InstanceHandle) -> InstanceStatus: ...
    def get_connection_info(self, handle: InstanceHandle) -> ConnectionInfo: ...
    def available_gpu_specs(self) -> list[GPUSpec]: ...
    def list_images(self, public_only: bool = True) -> list[PlatformImage]: ...
    def estimate_cost(self, spec: InstanceSpec, hours: float) -> float: ...
    def get_balance(self) -> float: ...

# 注册
cluster.register_provider(MyGPUProvider())
```

也可以在配置文件中声明，AnyRay 会通过 `importlib` 按需加载：

```toml
[providers.my_platform]
module = "my_package.providers.MyGPUProvider"
api_url = "https://..."
```

## 测试

```bash
uv run pytest tests/ -v
# 105 passed ✅
```

| 测试文件 | 数量 | 覆盖 |
|:---|:---:|:---|
| test_providers | 9 | Protocol + Registry |
| test_node_provider | 7 | NodeProvider + Strategy |
| test_audit | 3 | 审计日志 |
| test_static | 6 | 静态节点 |
| test_services | 17 | Docker + Serve + Jobs |
| test_security | 19 | 凭证 + API Key/JWT + Dashboard |
| test_scheduler | 20 | 调度 + 预约 + WarmPool |
| test_ucloud | 7 | UCloud Backend |
| test_compshare | 17 | Compshare Backend |

## 项目结构

```
src/anyray/
├── core.py              # 门面类 — 统一入口
├── models.py            # 数据模型 (Pydantic)
├── config.py            # TOML 配置
├── cli.py               # CLI 工具
├── ray_manager.py       # Ray 集群管理
├── providers/
│   ├── protocol.py      # CloudProvider Protocol
│   ├── registry.py      # 动态注册
│   ├── node_provider.py # Ray autoscaler 集成
│   ├── static.py        # 自有节点
│   └── backends/
│       ├── autodl.py    # AutoDL
│       ├── ucloud.py    # UCloud
│       └── compshare.py # 优云智算
├── services/
│   ├── docker.py        # Docker 运行时 (SSH)
│   ├── serve.py         # Ray Serve 管理
│   └── jobs.py          # 任务管理
├── security/
│   ├── credentials.py   # Fernet 加密
│   ├── auth.py          # API Key + JWT
│   └── middleware.py    # ASGI 中间件
├── scheduler/
│   ├── scheduler.py     # 多策略调度
│   ├── reservation.py   # 预约系统
│   └── warm_pool.py     # 冷启动优化
├── wallet/manager.py    # 余额 / 预算
├── audit/               # 审计日志 (SQLite)
├── dashboard/           # Web Dashboard (FastAPI + WebSocket SSH)
└── observability/       # Prometheus + Grafana
```

## License

MIT
