# AnyRay 使用文档

## 目录

1. [环境准备](#1-环境准备)
2. [配置文件](#2-配置文件)
3. [Provider 管理](#3-provider-管理)
4. [节点管理](#4-节点管理)
5. [服务部署 (Serve)](#5-服务部署-serve)
6. [任务提交 (Jobs)](#6-任务提交-jobs)
7. [调度策略](#7-调度策略)
8. [预约系统](#8-预约系统)
9. [冷启动优化 (WarmPool)](#9-冷启动优化-warmpool)
10. [安全配置](#10-安全配置)
11. [Dashboard API](#11-dashboard-api)
12. [预算与钱包](#12-预算与钱包)
13. [审计日志](#13-审计日志)
14. [CLI 命令参考](#14-cli-命令参考)

---

## 1. 环境准备

**依赖**：Python 3.10+, Ray 2.10+

```bash
# 安装（推荐 uv）
uv sync --extra dev

# 验证
uv run pytest tests/ -v
# 88 passed ✅
```

**目录结构约定**：
- `~/.anyray/master.key` — 凭证加密主密钥（自动生成）
- `~/.anyray/audit.db` — 审计日志 SQLite 数据库
- `anyray.toml` — 项目根目录的运行配置文件

---

## 2. 配置文件

以 `anyray.toml` 为主配置，所有模块均从此处读取参数。

```toml
[cluster]
head_address = "auto"       # Ray Head 地址，"auto" = 本机

# ── 节点 ──────────────────────────
[nodes.keepalive]
hosts = ["192.168.1.100"]   # 始终保活的节点

[nodes.static]
hosts = ["192.168.1.101"]   # 自有节点（非保活）

# ── Provider ──────────────────────
[providers.autodl]
module = "anyray.providers.backends.autodl.AutoDLProvider"
token_encrypted = "gAAA..."   # 加密后的 token

[providers.ucloud]
module = "anyray.providers.backends.ucloud.UCloudProvider"
public_key = ""
private_key = ""
project_id = ""
region = "cn-bj2"

# ── 调度 ──────────────────────────
[scheduler]
strategy = "balanced"          # cost | priority | balanced | round_robin
provider_priority = ["static", "autodl", "ucloud"]
idle_timeout_s = 600
max_daily_budget = 100.0       # 日预算 (CNY)

# ── 安全 ──────────────────────────
[security]
api_key_enabled = true

# ── 审计 ──────────────────────────
[audit]
db_path = "~/.anyray/audit.db"
retention_days = 90

# ── Dashboard ─────────────────────
[dashboard]
host = "0.0.0.0"
port = 8080
```

---

## 3. Provider 管理

### 3.1 注册

```python
from anyray.core import AnyRay
from anyray.providers.backends.autodl import AutoDLProvider
from anyray.providers.backends.ucloud import UCloudProvider

cluster = AnyRay.from_config("anyray.toml")

# 方式 1：代码注册
cluster.register_provider(AutoDLProvider(token="your_token"))
cluster.register_provider(UCloudProvider(
    public_key="xxx", private_key="yyy", region="cn-bj2",
))

# 方式 2：配置文件自动加载 (通过 [providers.xxx] 段)
# 启动时 AnyRay 会自动 importlib 加载
```

### 3.2 查看 GPU 规格 & 镜像

```python
provider = cluster.registry.get("autodl")

# GPU 规格
for spec in provider.available_gpu_specs():
    print(f"{spec.name} ({spec.vram_gb}GB) — ¥{spec.hourly_cost}/h")

# 平台镜像
for img in provider.list_images():
    print(f"{img.image_id}: {img.name} (CUDA {img.cuda_version})")
```

### 3.3 自定义 Provider

只需满足 `CloudProvider` Protocol 的 10 个方法：

```python
from anyray.providers.protocol import CloudProvider

class MyProvider:
    @property
    def name(self) -> str: return "my_gpu"
    def create_instance(self, spec): ...
    def terminate_instance(self, handle): ...
    def list_instances(self): ...
    def get_status(self, handle): ...
    def get_connection_info(self, handle): ...
    def available_gpu_specs(self): ...
    def list_images(self, public_only=True): ...
    def estimate_cost(self, spec, hours): ...
    def get_balance(self): ...

assert isinstance(MyProvider(), CloudProvider)  # ✅ runtime check
```

---

## 4. 节点管理

### 静态节点

配置在 `[nodes.static]` 中的自有节点永远可用，不产生费用：

```toml
[nodes.static]
hosts = ["192.168.1.100", "192.168.1.101"]
```

### 保活节点

`[nodes.keepalive]` 中的节点优先承载 `keepalive=True` 的服务：

```toml
[nodes.keepalive]
hosts = ["192.168.1.100"]
```

### 查看节点

```python
nodes = cluster.node_provider.get_all_nodes()
for nid, handle in nodes.items():
    print(f"{nid}: {handle.status.value} @ {handle.internal_ip}")
```

---

## 5. 服务部署 (Serve)

### Scale-to-zero（无请求时归零）

```python
cluster.deploy_serve(
    name="llm-endpoint",
    import_path="my_model:serve_app",
    platform_image_id="image-pytorch-2.1.0-cuda12.1",
    docker_image="my-registry/llm:v1",
    min_replicas=0,           # 0 = scale-to-zero
    max_replicas=8,
    idle_timeout_s=600,       # 无请求 10 分钟后缩容
    gpu_per_replica=1,
)
```

### Keepalive（常驻服务）

```python
cluster.deploy_serve(
    name="core-service",
    import_path="my_service:app",
    min_replicas=2,           # 至少保持 2 个副本
    max_replicas=4,
    keepalive=True,           # 调度到保活节点
)
```

### 管理服务

```python
# 列表
for d in cluster.list_serve_deployments():
    print(f"{d.spec.name}: {d.current_replicas} replicas")

# 删除
cluster.delete_serve("llm-endpoint")
```

---

## 6. 任务提交 (Jobs)

### 普通任务

```python
handle = cluster.submit_job(
    name="train-resnet",
    entrypoint="torchrun --nproc_per_node=4 train.py",
    platform_image_id="image-pytorch-2.1.0-cuda12.1",
    docker_image="my-registry/train:latest",
    num_gpus=4,
)
print(f"Job ID: {handle.job_id}")
```

### 交互式任务

先启动容器但不执行 entrypoint，手动进入容器配置后再启动：

```python
handle = cluster.submit_job(
    name="debug",
    entrypoint="python train.py",
    docker_image="my-registry/debug:latest",
    interactive=True,
)

# 获取进入容器的命令
print(cluster.attach(handle.job_id))
# → ssh -t user@host docker exec -it <container_id> bash

# 手动配置完毕后，启动 entrypoint
cluster.start_job(handle.job_id)
```

### 任务管理

```python
cluster.list_jobs()
cluster.cancel_job("job-abc123")
```

---

## 7. 调度策略

通过 `[scheduler].strategy` 配置，或运行时动态切换：

| 策略 | 说明 |
|:---|:---|
| `cost` | 按小时单价升序，选最便宜的 |
| `priority` | 按 `provider_priority` 列表排序 |
| `balanced` | 综合评分 = 0.3×成本 + 0.3×优先级 + 0.2×余额 + 0.2×GPU匹配 |
| `round_robin` | 所有可用 Provider 轮询 |

```python
from anyray.scheduler.scheduler import SelectionStrategy

# 切换策略
cluster.scheduler.strategy = SelectionStrategy.COST

# 评估所有 Provider
scores = cluster.scheduler.evaluate(gpu_type="A100", estimated_hours=3.0)
for s in scores:
    print(f"{s.provider_name}: available={s.available}, cost=¥{s.cost_per_hour}/h")

# 让调度器自动选择
best = cluster.scheduler.select_provider(gpu_type="A100")
```

---

## 8. 预约系统

```python
from datetime import datetime

# 创建预约
rsv = cluster.reservations.create(
    name="nightly-training",
    gpu_type="A100",
    gpu_count=8,
    provider="autodl",
    start_at=datetime(2025, 6, 1, 2, 0),   # None = 立即
    duration_hours=8.0,
)

# 查看状态
print(rsv.status)          # pending → confirmed → active → completed

# 确认预约（附带成本估算）
cluster.reservations.confirm(rsv.reservation_id, estimated_cost=320.0)

# 查看到期需要激活的预约
for r in cluster.reservations.get_pending():
    print(f"{r.name}: scheduled at {r.start_at}")

# 取消
cluster.reservations.cancel(rsv.reservation_id)
```

---

## 9. 冷启动优化 (WarmPool)

预 创建实例池，减少首次请求的等待时间：

```python
from anyray.scheduler.warm_pool import WarmPoolConfig

# 注册预热池
cluster.warm_pool.register_pool("a100-pool", WarmPoolConfig(
    gpu_type="A100",
    provider="autodl",
    platform_image_id="image-pytorch-2.1.0-cuda12.1",
    pool_size=2,             # 保持 2 个空闲实例
    idle_timeout_s=1800,     # 30 分钟无人使用则释放
))

# 领用一个预热实例
handle = cluster.warm_pool.claim("a100-pool")

# 用完归还
cluster.warm_pool.release("a100-pool", handle.instance_id)

# 检查是否需要补充
need = cluster.warm_pool.needs_replenishment("a100-pool")
print(f"需要补充 {need} 个实例")
```

---

## 10. 安全配置

### 凭证加密

```python
from anyray.security.credentials import CredentialVault

vault = CredentialVault()                       # 自动在 ~/.anyray/master.key 生成密钥
encrypted = vault.encrypt("my_api_token")       # 加密
original = vault.decrypt(encrypted)             # 解密
vault.rotate_key()                              # 轮换密钥（旧密文失效）
```

### API Key 管理

```python
from anyray.security.auth import AuthManager

auth = AuthManager()
raw_key = auth.create_api_key("ci-pipeline", scopes=["read", "deploy"])
# → "anyray_xxxxx"  （仅显示一次，内部存储 SHA-256 哈希）

record = auth.verify_api_key(raw_key)
auth.revoke_api_key(record.key_hash)
```

### JWT

```python
token = auth.issue_jwt("admin@company.com", scopes=["*"], expiry_seconds=86400)
payload = auth.verify_jwt(token)
auth.has_scope(payload, "deploy")   # True
```

---

## 11. Dashboard API

```bash
# 启动（开发模式）
uvicorn anyray.dashboard.app:create_dashboard_app --factory --host 0.0.0.0 --port 8080
```

### 端点一览

| 方法 | 路径 | 说明 | 认证 |
|:---|:---|:---|:---|
| GET | `/api/v1/health` | 健康检查 | 免 |
| GET | `/api/v1/overview` | 集群概览 | 需 |
| GET | `/api/v1/providers` | Provider + GPU + 镜像 + 余额 | 需 |
| GET | `/api/v1/providers/{name}/images` | 指定 Provider 镜像列表 | 需 |
| GET | `/api/v1/nodes` | 节点列表 | 需 |
| GET | `/api/v1/deployments` | Serve 部署列表 | 需 |
| GET | `/api/v1/jobs` | 任务列表 | 需 |
| GET | `/api/v1/wallet` | 预算与花费 | 需 |
| GET | `/api/v1/audit` | 审计日志（支持过滤） | 需 |

认证头：`X-API-Key: anyray_xxx` 或 `Authorization: Bearer <jwt>`

---

## 12. 预算与钱包

```python
# 查看各平台余额
balances = cluster.wallet.check_all_balances()
# → {"autodl": 150.0, "ucloud": 320.0}

# 花费追踪
cluster.wallet.daily_spending()
cluster.wallet.total_spending()
cluster.wallet.spending_by_provider()
```

`max_daily_budget` 在配置文件中设定，超出时调度器拒绝创建新实例。

---

## 13. 审计日志

所有关键操作自动记录到 SQLite：

```python
events = cluster.audit._store.query(
    event_type="serve",       # 可选: provider, node, serve, job, wallet, security
    limit=20,
)
for e in events:
    print(f"[{e.timestamp}] {e.action.value} {e.resource_type}:{e.resource_id}")
```

---

## 14. CLI 命令参考

```
anyray [-c CONFIG] [-v] <command>

命令:
  status       显示集群状态
  providers    列出已注册 Provider
  nodes        列出所有节点
  deploy       部署 Serve 端点
  submit       提交训练任务
  attach       进入交互式任务容器

示例:
  anyray status
  anyray providers
  anyray deploy llm --image my:latest --import-path model:app --gpu 1
  anyray submit train --image train:v1 --entrypoint "python train.py" --gpus 4
  anyray submit debug --image img:v1 --entrypoint "bash" --interactive
  anyray attach job-abc123
```
