# AnyRay Architecture

> 基于 Ray 的多平台 GPU 弹性计算编排框架 v0.1.0

## 目录结构

```
anyray/
├── pyproject.toml                        # 构建配置(uv_build), Python>=3.10
├── anyray.example.toml                   # 配置模板
├── anyray.toml                           # 运行配置 (gitignored)
├── README.md                             # 项目说明与API示例
├── .docs/
│   ├── Architecture.md                   # 本文档 — 架构全景
│   └── Usage.md                          # CLI与API使用指南
├── src/anyray/
│   ├── __init__.py                       # 版本号, 导出AnyRay
│   ├── core.py                           # AnyRay门面类 — 统一协调所有子系统
│   ├── config.py                         # AnyRayConfig — TOML配置解析与校验
│   ├── models.py                         # Pydantic数据模型 (GPU/Instance/Job/Deployment)
│   ├── cli.py                            # 命令行工具 (anyray serve/status/nodes/...)
│   ├── ray_manager.py                    # Ray集群生命周期管理 (init/shutdown/status)
│   │
│   ├── providers/                        # === GPU云平台抽象层 ===
│   │   ├── protocol.py                   # CloudProvider Protocol — 接入契约
│   │   ├── registry.py                   # ProviderRegistry — 动态注册/importlib加载
│   │   ├── node_provider.py              # AnyRayNodeProvider — 节点生命周期 + 策略路由
│   │   ├── static.py                     # StaticProvider — 自有节点 + SSH keepalive
│   │   └── backends/
│   │       ├── autodl.py                 # AutoDL Backend (httpx + REST API)
│   │       ├── ucloud.py                 # UCloud Backend (SHA1签名认证)
│   │       └── compshare.py              # 优云智算 Backend (公钥签名, BGP IP, root:23)
│   │
│   ├── services/                         # === 工作负载执行层 ===
│   │   ├── docker.py                     # DockerRuntime — SSH远程Docker容器管理
│   │   ├── serve.py                      # ServeManager — Ray Serve部署 (scale-to-zero)
│   │   └── jobs.py                       # JobManager — Ray Job提交/监控
│   │
│   ├── scheduler/                        # === 调度与资源管理 ===
│   │   ├── scheduler.py                  # Scheduler — 四策略评分 (cost/priority/balanced/rr)
│   │   ├── reservation.py                # ReservationManager — 定时预约GPU资源
│   │   └── warm_pool.py                  # WarmPool — 预热实例池, 减少冷启动
│   │
│   ├── security/                         # === 安全层 ===
│   │   ├── credentials.py                # CredentialVault — Fernet对称加密凭证存储
│   │   ├── auth.py                       # AuthManager — API Key生成/校验 + JWT签发/验证
│   │   └── middleware.py                 # ASGI AuthMiddleware — HTTP认证, WebSocket放行
│   │
│   ├── wallet/                           # === 财务管理 ===
│   │   └── manager.py                    # WalletManager — 多平台余额聚合, 日预算控制
│   │
│   ├── audit/                            # === 审计系统 ===
│   │   ├── models.py                     # AuditRecord — 审计数据模型
│   │   ├── store.py                      # AuditStore — SQLite持久化存储
│   │   └── logger.py                     # AuditLogger — 结构化审计日志接口
│   │
│   ├── dashboard/                        # === Web Dashboard ===
│   │   ├── app.py                        # create_dashboard_app — FastAPI应用工厂
│   │   ├── api.py                        # REST API (10+端点) + HTML页面服务
│   │   ├── websocket.py                  # WebSocket SSH终端 (asyncssh → xterm.js)
│   │   └── dashboard.html                # 单页Dashboard (原生JS + xterm.js)
│   │
│   └── observability/                    # === 可观测性 ===
│       └── metrics.py                    # Prometheus + Grafana 进程管理
│
└── tests/                                # 105 tests
    ├── test_providers.py      (9)        # Protocol一致性 + Registry CRUD
    ├── test_node_provider.py  (7)        # 节点生命周期 + 策略路由
    ├── test_audit.py          (3)        # SQLite审计存储
    ├── test_static.py         (6)        # 静态节点 + keepalive
    ├── test_services.py      (17)        # Docker + Serve + Jobs
    ├── test_security.py      (19)        # 凭证加密 + API Key/JWT + Dashboard认证
    ├── test_scheduler.py     (20)        # 调度策略 + 预约 + WarmPool
    ├── test_ucloud.py         (7)        # UCloud Backend (respx mock)
    └── test_compshare.py     (17)        # Compshare Backend (respx mock)
```

## 系统架构

```
                    ┌──────────────────────────────┐
                    │        anyray serve (CLI)     │
                    │         uvicorn + wsproto     │
                    └──────────┬───────────────────┘
                               │
              ┌────────────────┼────────────────┐
              │ CORSMiddleware │ AuthMiddleware  │    ASGI中间件栈
              │    (外层)      │    (内层)        │    WebSocket直接放行
              └────────────────┼────────────────┘
                               │
         ┌─────────────────────┼─────────────────────┐
         │              FastAPI Application           │
         │                                            │
         │  REST API          WebSocket Terminal       │
         │  /api/v1/*         /api/v1/terminal/{id}   │
         │  (api.py)          (websocket.py)           │
         └─────────┬─────────────────┬────────────────┘
                   │                 │
                   ▼                 ▼
         ┌─────────────────┐  ┌──────────────┐
         │   AnyRay Core   │  │   asyncssh   │
         │   (core.py)     │  │ SSH → xterm   │
         └────────┬────────┘  └──────────────┘
                  │
    ┌─────────────┼─────────────┬──────────────┐
    ▼             ▼             ▼              ▼
┌────────┐  ┌──────────┐  ┌─────────┐  ┌──────────┐
│Provider│  │ Services │  │Scheduler│  │ Security │
│Registry│  │          │  │         │  │          │
│        │  │ Docker   │  │ 4-策略  │  │ API Key  │
│AutoDL  │  │ Serve    │  │ 预约    │  │ JWT      │
│UCloud  │  │ Jobs     │  │WarmPool │  │ Fernet   │
│Compsh. │  │          │  │         │  │          │
│Static  │  │          │  │         │  │          │
└────┬───┘  └──────────┘  └─────────┘  └──────────┘
     │
     ▼
┌──────────┐  ┌──────────┐  ┌──────────┐
│  Wallet  │  │  Audit   │  │  Observ  │
│ 余额/预算│  │  SQLite  │  │Prometheus│
└──────────┘  └──────────┘  └──────────┘
```

## 核心模块说明

### 1. AnyRay Core (`core.py`)

门面类，统一组装并协调所有子系统。提供以下API：

| 方法组 | 功能 |
|:---|:---|
| `register_provider` / `unregister_provider` | Provider CRUD |
| `deploy_serve` / `scale_serve` / `delete_serve` | Ray Serve 部署管理 |
| `submit_job` / `cancel_job` / `job_status` | Ray Job 提交/监控 |
| `rent_node` / `terminate_node` | GPU节点租用/释放 |
| `setup_providers` | 从TOML配置加载所有Provider |

### 2. Provider层 (`providers/`)

- **Protocol**: `CloudProvider` — runtime_checkable Protocol，定义9个方法
- **Registry**: 动态注册 + `importlib`按模块路径自动加载
- **NodeProvider**: `create_node(gpu_type, count)` → 策略选择Provider → 创建实例 → 注册节点
- **策略路由**: `ProviderStrategy` 按 `provider_priority` 配置顺序选择最优Provider

#### Provider后端:

| Backend | 认证方式 | SSH默认 | 特殊处理 |
|:---|:---|:---|:---|
| AutoDL | Bearer Token | ubuntu:22 | REST API |
| UCloud | SHA1签名 | root:22 | UCloud API v3 |
| Compshare | 公钥+SHA1签名 | root:23 | BGP公网IP, 端口映射查询 |
| Static | 无 (SSH key) | 配置指定 | keepalive心跳 |

### 3. Dashboard (`dashboard/`)

- **app.py**: FastAPI应用工厂，`ws="wsproto"` WebSocket后端
- **api.py**: 10+个REST端点，HTML无缓存(`Cache-Control: no-cache`)动态服务
- **websocket.py**: asyncssh + xterm.js 实现浏览器内SSH终端
- **dashboard.html**: 单页应用，节点智能轮询（非running时5s刷新，全running后停止）

### 4. 中间件栈

```
外层 → CORSMiddleware (allow_origins=["*"])
内层 → AuthMiddleware  (WebSocket scope直接放行, HTTP检查API Key/JWT)
```

> **关键**: CORSMiddleware必须在外层(后添加)，否则会拦截WebSocket升级请求。
> `from __future__ import annotations` 不可用于包含FastAPI WebSocket handler的文件。

### 5. 调度器 (`scheduler/`)

四种选择策略: `cost` | `priority` | `balanced` | `round_robin`

- **Scheduler**: 评估所有Provider的GPU可用性与成本，返回排序评分
- **ReservationManager**: 定时预约，到期自动触发节点创建
- **WarmPool**: 维护预热实例池，用完归还而非销毁

### 6. 安全 (`security/`)

- **CredentialVault**: Fernet对称加密，key存储于`~/.anyray/vault.key`
- **AuthManager**: API Key (`anyray_` 前缀) + JWT (HS256, 24h过期)
- **ASGI Middleware**: 原生ASGI实现(非BaseHTTPMiddleware)，支持WebSocket

## 配置文件 (`anyray.toml`)

```toml
[cluster]
head_address = "auto"          # Ray head节点地址

[nodes.static]                 # 自有GPU节点
hosts = ["192.168.1.100"]

[providers.compshare]          # 云平台Provider
module = "anyray.providers.backends.compshare.CompshareProvider"
public_key = "..."
private_key_encrypted = "..."  # Fernet加密
region = "cn-wlcb"

[scheduler]
provider_priority = ["static", "compshare"]
strategy = "balanced"
max_daily_budget = 100.0
```

## 开发规范

| 项 | 规范 |
|:---|:---|
| 包管理 | `uv` (虚拟环境 `.venv/`) |
| 代码风格 | `ruff` (line-length=100, target=py310) |
| 类型注解 | 全面使用，Python 3.10+ union语法 |
| 测试 | `pytest`，105个测试覆盖全部模块 |
| 日志 | `logging` 模块，不使用print |
| 临时文件 | `.tmp/` 目录 |
| 文档 | `.docs/` 目录，Markdown格式 |
| 版本管理 | Git，feature完成后提交 |

## 关键技术决策记录

1. **uvicorn WebSocket后端**: 使用`wsproto`而非`websockets`，因`websockets>=16.0`与`uvicorn 0.45.0`不兼容
2. **ASGI中间件**: 不使用`BaseHTTPMiddleware`（不支持WebSocket scope），实现原生ASGI `__call__`
3. **`from __future__ import annotations`**: 不可用于包含FastAPI路由handler的文件（破坏依赖注入类型解析）
4. **HTML服务**: 每次从磁盘读取（开发模式），不缓存到全局变量
5. **Compshare SSH**: 固定`root:23`，不依赖镜像类型推断端口
6. **节点持久化**: 启动时从Provider API恢复已有实例，无需本地数据库
