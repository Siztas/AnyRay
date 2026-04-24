"""AnyRay CLI — command-line interface for cluster management."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_CONFIG_FILE = "anyray.toml"


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="anyray",
        description="AnyRay — Multi-platform GPU elastic compute orchestration",
    )
    parser.add_argument("-c", "--config", default=_CONFIG_FILE, help="Config file path")
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")

    sub = parser.add_subparsers(dest="command")

    # ── init ──
    sub.add_parser("init", help="Initialize config file and credentials")

    # ── serve (head node) ──
    serve_p = sub.add_parser("serve", help="Start AnyRay head node as a long-running service")
    serve_p.add_argument("--host", default="0.0.0.0", help="Dashboard bind host")
    serve_p.add_argument("--port", type=int, default=8080, help="Dashboard bind port")
    serve_p.add_argument("--no-auth", action="store_true", help="Disable API authentication")
    serve_p.add_argument("--no-dashboard", action="store_true", help="Disable dashboard")
    serve_p.add_argument("--no-ray", action="store_true", help="Do not auto-start Ray head node")
    serve_p.add_argument("--no-metrics", action="store_true", help="Do not auto-start Prometheus/Grafana")

    # ── status ──
    sub.add_parser("status", help="Show cluster overview")

    # ── provider ──
    prov_p = sub.add_parser("provider", help="Manage providers")
    prov_sub = prov_p.add_subparsers(dest="provider_action")

    prov_sub.add_parser("list", help="List registered providers")

    prov_add = prov_sub.add_parser("add", help="Add a provider to config")
    prov_add.add_argument("name", help="Provider name (e.g. autodl, ucloud)")
    prov_add.add_argument("--module", default="", help="Full module path")
    prov_add.add_argument("--token", default="", help="API token (AutoDL)")
    prov_add.add_argument("--public-key", default="", help="Public key (UCloud)")
    prov_add.add_argument("--private-key", default="", help="Private key (UCloud)")
    prov_add.add_argument("--project-id", default="", help="Project ID (UCloud)")
    prov_add.add_argument("--region", default="", help="Region")

    prov_rm = prov_sub.add_parser("remove", help="Remove a provider from config")
    prov_rm.add_argument("name", help="Provider name to remove")

    prov_gpu = prov_sub.add_parser("gpus", help="List GPU specs for a provider")
    prov_gpu.add_argument("name", help="Provider name")

    prov_img = prov_sub.add_parser("images", help="List images for a provider")
    prov_img.add_argument("name", help="Provider name")
    prov_img.add_argument("--all", action="store_true", dest="show_all", help="Include private images")

    prov_bal = prov_sub.add_parser("balance", help="Check provider account balance")
    prov_bal.add_argument("name", nargs="?", default="", help="Provider name (all if empty)")

    # ── node ──
    node_p = sub.add_parser("node", help="Manage nodes")
    node_sub = node_p.add_subparsers(dest="node_action")
    node_sub.add_parser("list", help="List all nodes")

    node_add = node_sub.add_parser("add", help="Add a static node")
    node_add.add_argument("host", help="Node IP/hostname")
    node_add.add_argument("--gpu", default="unknown", help="GPU model name")
    node_add.add_argument("--gpu-count", type=int, default=1)
    node_add.add_argument("--keepalive", action="store_true")

    # ── deploy ──
    deploy_p = sub.add_parser("deploy", help="Deploy a Ray Serve endpoint")
    deploy_p.add_argument("name", help="Deployment name")
    deploy_p.add_argument("--import-path", required=True, help="Ray Serve import path")
    deploy_p.add_argument("--platform-image", default="", help="Platform image ID")
    deploy_p.add_argument("--docker-image", default="", help="Docker image to pull")
    deploy_p.add_argument("--min-replicas", type=int, default=0)
    deploy_p.add_argument("--max-replicas", type=int, default=8)
    deploy_p.add_argument("--gpu", type=int, default=1, help="GPUs per replica")
    deploy_p.add_argument("--gpu-type", default="")
    deploy_p.add_argument("--idle-timeout", type=int, default=600)
    deploy_p.add_argument("--keepalive", action="store_true")

    deploy_ls = sub.add_parser("deployments", help="List Serve deployments")
    deploy_del = sub.add_parser("undeploy", help="Delete a Serve deployment")
    deploy_del.add_argument("name", help="Deployment name to remove")

    # ── submit ──
    submit_p = sub.add_parser("submit", help="Submit a training/batch job")
    submit_p.add_argument("name", help="Job name")
    submit_p.add_argument("--entrypoint", required=True, help="Command to run")
    submit_p.add_argument("--platform-image", default="", help="Platform image ID")
    submit_p.add_argument("--docker-image", default="", help="Docker image to pull")
    submit_p.add_argument("--gpus", type=int, default=1)
    submit_p.add_argument("--gpu-type", default="")
    submit_p.add_argument("--interactive", action="store_true")

    # ── jobs ──
    sub.add_parser("jobs", help="List submitted jobs")

    cancel_p = sub.add_parser("cancel", help="Cancel a job")
    cancel_p.add_argument("job_id", help="Job ID")

    # ── attach ──
    attach_p = sub.add_parser("attach", help="Attach to an interactive job container")
    attach_p.add_argument("job_id", help="Job ID")

    # ── wallet ──
    sub.add_parser("wallet", help="Show budget and spending")

    # ── audit ──
    audit_p = sub.add_parser("audit", help="Query audit logs")
    audit_p.add_argument("--type", default="", help="Event type filter")
    audit_p.add_argument("--limit", type=int, default=20, help="Max events")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.command:
        parser.print_help()
        sys.exit(0)

    if args.command == "init":
        _cmd_init(args)
        return

    from anyray.core import AnyRay

    try:
        cluster = AnyRay.from_config(args.config)
    except FileNotFoundError:
        if args.command == "serve":
            cluster = AnyRay()
        else:
            print(f"Config not found: {args.config}")
            print("Run `anyray init` to create a config file.")
            sys.exit(1)

    _DISPATCH: dict[str, Any] = {
        "serve": lambda: _cmd_serve(cluster, args),
        "status": lambda: _cmd_status(cluster),
        "provider": lambda: _cmd_provider(cluster, args),
        "node": lambda: _cmd_node(cluster, args),
        "deploy": lambda: _cmd_deploy(cluster, args),
        "deployments": lambda: _cmd_deployments(cluster),
        "undeploy": lambda: _cmd_undeploy(cluster, args),
        "submit": lambda: _cmd_submit(cluster, args),
        "jobs": lambda: _cmd_jobs(cluster),
        "cancel": lambda: _cmd_cancel(cluster, args),
        "attach": lambda: _cmd_attach(cluster, args),
        "wallet": lambda: _cmd_wallet(cluster),
        "audit": lambda: _cmd_audit(cluster, args),
    }

    handler = _DISPATCH.get(args.command)
    if handler:
        handler()
    else:
        parser.print_help()


# ═══════════════════════════════════════════════════
# init
# ═══════════════════════════════════════════════════

def _cmd_init(args: argparse.Namespace) -> None:
    config_path = Path(args.config)
    if config_path.exists():
        print(f"Config already exists: {config_path}")
        overwrite = input("Overwrite? [y/N] ").strip().lower()
        if overwrite != "y":
            return

    example = Path(__file__).parent.parent.parent / "anyray.example.toml"
    if not example.exists():
        example = Path("anyray.example.toml")

    if example.exists():
        shutil.copy(example, config_path)
    else:
        config_path.write_text(_DEFAULT_CONFIG)

    print(f"Config created: {config_path}")

    anyray_dir = Path.home() / ".anyray"
    anyray_dir.mkdir(exist_ok=True)
    print(f"Data directory: {anyray_dir}")

    from anyray.security.credentials import CredentialVault
    vault = CredentialVault()
    vault._ensure_key()
    print(f"Master key: {vault._key_path}")

    print("\nNext steps:")
    print(f"  1. Edit {config_path} to configure providers and nodes")
    print("  2. Run `anyray provider add autodl --token YOUR_TOKEN`")
    print("  3. Run `anyray serve` to start the head node")


# ═══════════════════════════════════════════════════
# serve (head node)
# ═══════════════════════════════════════════════════

def _cmd_serve(cluster: Any, args: argparse.Namespace) -> None:
    host = args.host
    port = args.port

    print("=" * 60)
    print("  AnyRay Head Node")
    print("=" * 60)
    print(f"  Config     : {args.config}")

    # Start Ray
    if not args.no_ray:
        from anyray.observability.metrics import set_ray_env_vars
        set_ray_env_vars()
        ray_info = cluster.start_ray(force_head=True)
        print(f"  Ray        : {ray_info['address']}")
        print(f"  Ray UI     : http://{ray_info['dashboard_url']}")
        print(f"  Ray Nodes  : {ray_info['node_count']}")
    else:
        print(f"  Ray        : disabled (--no-ray)")

    # Start Prometheus + Grafana
    metrics_procs: dict[str, Any] = {}
    if not args.no_ray and not args.no_metrics:
        from anyray.observability.metrics import start_all
        metrics_procs = start_all()
        if metrics_procs.get("prometheus"):
            print(f"  Prometheus : http://localhost:9090 (PID={metrics_procs['prometheus'].pid})")
        else:
            print(f"  Prometheus : not started")
        if metrics_procs.get("grafana"):
            print(f"  Grafana    : http://localhost:3000 (PID={metrics_procs['grafana'].pid})")
        else:
            print(f"  Grafana    : not started")

    print(f"  Providers  : {len(cluster.list_providers())}")
    nodes = cluster.node_provider.get_all_nodes()
    print(f"  Nodes      : {len(nodes)}")

    if not args.no_dashboard:
        from anyray.dashboard.app import create_dashboard_app
        from anyray.security.auth import AuthManager

        auth = None if args.no_auth else AuthManager()
        app = create_dashboard_app(
            cluster,
            auth_manager=auth,
            enable_auth=not args.no_auth,
        )

        if auth and not args.no_auth:
            existing = auth.list_api_keys()
            if existing:
                print(f"  API Keys   : {len(existing)} loaded ({', '.join(k.name for k in existing)})")
            else:
                boot_key = auth.create_api_key("admin", scopes=["*"])
                print(f"  API Key    : {boot_key}")
                print("  (save this key — it will not be shown again)")

        print(f"  Dashboard  : http://{host}:{port}")
        print(f"  API Docs   : http://{host}:{port}/docs")
        print("=" * 60)
        print()

        import uvicorn
        try:
            uvicorn.run(app, host=host, port=port, log_level="info", ws="wsproto")
        finally:
            if metrics_procs:
                from anyray.observability.metrics import stop_all
                stop_all(metrics_procs)
            cluster.shutdown_ray()
    else:
        print(f"  Dashboard  : disabled")
        print("=" * 60)
        print("\nHead node running (press Ctrl+C to stop)...")
        try:
            import time
            while True:
                time.sleep(60)
        except KeyboardInterrupt:
            print("\nShutting down...")
        finally:
            if metrics_procs:
                from anyray.observability.metrics import stop_all
                stop_all(metrics_procs)
            cluster.shutdown_ray()


# ═══════════════════════════════════════════════════
# status
# ═══════════════════════════════════════════════════

def _cmd_status(cluster: Any) -> None:
    providers = cluster.list_providers()
    nodes = cluster.node_provider.get_all_nodes()
    deployments = cluster.list_serve_deployments()
    jobs = cluster.list_jobs()

    print(f"Providers    : {len(providers)}  ({', '.join(providers) if providers else 'none'})")
    print(f"Nodes        : {len(nodes)}")
    print(f"Deployments  : {len(deployments)}")
    print(f"Jobs         : {len(jobs)}")

    if nodes:
        print("\nNodes:")
        for nid, h in nodes.items():
            ka = " [keepalive]" if h.tags.get("keepalive") == "true" else ""
            print(f"  {nid:30s}  {h.status.value:10s}  {h.internal_ip:15s}  GPU={h.spec.gpu_spec.name}{ka}")

    if deployments:
        print("\nDeployments:")
        for d in deployments:
            mode = "keepalive" if d.is_keepalive else ("scale-to-zero" if d.is_scale_to_zero else "auto")
            print(f"  {d.spec.name:20s}  replicas={d.current_replicas}  mode={mode}")

    running_jobs = [j for j in jobs if j.status.value in ("pending", "running")]
    if running_jobs:
        print(f"\nActive jobs ({len(running_jobs)}):")
        for j in running_jobs:
            print(f"  {j.job_id:20s}  {j.spec.name:15s}  {j.status.value:10s}  GPUs={j.spec.num_gpus}")


# ═══════════════════════════════════════════════════
# provider
# ═══════════════════════════════════════════════════

def _cmd_provider(cluster: Any, args: argparse.Namespace) -> None:
    action = getattr(args, "provider_action", None)
    if not action:
        print("Usage: anyray provider {list|add|remove|gpus|images|balance}")
        return

    if action == "list":
        _cmd_provider_list(cluster)
    elif action == "add":
        _cmd_provider_add(cluster, args)
    elif action == "remove":
        _cmd_provider_remove(cluster, args)
    elif action == "gpus":
        _cmd_provider_gpus(cluster, args)
    elif action == "images":
        _cmd_provider_images(cluster, args)
    elif action == "balance":
        _cmd_provider_balance(cluster, args)


def _cmd_provider_list(cluster: Any) -> None:
    names = cluster.list_providers()
    if not names:
        print("No providers registered.")
        print("Use `anyray provider add <name>` to add one.")
        return
    print("Registered providers:")
    for name in names:
        balance_str = ""
        if name != "static":
            try:
                provider = cluster.registry.get(name)
                balance = provider.get_balance()
                balance_str = f"  balance=¥{balance:.2f}"
            except Exception:
                pass
        print(f"  {name}{balance_str}")


def _cmd_provider_add(cluster: Any, args: argparse.Namespace) -> None:
    name = args.name.lower()

    _KNOWN_MODULES: dict[str, str] = {
        "autodl": "anyray.providers.backends.autodl.AutoDLProvider",
        "ucloud": "anyray.providers.backends.ucloud.UCloudProvider",
    }

    module = args.module or _KNOWN_MODULES.get(name, "")
    if not module:
        print(f"Unknown provider '{name}'. Specify --module for custom providers.")
        print(f"Known: {', '.join(_KNOWN_MODULES.keys())}")
        return

    config_path = Path(args.config)
    _write_provider_config(config_path, name, module, args)

    # Instantiate and register immediately
    if name == "autodl" and args.token:
        from anyray.providers.backends.autodl import AutoDLProvider
        cluster.register_provider(AutoDLProvider(token=args.token))
        print(f"Provider '{name}' registered and active.")
    elif name == "ucloud" and args.public_key:
        from anyray.providers.backends.ucloud import UCloudProvider
        cluster.register_provider(UCloudProvider(
            public_key=args.public_key,
            private_key=args.private_key,
            project_id=args.project_id,
            region=args.region or "cn-bj2",
        ))
        print(f"Provider '{name}' registered and active.")
    else:
        print(f"Provider '{name}' added to config.")
        print(f"Credentials not provided — edit {config_path} to complete setup.")


def _cmd_provider_remove(cluster: Any, args: argparse.Namespace) -> None:
    name = args.name
    try:
        cluster.unregister_provider(name)
        print(f"Provider '{name}' unregistered.")
    except KeyError:
        print(f"Provider '{name}' not found in active registry.")

    config_path = Path(args.config)
    if config_path.exists():
        _remove_provider_config(config_path, name)


def _cmd_provider_gpus(cluster: Any, args: argparse.Namespace) -> None:
    try:
        provider = cluster.registry.get(args.name)
    except KeyError:
        print(f"Provider '{args.name}' not registered.")
        return

    specs = provider.available_gpu_specs()
    print(f"GPU specs for '{args.name}' ({len(specs)} available):")
    print(f"  {'Name':15s}  {'VRAM':>6s}  {'Cost/h':>8s}  {'ID'}")
    print(f"  {'-'*15}  {'-'*6}  {'-'*8}  {'-'*20}")
    for s in specs:
        print(f"  {s.name:15s}  {s.vram_gb:>4d}GB  ¥{s.hourly_cost:>6.1f}  {s.spec_id}")


def _cmd_provider_images(cluster: Any, args: argparse.Namespace) -> None:
    try:
        provider = cluster.registry.get(args.name)
    except KeyError:
        print(f"Provider '{args.name}' not registered.")
        return

    images = provider.list_images(public_only=not args.show_all)
    scope = "all" if args.show_all else "public"
    print(f"Images for '{args.name}' ({len(images)} {scope}):")
    print(f"  {'ID':40s}  {'Name':40s}  {'CUDA':>6s}")
    print(f"  {'-'*40}  {'-'*40}  {'-'*6}")
    for img in images:
        print(f"  {img.image_id:40s}  {img.name:40s}  {img.cuda_version:>6s}")


def _cmd_provider_balance(cluster: Any, args: argparse.Namespace) -> None:
    if args.name:
        try:
            provider = cluster.registry.get(args.name)
            print(f"{args.name}: ¥{provider.get_balance():.2f}")
        except KeyError:
            print(f"Provider '{args.name}' not registered.")
    else:
        for name in cluster.list_providers():
            if name == "static":
                continue
            try:
                provider = cluster.registry.get(name)
                print(f"  {name:15s}  ¥{provider.get_balance():.2f}")
            except Exception:
                print(f"  {name:15s}  (unavailable)")


# ═══════════════════════════════════════════════════
# node
# ═══════════════════════════════════════════════════

def _cmd_node(cluster: Any, args: argparse.Namespace) -> None:
    action = getattr(args, "node_action", None)
    if not action:
        _cmd_node_list(cluster)
        return
    if action == "list":
        _cmd_node_list(cluster)
    elif action == "add":
        _cmd_node_add(cluster, args)


def _cmd_node_list(cluster: Any) -> None:
    nodes = cluster.node_provider.get_all_nodes()
    if not nodes:
        print("No nodes registered.")
        return
    print(f"{'ID':30s}  {'Status':10s}  {'IP':15s}  {'GPU':15s}")
    print(f"{'-'*30}  {'-'*10}  {'-'*15}  {'-'*15}")
    for nid, h in nodes.items():
        ka = " [KA]" if h.tags.get("keepalive") == "true" else ""
        print(f"{nid:30s}  {h.status.value:10s}  {h.internal_ip:15s}  {h.spec.gpu_spec.name}{ka}")


def _cmd_node_add(cluster: Any, args: argparse.Namespace) -> None:
    from anyray.providers.static import StaticNodeConfig
    from anyray.providers.static import StaticProvider

    config = StaticNodeConfig(
        host=args.host,
        gpu_name=args.gpu,
        gpu_count=args.gpu_count,
        keepalive=args.keepalive,
    )
    cluster._static.add_node(config)
    instances = cluster._static.list_instances()
    cluster._node_provider.register_static_nodes(instances)

    ka = " [keepalive]" if args.keepalive else ""
    print(f"Node added: {args.host} (GPU={args.gpu} x{args.gpu_count}){ka}")


# ═══════════════════════════════════════════════════
# deploy / deployments / undeploy
# ═══════════════════════════════════════════════════

def _cmd_deploy(cluster: Any, args: argparse.Namespace) -> None:
    deployment = cluster.deploy_serve(
        name=args.name,
        import_path=args.import_path,
        platform_image_id=getattr(args, "platform_image", ""),
        docker_image=getattr(args, "docker_image", ""),
        gpu_per_replica=args.gpu,
        gpu_type=args.gpu_type,
        min_replicas=args.min_replicas,
        max_replicas=args.max_replicas,
        idle_timeout_s=args.idle_timeout,
        keepalive=args.keepalive,
    )
    mode = "keepalive" if deployment.is_keepalive else ("scale-to-zero" if deployment.is_scale_to_zero else "auto")
    print(f"Deployed: {deployment.spec.name} (replicas={args.min_replicas}-{args.max_replicas}, mode={mode})")


def _cmd_deployments(cluster: Any) -> None:
    deployments = cluster.list_serve_deployments()
    if not deployments:
        print("No active deployments.")
        return
    print(f"{'Name':20s}  {'Replicas':>10s}  {'Mode':>15s}  {'Image'}")
    print(f"{'-'*20}  {'-'*10}  {'-'*15}  {'-'*30}")
    for d in deployments:
        mode = "keepalive" if d.is_keepalive else ("scale-to-zero" if d.is_scale_to_zero else "auto")
        img = d.spec.docker_image or d.spec.platform_image_id or "-"
        print(f"{d.spec.name:20s}  {d.current_replicas:>10d}  {mode:>15s}  {img}")


def _cmd_undeploy(cluster: Any, args: argparse.Namespace) -> None:
    cluster.delete_serve(args.name)
    print(f"Deployment '{args.name}' removed.")


# ═══════════════════════════════════════════════════
# submit / jobs / cancel / attach
# ═══════════════════════════════════════════════════

def _cmd_submit(cluster: Any, args: argparse.Namespace) -> None:
    handle = cluster.submit_job(
        name=args.name,
        entrypoint=args.entrypoint,
        platform_image_id=getattr(args, "platform_image", ""),
        docker_image=getattr(args, "docker_image", ""),
        num_gpus=args.gpus,
        gpu_type=args.gpu_type,
        interactive=args.interactive,
    )
    print(f"Submitted: {handle.job_id}")
    if args.interactive:
        print(f"  Container will wait for manual configuration.")
        print(f"  Use `anyray attach {handle.job_id}` to enter the container.")


def _cmd_jobs(cluster: Any) -> None:
    jobs = cluster.list_jobs()
    if not jobs:
        print("No jobs submitted.")
        return
    print(f"{'Job ID':20s}  {'Name':15s}  {'Status':10s}  {'GPUs':>4s}  {'Interactive'}")
    print(f"{'-'*20}  {'-'*15}  {'-'*10}  {'-'*4}  {'-'*11}")
    for j in jobs:
        inter = "yes" if j.spec.interactive else "no"
        print(f"{j.job_id:20s}  {j.spec.name:15s}  {j.status.value:10s}  {j.spec.num_gpus:>4d}  {inter}")


def _cmd_cancel(cluster: Any, args: argparse.Namespace) -> None:
    cluster.cancel_job(args.job_id)
    print(f"Job '{args.job_id}' cancelled.")


def _cmd_attach(cluster: Any, args: argparse.Namespace) -> None:
    cmd = cluster.attach(args.job_id)
    print(f"Run this command to enter the container:\n\n  {cmd}\n")


# ═══════════════════════════════════════════════════
# wallet / audit
# ═══════════════════════════════════════════════════

def _cmd_wallet(cluster: Any) -> None:
    print("Wallet Status")
    print(f"  Daily spending  : ¥{cluster.wallet.daily_spending():.2f}")
    print(f"  Total spending  : ¥{cluster.wallet.total_spending():.2f}")
    by_provider = cluster.wallet.spending_by_provider()
    if by_provider:
        print("  By provider:")
        for name, amount in by_provider.items():
            print(f"    {name:15s}  ¥{amount:.2f}")
    balances = cluster.wallet.check_all_balances()
    if balances:
        print("  Balances:")
        for name, bal in balances.items():
            print(f"    {name:15s}  ¥{bal:.2f}")


def _cmd_audit(cluster: Any, args: argparse.Namespace) -> None:
    events = cluster.audit._store.query(
        event_type=args.type or None,
        limit=args.limit,
    )
    if not events:
        print("No audit events found.")
        return
    for e in events:
        ts = e.timestamp.strftime("%Y-%m-%d %H:%M:%S")
        print(f"  [{ts}] {e.action.value:10s} {e.resource_type}:{e.resource_id}")
        if e.error:
            print(f"           ERROR: {e.error}")


# ═══════════════════════════════════════════════════
# config file helpers
# ═══════════════════════════════════════════════════

def _write_provider_config(
    config_path: Path,
    name: str,
    module: str,
    args: argparse.Namespace,
) -> None:
    """Append a provider section to the TOML config."""
    lines: list[str] = [f"\n[providers.{name}]", f'module = "{module}"']

    if name == "autodl":
        token = args.token or ""
        if token:
            from anyray.security.credentials import CredentialVault
            vault = CredentialVault()
            encrypted = vault.encrypt(token)
            lines.append(f'token_encrypted = "{encrypted}"')
        else:
            lines.append('token_encrypted = ""')
    elif name == "ucloud":
        lines.append(f'public_key = "{args.public_key or ""}"')
        lines.append(f'private_key = "{args.private_key or ""}"')
        lines.append(f'project_id = "{args.project_id or ""}"')
        lines.append(f'region = "{args.region or "cn-bj2"}"')
    else:
        # generic: just module path
        pass

    if not config_path.exists():
        config_path.write_text("")

    with open(config_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Config updated: {config_path}")


def _remove_provider_config(config_path: Path, name: str) -> None:
    """Remove a [providers.xxx] section from the TOML config by rewriting."""
    if not config_path.exists():
        return

    text = config_path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    result: list[str] = []
    skip = False
    section_header = f"[providers.{name}]"

    for line in lines:
        stripped = line.strip()
        if stripped == section_header:
            skip = True
            continue
        if skip and stripped.startswith("["):
            skip = False
        if not skip:
            result.append(line)

    config_path.write_text("".join(result), encoding="utf-8")
    print(f"Provider '{name}' removed from {config_path}")


_DEFAULT_CONFIG = """\
# AnyRay Configuration

[cluster]
head_address = "auto"

[nodes.keepalive]
hosts = []

[nodes.static]
hosts = []

[scheduler]
strategy = "balanced"
provider_priority = []
idle_timeout_s = 600
max_daily_budget = 100.0

[security]
api_key_enabled = true

[audit]
db_path = "~/.anyray/audit.db"

[dashboard]
host = "0.0.0.0"
port = 8080
"""

if __name__ == "__main__":
    main()
