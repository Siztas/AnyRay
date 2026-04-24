"""Prometheus and Grafana lifecycle management for Ray metrics integration.

Downloads, configures, and launches Prometheus and Grafana alongside Ray
so that time-series charts appear in the Ray Dashboard.
"""

from __future__ import annotations

import io
import logging
import os
import platform
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger(__name__)

_BIN_DIR = Path.home() / ".anyray" / "bin"

_PROM_VERSION = "2.54.1"
_GRAFANA_VERSION = "11.4.0"

_PROM_WIN_URL = f"https://github.com/prometheus/prometheus/releases/download/v{_PROM_VERSION}/prometheus-{_PROM_VERSION}.windows-amd64.zip"
_GRAFANA_WIN_URL = f"https://dl.grafana.com/oss/release/grafana-{_GRAFANA_VERSION}.windows-amd64.zip"


def _ray_session_metrics() -> Path | None:
    """Locate Ray session metrics directory."""
    temp = Path(os.environ.get("TEMP", os.environ.get("TMP", "/tmp")))
    session = temp / "ray" / "session_latest" / "metrics"
    if session.exists():
        return session
    return None


def _download_and_extract(url: str, dest_name: str) -> Path:
    """Download a zip and extract to _BIN_DIR / dest_name."""
    dest = _BIN_DIR / dest_name
    if dest.exists():
        log.info(f"{dest_name} already exists at {dest}")
        return dest

    _BIN_DIR.mkdir(parents=True, exist_ok=True)
    log.info(f"Downloading {dest_name} from {url}")
    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        resp = client.get(url)
        resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        members = zf.namelist()
        top_dir = members[0].split("/")[0] if members else ""
        zf.extractall(_BIN_DIR)

    extracted = _BIN_DIR / top_dir
    if extracted.exists() and extracted != dest:
        if dest.exists():
            shutil.rmtree(dest)
        extracted.rename(dest)

    log.info(f"{dest_name} installed to {dest}")
    return dest


def ensure_prometheus() -> Path:
    return _download_and_extract(_PROM_WIN_URL, "prometheus")


def ensure_grafana() -> Path:
    return _download_and_extract(_GRAFANA_WIN_URL, "grafana")


def start_prometheus() -> subprocess.Popen[bytes] | None:
    """Start Prometheus with Ray-generated config."""
    metrics = _ray_session_metrics()
    if not metrics:
        log.warning("Ray session metrics not found, skipping Prometheus")
        return None

    prom_dir = ensure_prometheus()
    prom_exe = prom_dir / "prometheus.exe"
    if not prom_exe.exists():
        log.error(f"prometheus.exe not found at {prom_exe}")
        return None

    config = metrics / "prometheus" / "prometheus.yml"
    if not config.exists():
        log.error(f"Prometheus config not found at {config}")
        return None

    log.info(f"Starting Prometheus (config={config})")
    proc = subprocess.Popen(
        [str(prom_exe), f"--config.file={config}", "--web.listen-address=:9090",
         f"--storage.tsdb.path={prom_dir / 'data'}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0,
    )
    log.info(f"Prometheus started (PID={proc.pid}, http://localhost:9090)")
    return proc


def start_grafana() -> subprocess.Popen[bytes] | None:
    """Start Grafana with Ray-generated config."""
    metrics = _ray_session_metrics()
    if not metrics:
        log.warning("Ray session metrics not found, skipping Grafana")
        return None

    grafana_dir = ensure_grafana()
    grafana_exe = grafana_dir / "bin" / "grafana-server.exe"
    if not grafana_exe.exists():
        grafana_exe = grafana_dir / "bin" / "grafana.exe"
    if not grafana_exe.exists():
        log.error(f"grafana-server.exe not found in {grafana_dir / 'bin'}")
        return None

    config = metrics / "grafana" / "grafana.ini"
    if not config.exists():
        log.error(f"Grafana config not found at {config}")
        return None

    log.info(f"Starting Grafana (config={config})")
    proc = subprocess.Popen(
        [str(grafana_exe), "server", f"--config={config}", f"--homepath={grafana_dir}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd=str(grafana_dir),
        creationflags=subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0,
    )
    log.info(f"Grafana started (PID={proc.pid}, http://localhost:3000)")
    return proc


def set_ray_env_vars() -> None:
    """Set environment variables so Ray Dashboard embeds Grafana."""
    os.environ.setdefault("RAY_PROMETHEUS_HOST", "http://localhost:9090")
    os.environ.setdefault("RAY_GRAFANA_HOST", "http://localhost:3000")
    os.environ.setdefault("RAY_GRAFANA_IFRAME_HOST", "http://localhost:3000")


def start_all() -> dict[str, subprocess.Popen[bytes] | None]:
    """Download (if needed), configure env vars, and start both services."""
    set_ray_env_vars()
    return {
        "prometheus": start_prometheus(),
        "grafana": start_grafana(),
    }


def stop_all(procs: dict[str, subprocess.Popen[bytes] | None]) -> None:
    for name, proc in procs.items():
        if proc and proc.poll() is None:
            log.info(f"Stopping {name} (PID={proc.pid})")
            proc.terminate()
            proc.wait(timeout=10)
