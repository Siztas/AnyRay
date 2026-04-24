"""WebSocket-based SSH terminal for AnyRay Dashboard.

Provides a browser-accessible terminal (xterm.js <-> WebSocket <-> asyncssh)
for connecting to managed GPU nodes.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

log = logging.getLogger(__name__)


async def terminal_websocket(ws: WebSocket, node_id: str, anyray: Any) -> None:
    """Handle a WebSocket connection for SSH terminal access to a node."""
    await ws.accept()

    nodes = anyray.node_provider.get_all_nodes()
    handle = nodes.get(node_id)
    if handle is None:
        await ws.send_text("\r\n\x1b[31mError: Node not found\x1b[0m\r\n")
        await ws.close()
        return

    host = handle.external_ip or handle.internal_ip
    port = handle.ssh_port or 22
    user = handle.tags.get("ssh_user", "root")
    password = handle.tags.get("ssh_password", "")

    if not host:
        await ws.send_text("\r\n\x1b[31mError: No IP address available\x1b[0m\r\n")
        await ws.close()
        return

    await ws.send_text(f"\x1b[33mConnecting to {user}@{host}:{port}...\x1b[0m\r\n")

    try:
        import asyncssh
    except ImportError:
        await ws.send_text("\r\n\x1b[31mError: asyncssh not installed\x1b[0m\r\n")
        await ws.close()
        return

    conn: asyncssh.SSHClientConnection | None = None
    try:
        conn = await asyncssh.connect(
            host, port=port,
            username=user, password=password,
            known_hosts=None,
            config=[],
            connect_timeout=15,
        )

        process = await conn.create_process(
            term_type="xterm-256color",
            term_size=(120, 40),
            encoding="utf-8",
        )

        await ws.send_text("\x1b[32mConnected.\x1b[0m\r\n")

        async def _read_stdout() -> None:
            assert process.stdout is not None
            try:
                async for data in process.stdout:
                    await ws.send_text(data)
            except (asyncssh.DisconnectError, WebSocketDisconnect, asyncssh.BreakReceived):
                pass
            except Exception:
                pass

        async def _read_stderr() -> None:
            assert process.stderr is not None
            try:
                async for data in process.stderr:
                    await ws.send_text(data)
            except Exception:
                pass

        stdout_task = asyncio.create_task(_read_stdout())
        stderr_task = asyncio.create_task(_read_stderr())

        try:
            while True:
                data = await ws.receive_text()
                assert process.stdin is not None
                process.stdin.write(data)
        except WebSocketDisconnect:
            pass
        finally:
            stdout_task.cancel()
            stderr_task.cancel()
            process.close()

    except asyncssh.DisconnectError as e:
        await ws.send_text(f"\r\n\x1b[31mSSH disconnected: {e}\x1b[0m\r\n")
    except asyncssh.PermissionDenied:
        await ws.send_text("\r\n\x1b[31mSSH permission denied (wrong password?)\x1b[0m\r\n")
    except OSError as e:
        await ws.send_text(f"\r\n\x1b[31mConnection failed: {e}\x1b[0m\r\n")
    except Exception as e:
        log.warning(f"Terminal session error for {node_id}: {e}", exc_info=True)
        await ws.send_text(f"\r\n\x1b[31mSession error: {e}\x1b[0m\r\n")
    finally:
        if conn:
            conn.close()
        log.info(f"Terminal session closed for node {node_id}")
