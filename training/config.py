"""Reads pipeline.toml and local.toml, and opens the way to a labeler."""

import contextlib
import os
import socket
import subprocess
import time
import tomllib

from common import ROOT

SHARED = tomllib.loads((ROOT / "pipeline.toml").read_text())
_local = ROOT / "local.toml"
LOCAL = tomllib.loads(_local.read_text()) if _local.exists() else {}


@contextlib.contextmanager
def endpoint(name: str):
    """The address and the headers of a labeler. Closes the tunnel it opened."""
    place = LOCAL.get("endpoints", {}).get(name)
    if not place:
        raise SystemExit(f"local.toml has no [endpoints.{name}]. See local.example.toml.")
    headers = {}
    if key := place.get("key"):
        headers["Authorization"] = f"Bearer {os.environ[key['env']]}"
    if "machine" not in place:
        yield place["url"].rstrip("/"), headers
        return
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    ssh = LOCAL["machines"][place["machine"]]["ssh"]
    tunnel = subprocess.Popen(["ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
                               "-L", f"127.0.0.1:{port}:127.0.0.1:{place['port']}", ssh])
    try:
        for _ in range(100):
            if tunnel.poll() is not None:
                raise SystemExit(f"ssh to {place['machine']} failed")
            with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), 1):
                break
            time.sleep(0.1)
        yield f"http://127.0.0.1:{port}", headers
    finally:
        tunnel.terminate()
        tunnel.wait()
