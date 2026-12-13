"""Portable Windows launcher for LocalAISemanticSearchStudio.exe."""

from __future__ import annotations

import argparse
import os
import signal
import socket
import sys
import threading
import time
import webbrowser

import uvicorn

from app.config import get_data_dir, load_settings
from app.main import create_app


def find_available_port(preferred: int = 8420) -> int:
    for port in [preferred, *range(8421, 8450)]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _open_browser_when_ready(url: str) -> None:
    for _ in range(40):
        time.sleep(0.25)
        try:
            with socket.create_connection(("127.0.0.1", int(url.rsplit(":", 1)[1])), timeout=0.5):
                webbrowser.open(url)
                return
        except OSError:
            continue


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local AI Semantic Search Studio")
    parser.add_argument("--port", type=int, default=0, help="Local HTTP port (default: auto from 8420)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window")
    parser.add_argument("--check", action="store_true", help="Verify startup initialization and exit cleanly")
    args = parser.parse_args(argv)

    # Ensure data dir is initialized before server start
    data_dir = get_data_dir()
    settings = load_settings()

    if args.check:
        app = create_app()
        print(f"OK data_dir={data_dir} routes={len(app.routes)}")
        return 0

    port = args.port if args.port > 0 else find_available_port(settings.port)
    url = f"http://127.0.0.1:{port}"
    print("============================================================")
    print("  Local AI Semantic Search Studio v1.0.0")
    print(f"  Local URL : {url}")
    print(f"  Data Dir  : {data_dir}")
    print("  Privacy   : 100% Localhost-only (Zero telemetry)")
    print("  Press Ctrl+C to stop gracefully.")
    print("============================================================")

    app = create_app()
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)

    def _handle_sig(_signum: int, _frame: object) -> None:
        server.should_exit = True

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    if not args.no_browser and os.environ.get("LSSS_NO_BROWSER") != "1":
        threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()

    server.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
