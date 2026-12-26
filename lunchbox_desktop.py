"""Open Lunchbox AI in a desktop-style window.

Starts the Streamlit server if needed, then opens Edge/Chrome in app mode so it
looks and behaves like a native desktop application (no browser tabs/address bar).

Run: python lunchbox_desktop.py
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "lunchbox" / "app.py"
PORT = 8501
URL = f"http://localhost:{PORT}"


def port_open(host: str = "127.0.0.1", port: int = PORT) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def ensure_server() -> None:
    if port_open():
        return
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", str(APP),
            "--server.port", str(PORT),
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=ROOT,
        creationflags=flags,
    )
    for _ in range(60):
        if port_open():
            return
        time.sleep(0.5)
    raise RuntimeError(f"Streamlit did not start on port {PORT}")


def find_browser() -> str | None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    return next((path for path in candidates if Path(path).exists()), None)


def main() -> int:
    ensure_server()
    browser = find_browser()
    if browser is None:
        import webbrowser

        webbrowser.open(URL)
    else:
        subprocess.Popen(
            [browser, f"--app={URL}", "--window-size=1280,860", "--window-position=80,60"]
        )
    print(f"Lunchbox AI desktop window opened at {URL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
