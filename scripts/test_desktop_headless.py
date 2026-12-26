"""Headless smoke test of the desktop app's search/ask flows.

Run: python scripts/test_desktop_headless.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import desktop_app as app_module  # noqa: E402


def pump(app: app_module.PipelineDesktopApp, predicate, timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.update()
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("Timed out waiting for UI update")


def main() -> int:
    app = app_module.PipelineDesktopApp()
    app.withdraw()

    app.search_entry.insert(0, "revenue")
    app._do_search()
    pump(app, lambda: bool(app.search_tree.get_children()))
    print("Search rows:", len(app.search_tree.get_children()))
    print("Top source:", app.search_tree.item("0", "values")[1])

    app.question_entry.insert(0, "What is the home office equipment stipend?")
    app._do_ask()
    pump(app, lambda: bool(app.answer_text.get("1.0", "end").strip()))
    print("Answer:", app.answer_text.get("1.0", "end").strip().replace("\n", " ")[:160])

    app._do_stats()
    pump(app, lambda: bool(app.stats_tree.get_children()))
    print("Stats rows:", len(app.stats_tree.get_children()))

    app.destroy()
    print("PASS: desktop UI search/ask/stats")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
