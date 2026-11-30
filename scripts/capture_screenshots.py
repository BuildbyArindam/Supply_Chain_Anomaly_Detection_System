"""Capture the dashboard screenshots used in the README (Day 29).

Needs a running dashboard that already has data, for example the demo stack::

    DEMO_MODE=true python -m src.main api          # terminal 1
    API_URL=http://127.0.0.1:8000 python -m src.main dashboard   # terminal 2
    python scripts/capture_screenshots.py          # terminal 3

and a browser for Playwright: ``pip install playwright && playwright install chromium``, or point
``CHROMIUM_PATH`` at an installed Chrome / Chromium.

Writes ``overview.png``, ``warehouse.png``, ``alerts.png`` and ``model-health.png`` into
``docs/images/`` (or ``--out``). Exit codes: 0 all captured, 1 a page failed, 2 bad usage.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_ROOT / "docs" / "images"
VIEWPORT = {"width": 1440, "height": 900}

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_USAGE = 2

#: file name -> (route, element that proves the page has real data, extra wait in ms, full page?)
PAGES: dict[str, tuple[str, str, int, bool]] = {
    "overview.png": ("/", "#ov-feed-table tbody tr", 1500, False),
    "warehouse.png": ("/warehouse", ".js-plotly-plot .main-svg", 3500, True),
    "alerts.png": ("/alerts", ".ag-row", 1500, False),
    "model-health.png": ("/model-health", ".js-plotly-plot .main-svg", 3000, True),
}


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="capture_screenshots.py", description="Screenshot the dashboard pages for the README."
    )
    parser.add_argument("--url", default="http://127.0.0.1:8050", help="dashboard base URL")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds to wait per page")
    parser.add_argument(
        "--theme-css",
        type=Path,
        help="local copy of bootswatch 5.3.6 darkly/bootstrap.min.css, served in place of the "
        "jsDelivr CDN when the machine cannot reach it (without it the pages render unstyled)",
    )
    return parser


def capture(
    base_url: str, out_dir: Path, timeout_s: float, browser: Any, theme_css: Path | None = None
) -> list[str]:
    """Screenshot every page; return the names of the pages that failed."""
    failed: list[str] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    context = browser.new_context(viewport=VIEWPORT, device_scale_factor=1)
    if theme_css is not None:
        css = theme_css.read_bytes()
        context.route(
            "**/bootswatch@*/dist/darkly/bootstrap.min.css",
            lambda route: route.fulfill(status=200, content_type="text/css", body=css),
        )
    for name, (route, ready, settle_ms, full_page) in PAGES.items():
        page = context.new_page()
        try:
            page.goto(base_url.rstrip("/") + route, wait_until="networkidle")
            page.wait_for_selector(ready, timeout=timeout_s * 1000)
            page.wait_for_timeout(settle_ms)  # let the first live refresh and the charts settle
            page.screenshot(path=str(out_dir / name), full_page=full_page)
            print(f"captured {route:<14} -> {out_dir / name}")
        except Exception as error:  # noqa: BLE001 - report every failing page, not just the first
            failed.append(name)
            print(f"FAILED   {route:<14} {str(error).splitlines()[0]}", file=sys.stderr)
        finally:
            page.close()
    context.close()
    return failed


def main(argv: Sequence[str] | None = None) -> int:
    """Run the capture and return a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Playwright is not installed: pip install playwright", file=sys.stderr)
        return EXIT_USAGE
    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None)
        except Exception as error:  # noqa: BLE001 - no browser build available
            print(f"No browser available: {str(error).splitlines()[0]}", file=sys.stderr)
            return EXIT_USAGE
        try:
            failed = capture(args.url, args.out, args.timeout, browser, args.theme_css)
        finally:
            browser.close()
    return EXIT_FAILURE if failed else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
