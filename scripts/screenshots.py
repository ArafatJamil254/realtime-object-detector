"""Take the README screenshots with a headless browser.

This is a dev-only helper, not part of the app. It starts the Flask
app, opens the home page, uploads the dog photo, opens the live page,
and saves three screenshots under docs/screenshots/.

Run from the project root:  python scripts/screenshots.py
Needs playwright installed in .venv (pip install playwright).
"""

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
SHOTS = BASE / "docs" / "screenshots"
SHOTS.mkdir(parents=True, exist_ok=True)

PORT = 5001
URL = f"http://127.0.0.1:{PORT}"


def wait_for_server(timeout=60):
    for _ in range(timeout * 2):
        try:
            urllib.request.urlopen(URL, timeout=2)
            return True
        except Exception:
            time.sleep(0.5)
    return False


def main():
    server = subprocess.Popen(
        [sys.executable, "app/main.py"],
        cwd=BASE,
        env={"PORT": str(PORT), "PATH": __import__("os").environ["PATH"]},
    )
    try:
        if not wait_for_server():
            print("server did not start")
            return 1

        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 800})

            page.goto(URL)
            page.wait_for_timeout(500)
            page.screenshot(path=str(SHOTS / "home.png"))

            # upload the dog photo and wait for the result page
            page.set_input_files('input[type="file"]',
                                 str(BASE / "data" / "sample" / "dog.jpg"))
            page.click('button[type="submit"]')
            page.wait_for_selector(".annotated", timeout=120000)
            page.wait_for_timeout(500)
            page.screenshot(path=str(SHOTS / "result.png"))

            page.goto(URL + "/live")
            page.wait_for_timeout(500)
            page.screenshot(path=str(SHOTS / "live.png"))

            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=10)

    for name in ("home.png", "result.png", "live.png"):
        path = SHOTS / name
        print(f"{name}: {path.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
