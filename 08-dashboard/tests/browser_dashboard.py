"""Browser check: copied pages load and live data is requested from the dashboard origin."""

from __future__ import annotations

import sys

from playwright.sync_api import sync_playwright


ORIGIN = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18081"


def main() -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page.goto(f"{ORIGIN}/dashboard", wait_until="networkidle")
        page.get_by_role("heading", name="Inference health").wait_for()
        page.get_by_role("link", name="Recent requests").click()
        page.wait_for_url(f"{ORIGIN}/dashboard/requests")
        page.get_by_role("heading", name="Recent requests").wait_for()
        page.get_by_role("link", name="Inside the model").click()
        page.wait_for_url(f"{ORIGIN}/dashboard/model")
        page.get_by_role("heading", name="Inside the model").wait_for()
        page.get_by_role("link", name="Scorecard").click()
        page.wait_for_url(f"{ORIGIN}/dashboard/scorecard")
        page.get_by_role("heading", name="Scorecard").wait_for()
        page.get_by_role("link", name="Raw metrics").click()
        page.wait_for_url(f"{ORIGIN}/dashboard/metrics")
        body = page.inner_text("body")
        if "inference_" not in body:
            raise SystemExit(f"metrics page missing counters: {body[:200]}")
        browser.close()
    print("BROWSER_OK")


if __name__ == "__main__":
    main()
