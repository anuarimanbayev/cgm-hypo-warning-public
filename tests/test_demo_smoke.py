"""Browser smoke check of the demo page (v2.0/public-demo, D5): it loads from ``file://``, the
label is visible, and moving the scrubber moves the cursor.

Playwright is not a project dependency. Install it into a scratch folder, outside the venv,
and put that folder on the path for this test only:

    uv pip install --python .venv/bin/python --target /tmp/pw playwright==1.49.1
    PYTHONPATH=/tmp/pw .venv/bin/python -m playwright install chromium
    PYTHONPATH=/tmp/pw .venv/bin/python -m pytest tests/test_demo_smoke.py

Chromium needs the system libraries libnss3, libnspr4 and libasound2t64 (apt, sudo). The test
skips under plain ``pytest`` when Playwright (or its browser) is absent.
"""

from __future__ import annotations

import pytest

from tests import demo_fixture as fx
from tests.test_demo_page import LABEL, _build

sync_api = pytest.importorskip("playwright.sync_api")


def test_page_loads_and_the_scrubber_moves(tmp_path) -> None:
    page_path, _, _ = _build(tmp_path)
    try:
        pw = sync_api.sync_playwright().start()
        browser = pw.chromium.launch()
    except Exception as err:  # browser binary not installed
        pytest.skip(f"no Playwright browser: {err}")
    try:
        page = browser.new_page(viewport={"width": 390, "height": 844})  # a phone
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(page_path.as_uri())
        assert page.get_by_text(LABEL).first.is_visible()
        before = page.locator("#now-time").inner_text()
        page.locator("#scrub").fill("300")
        page.locator("#scrub").dispatch_event("input")
        after = page.locator("#now-time").inner_text()
        assert before != after
        assert page.locator("#chart path.glucose").count() >= 1
        page.locator("#reveal").check()
        assert page.locator("#chart .future").count() >= 1
        assert not errors, errors
    finally:
        browser.close()
        pw.stop()
    assert fx.PATIENT  # fixture patient is simulated
