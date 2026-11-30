import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def _browser():
    explicit = os.environ.get("MLTREELIB_CHROMIUM")
    if explicit:
        path = Path(explicit)
        if not path.is_file() or not os.access(path, os.X_OK):
            raise AssertionError(f"MLTREELIB_CHROMIUM is not executable: {explicit}")
        return path
    for name in ("chromium", "chromium-browser", "google-chrome"):
        found = shutil.which(name)
        if found:
            return Path(found)
    playwright = Path.home() / ".cache" / "ms-playwright"
    for path in sorted(playwright.glob("chromium-*/chrome-linux*/chrome"), reverse=True):
        if path.is_file() and os.access(path, os.X_OK):
            return path
    cache = Path.home() / ".cache" / "puppeteer" / "chrome"
    for path in sorted(cache.glob("**/chrome")):
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def test_mermaid_zoom_browser_behaviour():
    chromium = _browser()
    if chromium is None or shutil.which("node") is None:
        pytest.skip("Chromium and Node are required for Mermaid zoom browser tests")
    environment = os.environ.copy()
    environment["MLTREELIB_CHROMIUM"] = str(chromium)
    try:
        result = subprocess.run(
            ["node", str(ROOT / "tests/browser/mermaid-zoom.test.cjs")],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            env=environment,
            timeout=45,
        )
    except subprocess.TimeoutExpired as error:
        pytest.fail(f"Mermaid browser test timed out after 45 seconds: {error}")
    if result.returncode == 77:
        pytest.skip(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr


def test_mermaid_zoom_assets_are_registered():
    config = (ROOT / "zensical.toml").read_text()
    assert '"assets/mermaid-zoom.js"' in config
    assert '"assets/mermaid-zoom.css"' in config


def test_existing_image_zoom_asset_is_unchanged():
    source = (ROOT / "docs/assets/zoom-init.js").read_text()
    assert "mediumZoom" in source
    assert '.md-content img, article img, main img' in source
    assert "mermaid-zoom" not in source
