from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_existing_image_zoom_asset_is_unchanged():
    source = (ROOT / "docs/assets/zoom-init.js").read_text()
    assert "mediumZoom" in source
    assert '.md-content img, article img, main img' in source
    assert "mermaid-zoom" not in source
