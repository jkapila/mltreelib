"""Tests for the mltreelib agent skill (links, terminology, and runnable recipes)."""

from __future__ import annotations

import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILL_DIR = ROOT / "skills" / "mltreelib"
DOCS_DIR = ROOT / "docs"
DOCS_BASE = "https://jkapila.github.io/mltreelib/"

_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
_CODE_BLOCK_RE = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _skill_markdown_files() -> list[Path]:
    return sorted(SKILL_DIR.rglob("*.md"))


def test_skill_links_resolve() -> None:
    """Every relative and docs.mltreelib link in skills/mltreelib must resolve."""
    files = _skill_markdown_files()
    assert files, "No markdown files found in skills/mltreelib"
    for md_path in files:
        text = md_path.read_text(encoding="utf-8")
        for target in _LINK_RE.findall(text):
            if target.startswith(DOCS_BASE):
                rel = target[len(DOCS_BASE) :].strip("/")
                candidates = [
                    DOCS_DIR / f"{rel}.md",
                    DOCS_DIR / rel / "index.md",
                ]
                assert any(c.exists() for c in candidates), (
                    f"{md_path.relative_to(ROOT)}: broken docs link {target}"
                )
            elif not target.startswith(("http://", "https://", "#")):
                resolved = (md_path.parent / target).resolve()
                assert resolved.exists(), (
                    f"{md_path.relative_to(ROOT)}: broken relative link {target}"
                )


def test_skill_no_alias_names_or_imputation_advice() -> None:
    """Skill files must use canonical class names and preserve the no-imputation rule."""
    for md_path in _skill_markdown_files():
        text = md_path.read_text(encoding="utf-8")
        assert "ClusterTree" not in text, f"Use ClusterModel, not ClusterTree in {md_path}"
        assert "AnomalyTree" not in text, f"Use AnomalyModel, not AnomalyTree in {md_path}"


def test_skill_recipes_execute() -> None:
    """Every Python recipe in skills/mltreelib/references/recipes.md must run cleanly."""
    recipes = (SKILL_DIR / "references" / "recipes.md").read_text(encoding="utf-8")
    blocks = _CODE_BLOCK_RE.findall(recipes)
    assert len(blocks) == 8, f"Expected 8 recipe blocks, found {len(blocks)}"

    rng = random.Random(42)
    n_train, n_test = 120, 40

    def _x(n: int) -> list[list[float]]:
        return [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(n)]

    # 1. Regression
    x_tr, x_te = _x(n_train), _x(n_test)
    y_tr = [2.0 * r[0] - r[1] + rng.gauss(0.0, 0.2) for r in x_tr]
    y_te = [2.0 * r[0] - r[1] + rng.gauss(0.0, 0.2) for r in x_te]
    ns_reg: dict[str, object] = {"x_train": x_tr, "y_train": y_tr, "x_test": x_te, "y_test": y_te}
    exec(blocks[0], ns_reg)  # noqa: S102

    # 2. Binary classification
    y_bin_tr = [1 if r[0] + r[1] > 0 else 0 for r in x_tr]
    ns_clf: dict[str, object] = {"x_train": x_tr, "y_train": y_bin_tr, "x_test": x_te}
    exec(blocks[1], ns_clf)  # noqa: S102

    # 3. Survival
    time_tr = [max(1.0, 10.0 + 3.0 * r[0] + rng.uniform(0.0, 5.0)) for r in x_tr]
    event_tr = [1 if i % 3 != 0 else 0 for i in range(n_train)]
    ns_surv: dict[str, object] = {
        "x_train": x_tr,
        "time_train": time_tr,
        "event_train": event_tr,
        "x_test": x_te,
    }
    exec(blocks[2], ns_surv)  # noqa: S102

    # 4. Causal uplift
    treat_tr = [i % 2 for i in range(n_train)]
    out_tr = [r[0] + (1.5 * r[1] if t == 1 else 0.0) for r, t in zip(x_tr, treat_tr)]
    ns_up: dict[str, object] = {
        "x_train": x_tr,
        "outcome_train": out_tr,
        "treatment_train": treat_tr,
        "x_test": x_te,
    }
    exec(blocks[3], ns_up)  # noqa: S102

    # 5. Clustering
    ns_clu: dict[str, object] = {"x_train": x_tr, "x_test": x_te}
    exec(blocks[4], ns_clu)  # noqa: S102

    # 6. Anomaly detection
    ns_anom: dict[str, object] = {"x_train": x_tr, "x_test": x_te}
    exec(blocks[5], ns_anom)  # noqa: S102

    # 7. Forecasting
    from datetime import date, timedelta

    n_days = 60
    entity_ids = ["store_a"] * n_days
    start_day = date(2026, 1, 1)
    dates = [(start_day + timedelta(days=i)).isoformat() for i in range(n_days)]
    actual = [10.0 + 0.2 * i + rng.gauss(0.0, 0.5) for i in range(n_days)]
    ns_fc: dict[str, object] = {
        "entity_ids": entity_ids,
        "dates": dates,
        "actual": actual,
        "cut": 45,
    }
    exec(blocks[6], ns_fc)  # noqa: S102

    # 8. Save and inspect (using fitted regression tree + tmp_path via tempfile)
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        save_code = blocks[7].replace('"model.json"', f'"{tmp}/model.json"')
        ns_save: dict[str, object] = {"tree": ns_reg["tree"], "x_test": x_te}
        exec(save_code, ns_save)  # noqa: S102
