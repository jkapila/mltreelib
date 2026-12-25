"""Checks on generated API reference pages under docs/reference/api/."""

from __future__ import annotations

import importlib.util
import inspect
import re
from pathlib import Path

import mltreelib
from mltreelib import AnomalyModel, ClusterModel

API_DIR = Path(__file__).resolve().parent.parent / "docs" / "reference" / "api"
ALIASES = ("ClusterTree", "AnomalyTree")


def test_generated_api_pages_use_umbrella_names_never_aliases():
    pages = sorted(API_DIR.glob("*.md"))
    assert pages, f"no API markdown pages found under {API_DIR}"
    for page in pages:
        text = page.read_text(encoding="utf-8")
        for alias in ALIASES:
            assert not re.search(rf"\b{alias}\b", text), (
                f"{page.name} must not mention alias {alias}"
            )


def test_generated_cluster_and_anomaly_defaults_match_constructors():
    cluster_cfg = ClusterModel().config()
    cluster_doc = (API_DIR / "cluster.md").read_text(encoding="utf-8")
    assert f"min_rows: 'int' = {cluster_cfg['min_rows']}" in cluster_doc

    anomaly_cfg = AnomalyModel().config()
    anomaly_doc = (API_DIR / "anomaly.md").read_text(encoding="utf-8")
    assert f"max_depth: 'int | None' = {anomaly_cfg['max_depth']}" in anomaly_doc
    assert f"min_rows: 'int' = {anomaly_cfg['min_rows']}" in anomaly_doc


def test_every_public_model_class_has_a_run_snippet():
    root = API_DIR.parents[2]
    spec = importlib.util.spec_from_file_location("run_snippets", root / "scripts/docs/run_snippets.py")
    run_snippets = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_snippets)
    code = "\n".join(
        block["code"]
        for page in run_snippets.default_pages()
        for block in run_snippets.parse(page.read_text(encoding="utf-8").split("\n"))
        if block["run"]
    )
    public = [getattr(mltreelib, name) for name in mltreelib.__all__]
    # A model fits or scans. Transformers (encoders, scalers, IndexMapper) do not count.
    models = [
        c.__name__
        for c in public
        if inspect.isclass(c)
        and (hasattr(c, "fit") or hasattr(c, "scan"))
        and (not hasattr(c, "transform") or c.__name__.endswith("Model"))
        and c.__name__ not in ALIASES
    ]
    assert {"ModelTree", "ComponentModel", "GritBot"} <= set(models)
    missing = [n for n in models if not re.search(rf"\b{n}(\.\w+)?\(", code)]
    assert not missing, f"add a <!-- run --> snippet that constructs: {missing}"
