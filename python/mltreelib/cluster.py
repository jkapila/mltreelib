"""Tree-based clustering."""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, overload

from mltreelib._core import HDBSCAN as _HDBSCAN
from mltreelib._core import CLTree as _CLTree
from mltreelib._core import PredictiveClusteringTree as _PCT
from mltreelib._core import UnsupervisedRandomForest as _URF
from mltreelib._model_inputs import _extract_unsupervised_x, _numeric_rows
from mltreelib._unsupervised_snapshot import _UnsupervisedSnapshot
from mltreelib.report import ModelReport, build_report

__all__ = ["ClusterModel", "ClusterResult", "ClusterTree"]


@dataclass
class ClusterResult:
    """Fitted clustering output."""

    labels: list[int | None]
    n_clusters: int
    cluster_profiles: list[dict[str, Any]] | None
    report: ModelReport


class ClusterModel(_UnsupervisedSnapshot):
    """Unified Tree-Based Clustering Model.

    Wraps divisive and density-based tree clustering engines under a consistent API:
    - ``"pct"`` or ``"predictive"``: Predictive Clustering Trees (unsupervised or multi-target supervised, rules).
    - ``"cltree"`` or ``"density"``: CLTree (density-based spatial clustering tree with bounding boxes).
    - ``"hdbscan"`` or ``"hierarchical"``: HDBSCAN mutual reachability MST hierarchy.
    - ``"urf"`` or ``"proximity"``: Unsupervised Random Forest proximity-based clustering.
    - ``"pca"``: PCA component subspace clustering.

    Parameters
    ----------
    kind : str, default="pct"
        Clustering engine: ``"pct"``, ``"cltree"``, ``"hdbscan"``, or ``"urf"``.
    n_clusters : int, optional
        Target cluster count (required for URF, auto-detected in HDBSCAN / CLTree).
    max_depth : int, default=6
        Maximum tree depth for divisive clustering trees.
    min_rows : int, default=20
        Minimum leaf samples / cluster size.
    metric : str, default="euclidean"
        Distance metric (for HDBSCAN: ``"euclidean"``, ``"manhattan"``, ``"chebyshev"``).
    seed : int, default=42
        Random seed for stochastic clustering algorithms (URF).
    min_samples_split : int, optional
        PCT minimum samples per split. Defaults to twice ``min_rows``.
    min_variance_reduction : float, default=1e-4
        PCT minimum reduction in target variance.
    target_weights : sequence of float, optional
        Per-target weights for PCT.
    min_density : float, default=0.6
        CLTree minimum cluster density.
    min_samples : int, optional
        HDBSCAN neighbor count for core distances. Defaults to ``min_rows``.
    cluster_selection_epsilon : float, default=0
        HDBSCAN distance threshold for merging clusters.
    max_cluster_size : int, optional
        HDBSCAN upper limit on cluster size.
    cluster_selection_method : str, default="eom"
        HDBSCAN cluster selection method, ``"eom"`` or ``"leaf"``.
    allow_single_cluster : bool, default=False
        Allow HDBSCAN to select a single cluster.
    n_trees : int, default=50
        Number of trees in the URF proximity forest.
    max_features : int, optional
        Number of URF features to consider per split.
    linkage : str, default="average"
        URF linkage method, ``"average"``, ``"single"``, or ``"complete"``.
    """

    _snapshot_format = "mltreelib.cluster_tree"
    _snapshot_engines = ("pct", "predictive", "clus", "cltree", "density", "hdbscan", "hierarchical", "urf", "proximity", "forest")

    def __init__(
        self,
        kind: str = "pct",
        n_clusters: int | None = None,
        max_depth: int = 6,
        min_rows: int = 20,
        metric: str = "euclidean",
        seed: int = 42,
        *,
        min_samples_split: int | None = None,
        min_variance_reduction: float = 1e-4,
        target_weights: Sequence[float] | None = None,
        min_density: float = 0.6,
        min_samples: int | None = None,
        cluster_selection_epsilon: float = 0.0,
        max_cluster_size: int | None = None,
        cluster_selection_method: str = "eom",
        allow_single_cluster: bool = False,
        n_trees: int = 50,
        max_features: int | None = None,
        linkage: str = "average",
    ):
        self.kind = kind.lower().strip()
        self.n_clusters = n_clusters
        self.max_depth = max_depth
        self.min_rows = min_rows
        self.metric = metric
        self.seed = seed
        self.params = {
            "min_samples_split": min_samples_split,
            "min_variance_reduction": min_variance_reduction,
            "target_weights": target_weights,
            "min_density": min_density,
            "min_samples": min_samples,
            "cluster_selection_epsilon": cluster_selection_epsilon,
            "max_cluster_size": max_cluster_size,
            "cluster_selection_method": cluster_selection_method,
            "allow_single_cluster": allow_single_cluster,
            "n_trees": n_trees,
            "max_features": max_features,
            "linkage": linkage,
        }
        self._fitted = False
        self._inner: Any = None
        self._labels: list[int | None] | None = None
        self._n_features: int | None = None
        self._feature_names: list[str] | None = None
        self._cluster_profiles: list[dict[str, Any]] = []
        self._cluster_metrics: dict[str, float] = {}

        k = self.kind
        if k in ("pct", "predictive", "clus"):
            self._inner = _PCT(
                max_depth=self.max_depth,
                min_samples_split=self.min_rows * 2
                if min_samples_split is None
                else min_samples_split,
                min_samples_leaf=self.min_rows,
                min_variance_reduction=min_variance_reduction,
                target_weights=target_weights,
            )
        elif k in ("cltree", "density"):
            self._inner = _CLTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_rows,
                min_density=min_density,
            )
        elif k in ("hdbscan", "hierarchical"):
            self._inner = _HDBSCAN(
                min_cluster_size=self.min_rows,
                min_samples=self.min_rows if min_samples is None else min_samples,
                cluster_selection_epsilon=cluster_selection_epsilon,
                max_cluster_size=max_cluster_size,
                metric=self.metric,
                cluster_selection_method=cluster_selection_method,
                allow_single_cluster=allow_single_cluster,
            )
        elif k in ("urf", "proximity", "forest"):
            self._inner = _URF(
                n_trees=n_trees,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_rows,
                max_features=max_features,
                linkage=linkage,
                seed=self.seed,
            )
        else:
            valid = ["pct", "cltree", "hdbscan", "urf"]
            raise ValueError(
                f"Unknown cluster tree kind '{self.kind}', expected one of {valid}"
            )

    def fit(
        self,
        x: Sequence[Sequence[Any]],
        y: Sequence[Sequence[float]] | None = None,
        col_names: Sequence[str] | None = None,
        dtypes: Sequence[str] | None = None,
        target_names: Sequence[str] | None = None,
    ) -> ClusterModel:
        """Fit on x, with optional PCT targets y.

        None and NaN cells stay missing. CLTree and URF route them to the left
        during split search and prediction. HDBSCAN uses jointly observed
        coordinates and treats rows with too few comparable neighbors as noise.
        """
        x, col_names, dtypes = _extract_unsupervised_x(
            x, col_names=col_names, dtypes=dtypes
        )
        if len(x) == 0:
            raise ValueError("ClusterTree requires at least one training row.")
        self._n_features = len(x[0])
        self._feature_names = col_names
        k = self.kind
        if k in ("pct", "predictive", "clus"):
            cnames = list(col_names) if col_names is not None else None
            dts = list(dtypes) if dtypes is not None else None
            tnames = list(target_names) if target_names is not None else None
            y_mat = [list(r) for r in y] if y is not None else None
            self._inner.fit(
                x, y=y_mat, col_names=cnames, dtypes=dts, target_names=tnames
            )
            self._labels = self._inner.predict_cluster(x)
        elif k in ("cltree", "density"):
            float_mat = _numeric_rows(x)
            cnames = list(col_names) if col_names is not None else None
            self._inner.fit(float_mat, col_names=cnames)
            self._labels = self._inner.predict_cluster(float_mat)
        elif k in ("hdbscan", "hierarchical"):
            float_mat = _numeric_rows(x)
            self._inner.fit(float_mat)
            self._labels = self._inner.labels
        elif k in ("urf", "proximity", "forest"):
            float_mat = _numeric_rows(x)
            n_c = self.n_clusters if self.n_clusters is not None else 2
            self._inner.fit(float_mat, n_clusters=n_c)
            self._labels = self._inner.labels

        self._fitted = True
        self._compute_profiles(x, dtypes=dtypes)
        return self

    @staticmethod
    def _is_missing_cell(v: Any) -> bool:
        if v is None:
            return True
        if isinstance(v, bool):
            return False
        if isinstance(v, numbers.Real):
            return not math.isfinite(float(v))
        return type(v).__name__ in ("NAType", "NaTType")

    def _compute_profiles(
        self,
        rows: Sequence[Sequence[Any]],
        dtypes: Sequence[str] | None = None,
    ) -> None:
        labels = self._labels or []
        n = len(rows)
        d = len(rows[0]) if rows else 0
        names = self._feature_names or [f"x{j}" for j in range(d)]

        # Determine feature kinds across the full training table so every cluster
        # represents a column consistently.
        col_kinds: list[str] = []
        for j in range(d):
            dt = dtypes[j].lower() if dtypes is not None and j < len(dtypes) else None
            if dt in ("categorical", "cat", "level"):
                col_kinds.append("categorical")
                continue
            if dt in ("float", "numeric", "integer", "int"):
                col_kinds.append("numeric")
                continue
            is_cat = False
            for row in rows:
                v = row[j]
                if self._is_missing_cell(v):
                    continue
                if isinstance(v, (str, bytes, bool)) or type(v).__name__ == "bool_":
                    is_cat = True
                    break
                try:
                    float(v)
                except (TypeError, ValueError):
                    is_cat = True
                    break
            col_kinds.append("categorical" if is_cat else "numeric")

        clusters: dict[int, list[int]] = {}
        n_noise = 0
        for i, lab in enumerate(labels):
            if lab is None or lab < 0:
                n_noise += 1
            else:
                clusters.setdefault(int(lab), []).append(i)
        profiles: list[dict[str, Any]] = []
        sizes: list[int] = []
        for cid in sorted(clusters):
            idxs = clusters[cid]
            sz = len(idxs)
            sizes.append(sz)
            proto: list[float | str | None] = []
            spread: list[float | None] = []
            miss_rates: list[float] = []
            cat_counts_list: list[dict[str, int] | None] = []
            for j in range(d):
                kind_j = col_kinds[j]
                n_miss = 0
                if kind_j == "categorical":
                    counts: dict[str, int] = {}
                    for i in idxs:
                        v = rows[i][j]
                        if self._is_missing_cell(v):
                            n_miss += 1
                        else:
                            key = str(v)
                            counts[key] = counts.get(key, 0) + 1
                    miss_rates.append(n_miss / sz if sz > 0 else 0.0)
                    if counts:
                        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                        proto.append(ordered[0][0])
                        spread.append(None)
                        cat_counts_list.append(dict(ordered))
                    else:
                        proto.append(None)
                        spread.append(None)
                        cat_counts_list.append({})
                else:
                    vals: list[float] = []
                    for i in idxs:
                        v = rows[i][j]
                        if self._is_missing_cell(v):
                            n_miss += 1
                        else:
                            fv = float(v)
                            if math.isfinite(fv):
                                vals.append(fv)
                            else:
                                n_miss += 1
                    miss_rates.append(n_miss / sz if sz > 0 else 0.0)
                    cat_counts_list.append(None)
                    if vals:
                        mu = sum(vals) / len(vals)
                        var = sum((v - mu) ** 2 for v in vals) / len(vals)
                        proto.append(mu)
                        spread.append(math.sqrt(var))
                    else:
                        proto.append(None)
                        spread.append(None)
            profiles.append(
                {
                    "cluster_id": cid,
                    "size": sz,
                    "share": sz / n if n > 0 else 0.0,
                    "features": names,
                    "feature_kinds": col_kinds,
                    "prototype": proto,
                    "spread": spread,
                    "category_counts": cat_counts_list,
                    "missing_rate": miss_rates,
                }
            )
        self._cluster_profiles = profiles
        noise_rate = (n_noise / n) if n > 0 else 0.0
        size_balance = (min(sizes) / max(sizes)) if sizes and max(sizes) > 0 else 0.0
        self._cluster_metrics = {
            "n_clusters": float(self.n_clusters_),
            "noise_rate": noise_rate,
            "size_balance": size_balance,
        }

    def _snapshot_config(self) -> dict[str, Any]:
        return {
            **self.params,
            "kind": self.kind,
            "n_clusters": self.n_clusters,
            "max_depth": self.max_depth,
            "min_rows": self.min_rows,
            "metric": self.metric,
            "seed": self.seed,
        }

    def _snapshot_state(self) -> dict[str, Any]:
        return {"labels": self.labels_}

    def _restore_snapshot_state(self, state: dict[str, Any]) -> None:
        labels = state["labels"]
        n_clusters = self.n_clusters_
        if (
            not isinstance(labels, list)
            or len(labels) != self._inner._snapshot_rows
            or any(
                (label is not None and (type(label) is not int or not 0 <= label < n_clusters))
                for label in labels
            )
        ):
            raise ValueError("Invalid predictive clustering labels.")
        self._labels = labels

    @overload
    def predict(
        self, x: Sequence[Sequence[Any]], *, kind: Literal["cluster"] = "cluster"
    ) -> list[int | None]: ...

    @overload
    def predict(
        self, x: Sequence[Sequence[Any]], *, kind: Literal["distances"]
    ) -> list[list[float]]: ...

    @overload
    def predict(
        self, x: Sequence[Sequence[Any]], *, kind: str
    ) -> list[int | None] | list[list[float]]: ...

    def predict(
        self, x: Sequence[Sequence[Any]], *, kind: str = "cluster"
    ) -> list[int | None] | list[list[float]]:
        """Predict cluster labels or URF distances from each query to each training row."""
        if not self._fitted:
            raise ValueError("ClusterTree is not fitted yet.")
        x, _, _ = _extract_unsupervised_x(x, expected_cols=self._n_features)
        if not x:
            return []

        k = self.kind
        valid = (
            ["cluster", "distances"]
            if k in ("urf", "proximity", "forest")
            else ["cluster"]
        )
        if kind not in valid:
            raise ValueError(
                f"Unknown prediction kind {kind!r} for {self.kind} cluster tree. Use one of {valid}."
            )
        if k in ("pct", "predictive", "clus"):
            return self._inner.predict_cluster(x)
        elif k in ("cltree", "density"):
            float_mat = _numeric_rows(x)
            return self._inner.predict_cluster(float_mat)
        elif k in ("hdbscan", "hierarchical"):
            float_mat = _numeric_rows(x)
            return self._inner.predict(float_mat)
        elif k in ("urf", "proximity", "forest"):
            float_mat = _numeric_rows(x)
            if kind == "distances":
                return self._inner.distances(float_mat)
            return self._inner.predict(float_mat)
        return []

    @property
    def labels_(self) -> list[int | None]:
        """Cluster labels for each training sample (-1 / None = noise)."""
        if not self._fitted:
            raise ValueError("ClusterTree is not fitted yet.")
        return self._labels or []

    @property
    def n_clusters_(self) -> int:
        """Discovered or configured number of clusters."""
        if hasattr(self._inner, "n_clusters"):
            return self._inner.n_clusters
        if self._labels:
            valid = {c for c in self._labels if c is not None and c >= 0}
            return len(valid)
        return self.n_clusters or 0

    def rules(self) -> list[dict[str, Any]]:
        """Extract interpretable cluster rule descriptions (PCT / CLTree)."""
        if hasattr(self._inner, "cluster_rules"):
            raw = self._inner.cluster_rules()
            return [
                {"cluster_id": r[0], "rule": r[1], "prototype": r[2], "size": r[3]}
                for r in raw
            ]
        if hasattr(self._inner, "cluster_bounding_boxes"):
            raw = self._inner.cluster_bounding_boxes()
            return [
                {
                    "cluster_id": r[0],
                    "bounding_box": r[1],
                    "size": r[2],
                    "density": r[3],
                }
                for r in raw
            ]
        profiles = getattr(self, "_cluster_profiles", [])
        if profiles:
            return [
                {
                    "cluster_id": p["cluster_id"],
                    "size": p["size"],
                    "note": f"{self.kind} uses distance/density partitioning; no axis-aligned rules.",
                }
                for p in profiles
            ]
        return [
            {
                "cluster_id": None,
                "size": 0,
                "note": f"{self.kind} discovered 0 non-noise clusters; no rules available.",
            }
        ]

    def fit_predict(
        self,
        x: Sequence[Sequence[Any]],
        y: Sequence[Sequence[float]] | None = None,
        col_names: Sequence[str] | None = None,
        dtypes: Sequence[str] | None = None,
        target_names: Sequence[str] | None = None,
    ) -> list[int | None]:
        """Fit model and return cluster assignments."""
        self.fit(
            x,
            y=y,
            col_names=col_names,
            dtypes=dtypes,
            target_names=target_names,
        )
        return self.predict(x)

    def config(self) -> dict[str, Any]:
        """Return effective configuration dictionary."""
        return self._snapshot_config()

    @property
    def report(self) -> ModelReport:
        """Return the structured ModelReport."""
        if not self._fitted:
            raise ValueError(f"{type(self).__name__} is not fitted yet.")
        n_clusters = self.n_clusters_
        metrics = getattr(self, "_cluster_metrics", {}) or {"n_clusters": float(n_clusters)}
        return build_report(
            "Clustering Model",
            objective_name="Unsupervised Tree Partitioning & Density Clustering",
            objective_direction="minimize",
            objective_form="min sum_{c} Var(X_c)",
            learner_family="Clustering",
            learner_kind=f"Clustering Model ({self.kind.upper()})",
            learner_representation="Hierarchical / Divisive tree cluster partitioning",
            structure={
                "n_clusters": n_clusters,
                "noise_rate": f"{metrics.get('noise_rate', 0.0):.4f}",
                "size_balance": f"{metrics.get('size_balance', 0.0):.4f}",
            },
            nominal_complexity=n_clusters,
            capabilities=["predict", "rules", "summary"],
            controller_kind="cluster_model",
            config=self.config(),
            converged=True,
            stop_reason="Clustering converged / partitioning completed",
            metrics=metrics,
        )

    def summary(self, *, full: bool = False) -> str:
        """Return a readable summary (Objective + Diagnostics + Cluster Profiles; pass full=True for Learner & Controller)."""
        if not self._fitted:
            raise ValueError(f"{type(self).__name__} is not fitted yet.")
        lines = [self.report.to_text(full=full), "", "Cluster Profiles:"]
        profiles = getattr(self, "_cluster_profiles", [])
        if not profiles:
            lines.append("  (no non-noise clusters discovered)")
        else:
            lines.append(f"  {'Cluster':<8} {'Size':>6} {'Share':>8}  Prototype (mean +/- std or mode)")
            for p in profiles:
                parts = []
                cat_counts = p.get("category_counts") or [None] * len(p["features"])
                miss_rates = p.get("missing_rate") or [0.0] * len(p["features"])
                for fname, mu, sd, ccounts, miss in zip(
                    p["features"][:4],
                    p["prototype"][:4],
                    p["spread"][:4],
                    cat_counts[:4],
                    miss_rates[:4],
                ):
                    if mu is None:
                        parts.append(f"{fname}=NA")
                    elif isinstance(mu, str):
                        n_obs = sum(ccounts.values()) if isinstance(ccounts, dict) else p["size"]
                        cnt = ccounts.get(mu, 0) if isinstance(ccounts, dict) else p["size"]
                        part = f"{fname}={mu} ({cnt}/{n_obs})"
                        if miss > 0.0:
                            part += f" [miss={miss:.0%}]"
                        parts.append(part)
                    else:
                        part = f"{fname}={mu:.3f}+/-{(sd or 0.0):.3f}"
                        if miss > 0.0:
                            part += f" [miss={miss:.0%}]"
                        parts.append(part)
                lines.append(
                    f"  {p['cluster_id']:<8} {p['size']:>6} {p['share']:>7.1%}  " + ", ".join(parts)
                )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(kind='{self.kind}', n_clusters={self.n_clusters}, max_depth={self.max_depth}, min_rows={self.min_rows})"


class ClusterTree(ClusterModel):
    """Backward-compatible alias for ClusterModel."""

    _snapshot_format = "mltreelib.cluster_tree"
