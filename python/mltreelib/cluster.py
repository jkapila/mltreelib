"""Tree-based clustering."""

from __future__ import annotations

import math
import numbers
import random
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, overload

from mltreelib._core import HDBSCAN as _HDBSCAN
from mltreelib._core import CLTree as _CLTree
from mltreelib._core import PredictiveClusteringTree as _PCT
from mltreelib._core import UnsupervisedRandomForest as _URF
from mltreelib._core import adjusted_rand_index as _adjusted_rand_index
from mltreelib._core import cluster_silhouette as _cluster_silhouette
from mltreelib._model_inputs import (
    _extract_unsupervised_x,
    _numeric_rows,
    _refuse_categorical,
)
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
      Categorical columns: used as split groups; without ``y`` at least one numeric column is needed.
    - ``"cltree"`` or ``"density"``: CLTree (density-based spatial clustering tree with bounding boxes).
      Categorical columns: not currently implemented.
    - ``"hdbscan"`` or ``"hierarchical"``: HDBSCAN mutual reachability MST hierarchy.
      Categorical columns: not currently implemented.
    - ``"urf"`` or ``"proximity"``: Unsupervised Random Forest proximity-based clustering.
      Categorical columns: not currently implemented.
    - ``"pca"``: PCA component subspace clustering.

    Parameters
    ----------
    kind : str, default="pct"
        Clustering engine: ``"pct"``, ``"cltree"``, ``"hdbscan"``, or ``"urf"``.
    n_clusters : int, optional
        Target cluster count for URF (default 2). Other engines determine their
        own cluster count and warn if this parameter is supplied.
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
        if n_clusters is not None and k in (
            "pct", "predictive", "clus", "cltree", "density", "hdbscan", "hierarchical"
        ):
            warnings.warn(
                f"n_clusters is not used by kind={k!r}; only kind='urf' uses n_clusters.",
                UserWarning,
                stacklevel=2,
            )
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
        if self.kind not in ("pct", "predictive", "clus"):
            _refuse_categorical(f"kind='{self.kind}'", x, col_names, dtypes)
        elif y is None:
            # PCT splits on categories as groups. With no y it clusters on the
            # numeric columns, so it needs at least one of them.
            text = [any(isinstance(row[c], str) for row in x) for c in range(len(x[0]))]
            declared = [dtypes is not None and str(d).lower() in ("cat", "categorical") for d in dtypes or []]
            if all(t or (c < len(declared) and declared[c]) for c, t in enumerate(text)):
                _refuse_categorical(f"kind='{self.kind}' without y and with no numeric column", x, col_names, dtypes)
        self._n_features = len(x[0])
        self._feature_names = col_names
        k = self.kind
        if k in ("pct", "predictive", "clus"):
            cnames = list(col_names) if col_names is not None else None
            dts = list(dtypes) if dtypes is not None else None
            tnames = list(target_names) if target_names is not None else None
            y_mat = _numeric_rows(y) if y is not None else None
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
        self._cluster_warnings: list[str] = []
        self._compute_profiles(x, dtypes=dtypes)
        self._compute_validity_and_stability(
            x,
            y=y,
            col_names=col_names,
            dtypes=dtypes,
            target_names=target_names,
        )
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
        self._col_kinds = col_kinds

    def _compute_validity_and_stability(
        self,
        rows: Sequence[Sequence[Any]],
        *,
        y: Sequence[Sequence[float]] | None = None,
        col_names: Sequence[str] | None = None,
        dtypes: Sequence[str] | None = None,
        target_names: Sequence[str] | None = None,
    ) -> None:
        if getattr(self, "_skip_stability", False):
            return
        labels = self._labels or []
        n = len(rows)
        d = len(rows[0]) if rows else 0
        col_kinds = getattr(self, "_col_kinds", ["numeric"] * d)
        is_cat = [ck == "categorical" for ck in col_kinds]
        int_labels = [int(lab) if lab is not None else -1 for lab in labels]
        warnings = list(getattr(self, "_cluster_warnings", []))

        # Encode rows for Rust silhouette (categorical values mapped to deterministic codes)
        encoded_rows: list[list[float | None]] = [[None] * d for _ in range(n)]
        for j in range(d):
            if is_cat[j]:
                vocab: dict[str, float] = {}
                for i in range(n):
                    v = rows[i][j]
                    if not self._is_missing_cell(v):
                        key = str(v)
                        if key not in vocab:
                            vocab[key] = float(len(vocab))
                        encoded_rows[i][j] = vocab[key]
            else:
                for i in range(n):
                    v = rows[i][j]
                    if not self._is_missing_cell(v):
                        fv = float(v)
                        if math.isfinite(fv):
                            encoded_rows[i][j] = fv

        sil = _cluster_silhouette(encoded_rows, is_cat, int_labels)
        if sil is not None:
            self._cluster_metrics["silhouette"] = float(sil)
        else:
            warnings.append(
                "Cluster validity (silhouette) unavailable: fewer than 2 non-noise clusters with >=2 comparable observations."
            )

        # Subsample stability (mean Adjusted Rand Index over 3 deterministic 80% subsamples)
        non_noise_clusters = {lab for lab in int_labels if lab >= 0}
        if len(non_noise_clusters) < 2 or n < 10:
            warnings.append(
                "Cluster stability (ARI) unavailable: requires >=10 rows and >=2 non-noise clusters."
            )
        else:
            base_seed = self.seed if self.seed is not None else 42
            ari_scores: list[float] = []
            sub_failures: list[str] = []
            k_sub = max(5, round(0.8 * n))
            cfg = self.params
            for rep in range(3):
                rng = random.Random(base_seed + rep + 1)
                idxs = sorted(rng.sample(range(n), k_sub))
                sub_x = [rows[i] for i in idxs]
                sub_y = [y[i] for i in idxs] if y is not None else None
                try:
                    sub_model = type(self)(
                        kind=self.kind,
                        n_clusters=self.n_clusters
                        if self.kind in ("urf", "proximity", "forest")
                        else None,
                        max_depth=self.max_depth,
                        min_rows=self.min_rows,
                        metric=self.metric,
                        seed=base_seed + rep + 1,
                        **cfg,
                    )
                    sub_model._skip_stability = True
                    sub_model.fit(
                        sub_x,
                        y=sub_y,
                        col_names=col_names,
                        dtypes=dtypes,
                        target_names=target_names,
                    )
                    ref_sub = [int_labels[i] for i in idxs]
                    sub_lab = [int(l) if l is not None else -1 for l in (sub_model._labels or [])]
                    if len(sub_lab) == len(ref_sub):
                        ari_scores.append(_adjusted_rand_index(ref_sub, sub_lab))
                except (ValueError, RuntimeError) as exc:
                    sub_failures.append(str(exc))
            if ari_scores:
                self._cluster_metrics["stability_ari"] = sum(ari_scores) / len(ari_scores)
            elif sub_failures:
                warnings.append(
                    f"Cluster stability (ARI) unavailable: subsample refits failed ({sub_failures[0]})."
                )
            else:
                warnings.append(
                    "Cluster stability (ARI) unavailable: subsample refits did not produce comparable partitions."
                )

        self._cluster_warnings = warnings

    @classmethod
    def _construct_from_snapshot(cls, configuration: dict[str, Any]) -> ClusterModel:
        cfg = dict(configuration)
        n_clusters = cfg.pop("n_clusters", None)
        kind = cfg.get("kind", "pct")
        if isinstance(kind, str) and kind.lower().strip() in ("urf", "proximity", "forest"):
            return cls(**configuration)
        model = cls(**cfg, n_clusters=None)
        model.n_clusters = n_clusters
        return model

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
        return {
            "labels": self.labels_,
            "n_features": self._n_features,
            "feature_names": self._feature_names,
            "col_kinds": getattr(self, "_col_kinds", None),
            "cluster_profiles": getattr(self, "_cluster_profiles", []),
            "cluster_metrics": getattr(self, "_cluster_metrics", {}),
            "cluster_warnings": getattr(self, "_cluster_warnings", []),
        }

    def _restore_snapshot_state(self, state: dict[str, Any]) -> None:
        labels = state["labels"]
        n_clusters = self.n_clusters_
        if (
            not isinstance(labels, list)
            or len(labels) != self._inner._snapshot_rows
            or any(
                (
                    label is not None
                    and (type(label) is not int or (label != -1 and not 0 <= label < n_clusters))
                )
                for label in labels
            )
        ):
            raise ValueError("Invalid predictive clustering labels.")

        n_features = state.get("n_features")
        if n_features is not None and (type(n_features) is not int or n_features <= 0):
            raise ValueError("Invalid cluster n_features state.")

        feature_names = state.get("feature_names")
        if feature_names is not None:
            if not isinstance(feature_names, list) or any(
                not isinstance(name, str) for name in feature_names
            ):
                raise ValueError("Invalid cluster feature_names state.")
            if n_features is not None and len(feature_names) != n_features:
                raise ValueError("Cluster feature_names length does not match n_features.")

        col_kinds = state.get("col_kinds")
        if col_kinds is not None and (
            not isinstance(col_kinds, list)
            or any(k not in ("numeric", "categorical") for k in col_kinds)
            or (n_features is not None and len(col_kinds) != n_features)
        ):
            raise ValueError("Invalid cluster col_kinds state.")

        profiles = state.get("cluster_profiles", [])
        req_profile_keys = {
            "cluster_id",
            "size",
            "share",
            "features",
            "prototype",
            "spread",
            "missing_rate",
        }
        if not isinstance(profiles, list) or any(
            not isinstance(p, dict) or not req_profile_keys.issubset(p)
            for p in profiles
        ):
            raise ValueError("Invalid cluster_profiles state.")

        metrics = state.get("cluster_metrics", {})
        if not isinstance(metrics, dict) or any(
            not isinstance(k, str)
            or type(v) not in (int, float)
            or not math.isfinite(float(v))
            for k, v in metrics.items()
        ):
            raise ValueError("Invalid cluster_metrics state.")

        warnings = state.get("cluster_warnings", [])
        if not isinstance(warnings, list) or any(not isinstance(w, str) for w in warnings):
            raise ValueError("Invalid cluster_warnings state.")

        self._labels = labels
        self._n_features = n_features
        self._feature_names = feature_names
        if col_kinds is not None:
            self._col_kinds = col_kinds
        self._cluster_profiles = profiles
        self._cluster_metrics = {k: float(v) for k, v in metrics.items()}
        self._cluster_warnings = warnings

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
        warnings = list(getattr(self, "_cluster_warnings", []))
        structure: dict[str, Any] = {
            "n_clusters": n_clusters,
            "noise_rate": f"{metrics.get('noise_rate', 0.0):.4f}",
            "size_balance": f"{metrics.get('size_balance', 0.0):.4f}",
        }
        if "silhouette" in metrics:
            structure["silhouette"] = f"{metrics['silhouette']:.4f}"
        if "stability_ari" in metrics:
            structure["stability_ari"] = f"{metrics['stability_ari']:.4f}"
        return build_report(
            "Clustering Model",
            objective_name="Unsupervised Tree Partitioning & Density Clustering",
            objective_direction="minimize",
            objective_form="min sum_{c} Var(X_c)",
            learner_family="Clustering",
            learner_kind=f"Clustering Model ({self.kind.upper()})",
            learner_representation="Hierarchical / Divisive tree cluster partitioning",
            structure=structure,
            nominal_complexity=n_clusters,
            capabilities=["predict", "rules", "summary"],
            controller_kind="cluster_model",
            config=self.config(),
            missing_policy="allow_native",
            converged=True,
            stop_reason="Clustering converged / partitioning completed",
            metrics=metrics,
            warnings=warnings,
            cluster_profiles=getattr(self, "_cluster_profiles", []),
        )

    def summary(self, *, full: bool = False) -> str:
        """Return a readable summary (Objective + Diagnostics + Cluster Profiles; pass full=True for Learner & Controller)."""
        if not self._fitted:
            raise ValueError(f"{type(self).__name__} is not fitted yet.")
        return self.report.to_text(full=full)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(kind='{self.kind}', n_clusters={self.n_clusters}, max_depth={self.max_depth}, min_rows={self.min_rows})"


class ClusterTree(ClusterModel):
    """Backward-compatible alias for ClusterModel."""

    _snapshot_format = "mltreelib.cluster_tree"
