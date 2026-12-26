"""Tree-based and component-based anomaly detection."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, overload

from mltreelib._core import ActiveAnomalyTree, ContextAnomalyTree
from mltreelib._core import DensityEstimationTree as _DET
from mltreelib._core import ExtendedIsolationTree as _EIF
from mltreelib._core import HalfSpaceTree as _HST
from mltreelib._core import RandomCutTree as _RCT
from mltreelib._model_inputs import (
    _extract_unsupervised_x,
    _numeric_cell,
    _numeric_rows,
    _refuse_categorical,
)
from mltreelib._unsupervised_snapshot import _UnsupervisedSnapshot
from mltreelib.components import ComponentModel
from mltreelib.report import ModelReport, build_report

__all__ = ["AnomalyModel", "AnomalyResult", "AnomalyTree"]


@dataclass
class AnomalyResult:
    """Fitted anomaly detection output."""

    scores: list[float]
    predictions: list[int]
    threshold: float | None
    report: ModelReport


class AnomalyModel(_UnsupervisedSnapshot):
    """Unified Tree and Component-Based Anomaly Detector.

    Wraps multiple tree-based and component reconstruction anomaly engines:
    - ``"eif"`` or ``"isolation"``: Extended Isolation Tree (oblique hyperplanes).
      Categorical columns: not currently implemented (``fit`` raises).
    - ``"det"`` or ``"density"``: Density Estimation Tree (piecewise constant density).
      Categorical columns: used as groups.
    - ``"hst"`` or ``"half_space"``: Streaming Half-Space Tree (mass-based scoring).
      Categorical columns: not currently implemented.
    - ``"rct"`` or ``"random_cut"``: Random Cut Tree (co-displacement scoring).
      Categorical columns: not currently implemented.
    - ``"active"``: Active Anomaly Tree with expert feedback adaptation.
      Categorical columns: not currently implemented.
    - ``"context"``: Variable-Order Context Anomaly Tree for discrete sequences.
      Categorical columns: integer symbol ids are used; text is not currently implemented.
    - ``"pca"``: Principal Component Analysis subspace reconstruction error.
      Categorical columns: not currently implemented.
    - ``"nmf"``: Non-negative Matrix Factorization additive reconstruction error.
      Categorical columns: not currently implemented.

    Parameters
    ----------
    kind : str, default="eif"
        Anomaly tree engine to use: ``"eif"``, ``"det"``, ``"hst"``, ``"rct"``, ``"active"``, or ``"context"``.
    max_depth : int, default=10
        Maximum tree depth.
    min_rows : int, default=20
        Minimum leaf samples.
    contamination : float, default=0.05
        Expected proportion of anomalies in the dataset (used to calibrate binary predictions).
        If the cutoff splits a group of equal scores, the entire group is labeled as inliers.
        PCA and NMF treat roundoff-sized training residuals as tied without
        raising the cutoff above observed training scores. Scores are unchanged.
    seed : int, default=42
        Random seed for stochastic engines (EIF, HST, RCT, Active).
    extension_level, subsample_size : int, optional
        EIF hyperplane order and training subsample size.
    min_samples_split : int, optional
        DET minimum samples per split. Defaults to twice ``min_rows``.
    alpha, min_density_gain : float
        DET density smoothing and minimum gain.
    window_size : int, default=250
        HST stream window size.
    initial_mass : float, default=0
        HST initial node mass.
    sample_size : int, default=256
        RCT sample size.
    eta, prior_weight : float
        Active anomaly learning rate and prior leaf weight.
    alphabet_size : int, default=256
        Context tree alphabet size.
    smoothing_discount : float, default=0.5
        Context tree discount for smoothing symbol probabilities.
    solver : str or None, default=None
        NMF solver: ``"hals"``, ``"als"``, or ``"mu"``.
        None uses ComponentModel's default. Other anomaly kinds reject a non-None solver.
    """

    _snapshot_format = "mltreelib.anomaly_tree"
    _snapshot_engines = ("eif", "isolation", "extended_isolation", "det", "density", "density_estimation", "hst", "half_space", "rct", "random_cut", "active", "aad", "context", "sequence", "pca", "nmf")

    def __init__(
        self,
        kind: str = "eif",
        max_depth: int | None = 10,
        min_rows: int = 20,
        contamination: float = 0.05,
        seed: int = 42,
        *,
        extension_level: int | None = None,
        subsample_size: int | None = None,
        min_samples_split: int | None = None,
        alpha: float = 0.0,
        min_density_gain: float = 0.0,
        window_size: int = 250,
        initial_mass: float = 0.0,
        sample_size: int = 256,
        eta: float = 0.1,
        prior_weight: float = 1.0,
        alphabet_size: int = 256,
        smoothing_discount: float = 0.5,
        n_components: int | None = None,
        solver: str | None = None,
    ):
        self.kind = kind.lower().strip()
        if solver is not None and self.kind != "nmf":
            raise ValueError("solver is only supported for kind='nmf'")
        self.max_depth = max_depth
        self.min_rows = min_rows
        self.contamination = contamination
        self.seed = seed
        self.params = {
            "extension_level": extension_level,
            "subsample_size": subsample_size,
            "min_samples_split": min_samples_split,
            "alpha": alpha,
            "min_density_gain": min_density_gain,
            "window_size": window_size,
            "initial_mass": initial_mass,
            "sample_size": sample_size,
            "eta": eta,
            "prior_weight": prior_weight,
            "alphabet_size": alphabet_size,
            "smoothing_discount": smoothing_discount,
            "n_components": n_components,
        }
        self._threshold: float | None = None
        self._threshold_strict: bool = False
        self._fitted = False
        self._inner: Any = None
        self._n_features: int | None = None
        self._feature_names: list[str] | None = None
        self._top_cases: list[dict[str, Any]] = []
        self._n_flagged: int = 0
        self._n_train: int = 0

        k = self.kind
        if k in ("eif", "isolation", "extended_isolation"):
            self._inner = _EIF(
                max_depth=self.max_depth,
                extension_level=extension_level,
                subsample_size=subsample_size,
                seed=self.seed,
            )
        elif k in ("det", "density", "density_estimation"):
            depth = self.max_depth or 8
            self._inner = _DET(
                max_depth=depth,
                min_samples_split=self.min_rows * 2
                if min_samples_split is None
                else min_samples_split,
                min_leaf_samples=self.min_rows,
                min_density_gain=min_density_gain,
                alpha=alpha,
            )
        elif k in ("hst", "half_space"):
            depth = self.max_depth or 6
            self._inner = _HST(
                max_depth=depth,
                window_size=window_size,
                initial_mass=initial_mass,
                seed=self.seed,
            )
        elif k in ("rct", "random_cut"):
            self._inner = _RCT(sample_size=sample_size, seed=self.seed)
        elif k in ("active", "aad"):
            depth = self.max_depth or 8
            self._inner = ActiveAnomalyTree(
                max_depth=depth, eta=eta, prior_weight=prior_weight, seed=self.seed
            )
        elif k in ("context", "sequence"):
            depth = self.max_depth or 5
            self._inner = ContextAnomalyTree(
                max_depth=depth,
                alphabet_size=alphabet_size,
                smoothing_discount=smoothing_discount,
            )
        elif k in ("pca", "nmf"):
            options = {"solver": solver} if solver is not None else {}
            self._component_model = ComponentModel(kind=k, n_components=n_components, seed=self.seed, **options)
            if k == "nmf":
                self.params["solver"] = self._component_model.solver
        else:
            valid = ["eif", "det", "hst", "rct", "active", "context", "pca", "nmf"]
            raise ValueError(
                f"Unknown anomaly kind '{self.kind}', expected one of {valid}"
            )

    def fit(
        self,
        x: Sequence[Sequence[Any]],
        col_names: Sequence[str] | None = None,
        dtypes: Sequence[str] | None = None,
    ) -> AnomalyModel:
        """Fit the anomaly model on training data.

        Accepts native Python lists. None and NaN cells stay missing. In context
        sequences, each missing symbol breaks the transition history.
        """
        x, col_names, dtypes = _extract_unsupervised_x(
            x, col_names=col_names, dtypes=dtypes
        )
        if len(x) == 0:
            raise ValueError("AnomalyTree requires at least one training row.")
        if self.kind not in ("det", "density", "density_estimation"):
            # Context sequences are symbols already, so only text is refused there.
            # The isolation forest reads any text as a level, numbers included.
            _refuse_categorical(
                f"kind='{self.kind}'",
                x,
                col_names,
                dtypes,
                any_text=self.kind in ("eif", "isolation", "extended_isolation"),
                declared=self.kind not in ("context", "sequence"),
            )
        self._n_features = len(x[0])
        self._feature_names = col_names
        k = self.kind
        if k in (
            "eif",
            "isolation",
            "extended_isolation",
            "det",
            "density",
            "density_estimation",
        ):
            cnames = list(col_names) if col_names is not None else None
            dts = list(dtypes) if dtypes is not None else None
            self._inner.fit(x, col_names=cnames, dtypes=dts)
        elif k in ("context", "sequence"):
            self._inner.fit([[None if _is_nan(value) else value for value in row] for row in x])
        elif k in ("pca", "nmf"):
            self._component_model.fit(x)
        else:
            # Float matrix algorithms (HST, RCT, Active)
            float_mat = _numeric_rows(x)
            self._inner.fit(float_mat)

        self._fitted = True
        self._threshold = None
        self._threshold_strict = False

        # Calibrate threshold on training data if contamination > 0
        self._n_train = len(x)
        self._top_cases = []
        self._n_flagged = 0
        if self.contamination > 0.0 and k not in ("context", "sequence"):
            scores = self.score_samples(x)
            sorted_scores = sorted(scores)
            # Find score cutoff strictly for the top contamination fraction
            n_anom = max(1, round(self.contamination * len(sorted_scores)))
            # Index of first anomaly from the tail
            idx = max(0, len(sorted_scores) - n_anom)
            self._threshold = sorted_scores[idx]
            # Deterministic tie behavior: if threshold ties with inliers below idx,
            # use strict inequality to prevent large inlier clumps from falsely becoming anomalies.
            self._threshold_strict = (
                idx > 0 and sorted_scores[idx] == sorted_scores[idx - 1]
            )
            if k in ("pca", "nmf"):
                noise_bound = 0.0  # per-feature roundoff: a huge column must not mask small ones
                for column in zip(*_numeric_rows(x)):
                    values = [v for v in column if v is not None]
                    if values:
                        # PCA centers columns; constant offsets do not define its residual scale.
                        magnitude = max(values) - min(values) if k == "pca" else max(map(abs, values))
                        noise_bound += (64.0 * math.ulp(magnitude)) * (64.0 * math.ulp(magnitude))  # multiply: ** raises OverflowError
                if math.isfinite(noise_bound) and sorted_scores[-1] <= noise_bound:
                    self._threshold = sorted_scores[-1]
                    self._threshold_strict = True
            self._compute_top_cases(x, scores)
        elif k not in ("context", "sequence"):
            scores = self.score_samples(x)
            self._compute_top_cases(x, scores)

        return self

    def _effective_threshold(self) -> tuple[float, bool]:
        """Return (cutoff, strict_gt) matching predict()."""
        if self._threshold is not None:
            return float(self._threshold), bool(getattr(self, "_threshold_strict", False))
        return 0.5, False

    def _compute_top_cases(
        self, rows: Sequence[Sequence[Any]], scores: list[float]
    ) -> None:
        n = len(scores)
        if n == 0:
            return
        d = len(rows[0]) if rows else 0
        names = self._feature_names or [f"x{j}" for j in range(d)]
        means: list[float] = []
        stds: list[float] = []
        has_numeric_col = [False] * d
        for j in range(d):
            vals: list[float] = []
            for i in range(n):
                v = rows[i][j]
                if (
                    v is not None
                    and not _is_nan(v)
                    and not isinstance(v, (str, bytes, bool))
                    and type(v).__name__ != "bool_"
                ):
                    try:
                        fv = float(v)
                        if math.isfinite(fv):
                            vals.append(fv)
                    except (TypeError, ValueError, OverflowError):
                        pass
            if vals:
                has_numeric_col[j] = True
                mu = sum(vals) / len(vals)
                var = sum((val - mu) ** 2 for val in vals) / len(vals)
                means.append(mu)
                stds.append(max(math.sqrt(var), 1e-12))
            else:
                means.append(0.0)
                stds.append(1.0)
        thr, strict = self._effective_threshold()
        if strict:
            self._n_flagged = sum(1 for s in scores if s > thr)
        else:
            self._n_flagged = sum(1 for s in scores if s >= thr)
        order = sorted(range(n), key=lambda i: (-scores[i], i))
        top_k = order[: min(10, n)]
        cases: list[dict[str, Any]] = []
        any_numeric = any(has_numeric_col)
        for rank, r_idx in enumerate(top_k, start=1):
            sc = scores[r_idx]
            pct = 100.0 * sum(1 for s in scores if s <= sc) / n
            devs: list[tuple[float, str]] = []
            for j in range(d):
                if not has_numeric_col[j]:
                    continue
                v = rows[r_idx][j]
                if (
                    v is not None
                    and not _is_nan(v)
                    and not isinstance(v, (str, bytes, bool))
                    and type(v).__name__ != "bool_"
                ):
                    try:
                        fv = float(v)
                        if math.isfinite(fv):
                            devs.append((abs(fv - means[j]) / stds[j], names[j]))
                    except (TypeError, ValueError, OverflowError):
                        pass
            devs.sort(reverse=True)
            std_devs = [f"{name}(|z|={z:.2f})" for z, name in devs[:2]]
            cases.append(
                {
                    "rank": rank,
                    "row_id": r_idx,
                    "score": sc,
                    "threshold": thr,
                    "percentile": pct,
                    "leading_features": [name for _, name in devs[:2]],
                    "standardized_deviations": std_devs,
                    "explanation_note": (
                        "marginal numeric |z|-scores (not engine attribution)"
                        if std_devs
                        else (
                            "unavailable for categorical/missing row"
                            if any_numeric
                            else "unavailable for categorical-only input"
                        )
                    ),
                }
            )
        self._top_cases = cases

    def _snapshot_config(self) -> dict[str, Any]:
        return {
            **self.params,
            "kind": self.kind,
            "max_depth": self.max_depth,
            "min_rows": self.min_rows,
            "contamination": self.contamination,
            "seed": self.seed,
        }

    def _snapshot_state(self) -> dict[str, Any]:
        return {
            "threshold": self._threshold,
            "strict": self._threshold_strict,
            "n_features": self._n_features,
            "feature_names": self._feature_names,
            "n_train": self._n_train,
            "n_flagged": self._n_flagged,
            "top_cases": getattr(self, "_top_cases", []),
        }

    def _restore_snapshot_state(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or "threshold" not in state or "strict" not in state:
            raise ValueError("Invalid anomaly threshold state.")
        threshold = state["threshold"]
        strict = state["strict"]
        n_features = state.get("n_features")
        if (
            type(strict) is not bool
            or (
                threshold is not None
                and (
                    type(threshold) not in (float, int)
                    or not math.isfinite(float(threshold))
                    or threshold < 0
                )
            )
            or (strict and threshold is None)
            or (n_features is not None and (type(n_features) is not int or n_features <= 0))
        ):
            raise ValueError("Invalid anomaly threshold state.")

        feature_names = state.get("feature_names")
        if feature_names is not None:
            if not isinstance(feature_names, list) or any(
                not isinstance(name, str) for name in feature_names
            ):
                raise ValueError("Invalid anomaly feature_names state.")
            if (
                n_features is not None
                and self.kind not in ("context", "sequence")
                and len(feature_names) != n_features
            ):
                raise ValueError("Anomaly feature_names length does not match n_features.")

        n_train = state.get("n_train", 0)
        n_flagged = state.get("n_flagged", 0)
        if (
            type(n_train) is not int
            or n_train < 0
            or type(n_flagged) is not int
            or n_flagged < 0
            or n_flagged > n_train
        ):
            raise ValueError("Invalid anomaly sample count state.")

        top_cases = state.get("top_cases", [])
        req_case_keys = {"rank", "row_id", "score", "threshold", "percentile"}
        if not isinstance(top_cases, list) or any(
            not isinstance(c, dict) or not req_case_keys.issubset(c)
            for c in top_cases
        ):
            raise ValueError("Invalid anomaly top_cases state.")

        self._threshold = threshold
        self._threshold_strict = strict
        self._n_features = n_features
        self._feature_names = feature_names
        self._n_train = n_train
        self._n_flagged = n_flagged
        self._top_cases = top_cases

    def to_json(self) -> str:
        """Return the fitted model as a versioned JSON string."""
        if not self._fitted:
            raise ValueError(f"{type(self).__name__} is not fitted yet.")
        if self.kind in ("pca", "nmf"):
            import json

            return json.dumps(
                {
                    "format": self._snapshot_format,
                    "format_version": 1,
                    "configuration": self._snapshot_config(),
                    "state": self._snapshot_state(),
                    "component_json": json.loads(self._component_model.to_json()),
                },
                allow_nan=False,
                indent=2,
                sort_keys=True,
            )
        return super().to_json()

    @classmethod
    def from_json(cls, data: str) -> AnomalyModel:
        """Restore a fitted model from a versioned JSON string."""
        import json

        snapshot, cfg, kind = cls._parse_snapshot_envelope(data)
        if kind in ("pca", "nmf"):
            comp_json = snapshot.get("component_json")
            if (
                not isinstance(comp_json, dict)
                or type(comp_json.get("format_version")) is not int
                or comp_json.get("format_version") != 1
            ):
                raise ValueError(f"Invalid {cls.__name__} snapshot.")
            try:
                model = cls(**cfg)
                model._component_model = ComponentModel.from_json(
                    json.dumps(comp_json, allow_nan=False)
                )
                if model._component_model.kind != kind:
                    raise ValueError(f"Invalid {cls.__name__} snapshot.")
                if kind == "nmf":
                    model.params["solver"] = model._component_model.solver
                model._restore_snapshot_state(snapshot["state"])
            except (KeyError, TypeError, OverflowError, AttributeError) as error:
                raise ValueError(f"Invalid {cls.__name__} snapshot.") from error
            model._fitted = True
            return model
        return super().from_json(data)

    def score_samples(self, x: Sequence[Sequence[Any]]) -> list[float]:
        """Compute continuous anomaly scores for data points.

        Higher scores indicate greater degree of anomalousness.
        """
        if not self._fitted:
            raise ValueError("AnomalyTree is not fitted yet.")
        x, _, _ = _extract_unsupervised_x(x, expected_cols=self._n_features)
        if not x:
            return []

        k = self.kind
        if k in ("eif", "isolation", "extended_isolation"):
            return self._inner.anomaly_score(x)
        elif k in ("det", "density", "density_estimation"):
            return self._inner.predict_anomaly_score(x)
        elif k in ("hst", "half_space"):
            float_mat = _numeric_rows(x)
            return self._inner.anomaly_score(float_mat)
        elif k in ("rct", "random_cut"):
            float_mat = _numeric_rows(x)
            return self._inner.codisp(float_mat)
        elif k in ("active", "aad"):
            float_mat = _numeric_rows(x)
            return self._inner.anomaly_score(float_mat)
        elif k in ("context", "sequence"):
            raise ValueError(
                "Use surprise_score(context, symbol) for ContextAnomalyTree"
            )
        elif k in ("pca", "nmf"):
            return self._component_model.score_samples(x)
        return []

    @overload
    def predict(
        self, x: Sequence[Sequence[Any]], *, kind: Literal["binary"] = "binary"
    ) -> list[int]: ...

    @overload
    def predict(
        self, x: Sequence[Sequence[Any]], *, kind: Literal["score", "path_length"]
    ) -> list[float]: ...

    @overload
    def predict(
        self, x: Sequence[Sequence[Any]], *, kind: str
    ) -> list[int] | list[float]: ...

    def predict(
        self, x: Sequence[Sequence[Any]], *, kind: str = "binary"
    ) -> list[int] | list[float]:
        """Predict binary labels, anomaly scores, or EIF path lengths.

        Context trees expose sequence predictions via ``surprise_score`` and
        ``conditional_prob``.
        """
        if not self._fitted:
            raise ValueError("AnomalyTree is not fitted yet.")
        x, _, _ = _extract_unsupervised_x(x, expected_cols=self._n_features)
        if not x:
            return []
        if self.kind in ("context", "sequence"):
            raise ValueError(
                "Use surprise_score(context, symbol) or conditional_prob(context, symbol) "
                "for ContextAnomalyTree"
            )
        valid = ["binary", "score"]
        if self.kind in ("eif", "isolation", "extended_isolation"):
            valid.append("path_length")
        if kind not in valid:
            raise ValueError(
                f"Unknown prediction kind {kind!r} for {self.kind} anomaly tree. Use one of {valid}."
            )
        if kind == "path_length":
            return self._inner.path_length(x)
        scores = self.score_samples(x)
        if kind == "score":
            return scores
        thr, strict = self._effective_threshold()
        if strict:
            return [1 if s > thr else 0 for s in scores]
        return [1 if s >= thr else 0 for s in scores]

    def predict_density(self, x: Sequence[Sequence[Any]]) -> list[float]:
        """Compute estimated probability density (only for density trees)."""
        if not self._fitted:
            raise ValueError("AnomalyTree is not fitted yet.")
        if not hasattr(self._inner, "predict_density"):
            raise ValueError(
                f"predict_density is not supported by {self.kind} anomaly tree"
            )
        rows, _, _ = _extract_unsupervised_x(x, expected_cols=self._n_features)
        return self._inner.predict_density(rows)

    def surprise_score(
        self, context: Sequence[int | float | None], symbol: float | None
    ) -> float | None:
        """Compute surprise in bits after the last gap. A missing symbol has no score."""
        if not hasattr(self._inner, "surprise_score"):
            raise ValueError(
                f"surprise_score is only supported by 'context' anomaly tree, got kind='{self.kind}'"
            )
        if not self._fitted:
            raise ValueError("AnomalyTree is not fitted yet.")
        if symbol is None or _is_nan(symbol):
            return None
        return self._inner.surprise_score(_observed_suffix(context), symbol)

    def conditional_prob(
        self, context: Sequence[int | float | None], symbol: float | None
    ) -> float | None:
        """Estimate a symbol's probability from the context after the last gap."""
        if not hasattr(self._inner, "conditional_prob"):
            raise ValueError(
                f"conditional_prob is only supported by 'context' anomaly tree, got kind='{self.kind}'"
            )
        if not self._fitted:
            raise ValueError("AnomalyTree is not fitted yet.")
        if symbol is None or _is_nan(symbol):
            return None
        return self._inner.conditional_prob(_observed_suffix(context), symbol)

    def update_feedback(
        self, point: Sequence[float | None], is_anomaly: bool, eta: float = 0.5
    ) -> AnomalyModel:
        """Update model weights based on expert feedback (for Active anomaly tree)."""
        if not hasattr(self._inner, "update_feedback"):
            raise ValueError(
                f"update_feedback is only supported by 'active' anomaly tree, got kind='{self.kind}'"
            )
        if not self._fitted:
            raise ValueError("AnomalyTree is not fitted yet.")
        pt = [_numeric_cell(v) for v in point]
        self._inner.update_feedback(pt, is_anomaly, eta)
        return self

    def feedback(
        self, point: Sequence[float | None], is_anomaly: bool, eta: float = 0.5
    ) -> AnomalyModel:
        """Alias for update_feedback."""
        return self.update_feedback(point, is_anomaly, eta)

    @property
    def threshold(self) -> float | None:
        """Contamination threshold score separating normal points from anomalies."""
        return self._threshold

    def config(self) -> dict[str, Any]:
        """Return effective configuration dictionary."""
        return self._snapshot_config()

    @property
    def report(self) -> ModelReport:
        """Return structured ModelReport."""
        if not self._fitted:
            raise ValueError(f"{type(self).__name__} is not fitted yet.")
        thr, strict = self._effective_threshold()
        is_context = self.kind in ("context", "sequence")
        is_component = self.kind in ("pca", "nmf") and hasattr(self, "_component_model")
        comp = ">" if strict else ">="
        diag_metrics: dict[str, float] = (
            {}
            if is_context
            else {
                "threshold": thr,
                "n_flagged": float(self._n_flagged),
                "flagged_rate": (self._n_flagged / self._n_train) if self._n_train > 0 else 0.0,
            }
        )
        structure: dict[str, Any] = {"contamination": f"{self.contamination:.4f}"}
        warnings: list[str] = []
        converged: bool | None = True
        nominal_complexity = self.min_rows
        if is_component:
            comp_rep = self._component_model.report.to_dict()
            comp_struct = comp_rep.get("learner", {}).get("structure", {})
            for k, v in comp_struct.items():
                structure[f"component_{k}"] = v
            comp_diag = comp_rep.get("diagnostics", {})
            if comp_diag.get("converged") is not None:
                converged = bool(comp_diag["converged"])
            warnings.extend(comp_diag.get("warnings", []))
            comp_nom = comp_rep.get("learner", {}).get("nominal_complexity")
            if isinstance(comp_nom, int):
                nominal_complexity = comp_nom
        if is_context:
            warnings.append(
                "Threshold calibration and tabular review queue are unavailable for 'context' sequence models."
            )
            queue_payload: dict[str, Any] = {
                "cases": [],
                "note": "context sequence engine does not score tabular rows; use surprise_score(context, symbol) or conditional_prob(context, symbol).",
            }
        else:
            cases = getattr(self, "_top_cases", [])
            any_explained = any(
                bool(c.get("standardized_deviations") or c.get("leading_features"))
                for c in cases
            )
            if not cases:
                q_note = None
            elif any_explained:
                q_note = "Standardized deviations rank marginal |x - mean| / std across numeric features, not engine attribution."
            else:
                q_note = "Marginal standardized deviations are unavailable for categorical-only or all-missing inputs."
            queue_payload = {"cases": cases, "note": q_note}

        return build_report(
            "Anomaly Detection Model",
            objective_name=(
                "Reconstruction Error Anomaly & Novelty Scoring"
                if is_component
                else "Unsupervised Anomaly & Novelty Scoring"
            ),
            objective_direction="minimize",
            objective_form=(
                "sequence surprise (bits)"
                if is_context
                else f"score(x) {comp} threshold ({'calibrated' if self._threshold is not None else 'default=0.5'})"
            ),
            learner_family="Anomaly Detection",
            learner_kind=f"Anomaly Model ({self.kind.upper()})",
            learner_representation=(
                f"{self.kind.upper()} reconstruction-error anomaly scoring"
                if is_component
                else "Hierarchical isolation / density estimation anomaly scoring"
            ),
            structure=structure,
            nominal_complexity=nominal_complexity,
            capabilities=["score_samples", "predict", "summary"],
            controller_kind="anomaly_model",
            config=self.config(),
            missing_policy="error_on_missing" if is_component else "allow_native",
            converged=converged,
            stop_reason=(
                "Component reconstruction & threshold calibration completed"
                if is_component
                else "Tree construction & threshold calibration completed"
            ),
            metrics=diag_metrics,
            warnings=warnings,
            anomaly_queue=queue_payload,
        )

    def summary(self, *, full: bool = False) -> str:
        """Return a readable summary (Objective + Diagnostics + Top-Cases Review Queue; pass full=True for Learner & Controller)."""
        if not self._fitted:
            raise ValueError(f"{type(self).__name__} is not fitted yet.")
        return self.report.to_text(full=full)

    def __repr__(self) -> str:
        solver = f", solver='{self.params['solver']}'" if self.kind == "nmf" else ""
        return f"{type(self).__name__}(kind='{self.kind}', max_depth={self.max_depth}, min_rows={self.min_rows}, contamination={self.contamination}{solver})"


class AnomalyTree(AnomalyModel):
    """Backward-compatible alias for AnomalyModel."""

    _snapshot_format = "mltreelib.anomaly_tree"


def _is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _observed_suffix(context: Sequence[int | float | None]) -> list[int | float]:
    observed = []
    for value in context:
        if value is None or _is_nan(value):
            observed.clear()
        else:
            observed.append(value)
    return observed
