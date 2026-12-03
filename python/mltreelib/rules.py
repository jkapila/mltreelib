"""Rule extraction, pruning, and decision list modeling."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from mltreelib._core import ModelTree as _CoreModelTree
from mltreelib._core import RuleSet as _CoreRuleSet
from mltreelib._core import rules_oner as _rules_oner
from mltreelib._core import rules_zeror as _rules_zeror
from mltreelib._model_inputs import _numeric_rows
from mltreelib._tables import to_rows
from mltreelib.report import ModelReport, build_report

__all__ = ["RuleModel", "RuleResult"]

_BASELINES = ("zeror", "oner")


@dataclass
class RuleResult:
    """Fitted rule-set inference outputs."""

    rules: list[str]
    predictions: list[float]
    default_prediction: float
    default_confidence: float | None
    report: ModelReport


class RuleModel:
    """Unified Rule-Set Extraction and Pruning Model.

    Extracts, simplifies, and prunes transparent modular IF-THEN rules from decision trees
    using Quinlan's pessimistic error bound.

    Parameters
    ----------
    kind : str, default="c50"
        Rule mining family: ``"c50"``, ``"c45"``, or ``"tree"`` (rules from a tree), or
        the baselines ``"zeror"`` (majority class or mean, one rule) and ``"oner"``.
    max_depth : int, default=6
        Maximum tree depth for the underlying decision tree.
    min_rows : int, default=20
        Minimum leaf samples per rule.
    prune : bool, default=True
        Whether to greedily prune rule preconditions using pessimistic error bounds.
    simplify : {"none", "pessimistic"}, optional
        Overrides ``prune``: ``"none"`` keeps one rule per leaf (rules reproduce the
        tree's predictions); ``"pessimistic"`` drops preconditions.
    cf : float, default=0.25
        Quinlan's confidence factor CF for pessimistic pruning (default 0.25).
    task : {"auto", "classification", "regression"}, default="auto"
        Used by ``"zeror"`` and ``"oner"``. ``"auto"`` means classification when every
        target is an integer and there are at most 10 distinct values, else regression.
    min_bucket : int, default=6
        ``"oner"``: minimum count of the majority class in a numeric bucket (Holte's 6).
        Regression buckets hold at least ``max(min_bucket, n // 10)`` rows (an extension).
    categorical : list of int or str, optional
        ``"oner"``: columns (index or name) treated by value, one rule per value.

    Notes
    -----
    ``"oner"`` picks the single feature with the best training accuracy (regression:
    lowest squared error); ties go to the first feature. Missing values form their own
    bucket and are never imputed. ``"zeror"`` and ``"oner"`` cannot be saved yet.
    """

    _snapshot_format = "mltreelib.rule_model"

    def __init__(
        self,
        kind: str = "c50",
        *,
        max_depth: int = 6,
        min_rows: int = 20,
        prune: bool = True,
        cf: float = 0.25,
        simplify: str | None = None,
        task: str = "auto",
        min_bucket: int = 6,
        categorical: Sequence[int | str] | None = None,
    ) -> None:
        if simplify is not None:
            if simplify not in ("none", "pessimistic"):
                raise ValueError("simplify must be 'none' or 'pessimistic'.")
            prune = simplify == "pessimistic"
        self.kind = kind.lower().strip()
        self.max_depth = max_depth
        self.min_rows = min_rows
        self.prune = prune
        self.cf = cf
        if task not in ("auto", "classification", "regression"):
            raise ValueError("task must be 'auto', 'classification' or 'regression'.")
        self.task = task
        self.min_bucket = min_bucket
        self.categorical = list(categorical) if categorical is not None else None
        self.chosen_feature_: int | None = None
        self._regression = True

        self._fitted = False
        self._ruleset: _CoreRuleSet | None = None
        self._tree: _CoreModelTree | None = None
        self._n_samples = 0
        self._n_features = 0

    def fit(
        self,
        x: Sequence[Sequence[Any]] | _CoreModelTree,
        y: Sequence[float] | None = None,
        col_names: Sequence[str] | None = None,
    ) -> RuleModel:
        """Fit rule set on training data (X, y) or extract rules from an existing tree."""
        if self.kind in _BASELINES:
            return self._fit_baseline(x, y, col_names)
        if hasattr(x, "extract_rules"):
            self._tree = x
            self._ruleset = x.extract_rules(prune=self.prune, cf=self.cf)
            self._fitted = True
            return self

        if y is None:
            raise ValueError("RuleModel.fit requires target values y when X is a feature matrix.")

        x_dense = _numeric_rows(x)
        self._n_samples = len(x_dense)
        if self._n_samples == 0:
            raise ValueError("RuleModel requires at least one training row.")
        self._n_features = len(x_dense[0])

        tree = _CoreModelTree(
            max_depth=self.max_depth,
            min_rows=self.min_rows,
        )
        tree.fit(x_dense, [float(v) for v in y])
        self._tree = tree
        self._ruleset = tree.extract_rules(
            x_dense,
            [float(v) for v in y],
            prune=self.prune,
            cf=self.cf,
        )
        self._fitted = True
        return self

    def _fit_baseline(self, x: Any, y: Sequence[float] | None, col_names: Sequence[str] | None) -> RuleModel:
        if y is None:
            raise ValueError("RuleModel.fit requires target values y when X is a feature matrix.")
        dense = _numeric_rows(x)
        yv = [float(v) for v in y]
        if not dense or len(dense) != len(yv):
            raise ValueError("RuleModel needs at least one row and as many targets as rows.")
        self._n_samples, self._n_features = len(dense), len(dense[0])
        names = list(col_names) if col_names is not None else to_rows(x)[1]
        names = names or [f"x{j}" for j in range(self._n_features)]
        if self.task == "auto":
            self._regression = not (len(set(yv)) <= 10 and all(v == int(v) for v in yv))
        else:
            self._regression = self.task == "regression"
        if self.kind == "zeror":
            self._ruleset = _rules_zeror(yv, self._regression, names)
        else:
            cat = set(self.categorical or [])
            flags = [j in cat or names[j] in cat for j in range(self._n_features)]
            self._ruleset, self.chosen_feature_ = _rules_oner(
                dense, yv, names, flags, self.min_bucket, self._regression
            )
        self._tree = None
        self._fitted = True
        return self

    def predict(self, x: Sequence[Sequence[Any]]) -> list[float]:
        """Predict target using the extracted rule set."""
        if not self._fitted or self._ruleset is None:
            raise ValueError(f"{type(self).__name__} is not fitted yet.")
        dense = _numeric_rows(x)
        return self._ruleset.predict(dense)

    def rule_metrics(self, x: Any, y: Sequence[float]) -> dict[str, Any]:
        """Coverage, precision, rule length and the ZeroR floor of the rules on ``(x, y)``.

        Precision is the hit rate of a rule's prediction on the rows it covers
        (regression: their mean outcome). ``floor`` is the default prediction
        scored the same way. Pass held-out data to score out of sample.
        """
        if not self._fitted or self._ruleset is None:
            raise ValueError(f"{type(self).__name__} is not fitted yet.")
        regression = self._regression if self.kind in _BASELINES else True
        task = "regression" if regression else "class"
        return self._ruleset.metrics(_numeric_rows(x), [float(v) for v in y], task)

    @property
    def rules_(self) -> list[str]:
        """Extracted IF-THEN rules."""
        if not self._fitted or self._ruleset is None:
            raise ValueError(f"{type(self).__name__} is not fitted yet.")
        return [str(r).strip() for r in self._ruleset.rules]

    @property
    def default_prediction_(self) -> float:
        """Fallback prediction when no rule fires."""
        if not self._fitted or self._ruleset is None:
            raise ValueError(f"{type(self).__name__} is not fitted yet.")
        return self._ruleset.default_prediction

    @property
    def default_confidence_(self) -> float | None:
        """Share of training rows in the default class; ``None`` for regression or without data."""
        if not self._fitted or self._ruleset is None:
            raise ValueError(f"{type(self).__name__} is not fitted yet.")
        return self._ruleset.default_confidence

    @property
    def report(self) -> ModelReport:
        """Return the structured ModelReport."""
        if not self._fitted or self._ruleset is None:
            raise ValueError(f"{type(self).__name__} is not fitted yet.")
        n_rules = len(self._ruleset)
        return build_report(
            "Rule Set Model",
            objective_name=(
                "Baseline rule: majority class or mean (ZeroR), best single feature (OneR)"
                if self.kind in _BASELINES
                else "Quinlan C4.5/C5.0 Rule Extraction and Pessimistic Pruning"
            ),
            objective_direction="minimize",
            objective_form=(
                "min training error of one rule per bucket"
                if self.kind in _BASELINES
                else "min pessimistic_error_bound(e, n, z(CF))"
            ),
            learner_family="Rule Induction",
            learner_kind=f"Rule Set ({self.kind.upper()})",
            learner_representation="Conjunctive IF-THEN propositional rules with default fallback",
            structure={
                "rule_count": n_rules,
                "default_prediction": f"{self.default_prediction_:.4f}",
                "default_confidence": (
                    "n/a"
                    if self.default_confidence_ is None
                    else f"{self.default_confidence_ * 100.0:.1f}%"
                ),
            },
            nominal_complexity=n_rules,
            capabilities=["predict", "rules"],
            controller_kind="rule_model",
            config=self.config(),
            converged=True,
            stop_reason="Rule extraction and greedy pruning completed",
            metrics={"rule_count": float(n_rules)},
        )

    def config(self) -> dict[str, Any]:
        """Return effective configuration dictionary."""
        return {
            "kind": self.kind,
            "max_depth": self.max_depth,
            "min_rows": self.min_rows,
            "prune": self.prune,
            "cf": self.cf,
            "simplify": "pessimistic" if self.prune else "none",
            "task": self.task,
            "min_bucket": self.min_bucket,
            "categorical": self.categorical,
        }

    def to_json(self) -> str:
        """Return fitted model snapshot as JSON string."""
        if not self._fitted:
            raise ValueError(f"{type(self).__name__} is not fitted yet.")
        if self._tree is None:
            raise NotImplementedError(f"Saving kind={self.kind!r} is not supported yet.")
        return json.dumps(
            {
                "format": self._snapshot_format,
                "format_version": 1,
                "configuration": self.config(),
                "tree_json": self._tree.to_json(),
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, data: str) -> RuleModel:
        """Restore fitted model from versioned JSON string."""
        payload = json.loads(data)
        if not isinstance(payload, dict) or payload.get("format") != cls._snapshot_format:
            raise ValueError(f"Expected a {cls.__name__} snapshot.")
        cfg = payload["configuration"]
        model = cls(**cfg)
        tree = _CoreModelTree.from_json(payload["tree_json"])
        model._tree = tree
        model._ruleset = tree.extract_rules(prune=model.prune, cf=model.cf)
        model._fitted = True
        return model

    def to_bytes(self) -> bytes:
        return self.to_json().encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes) -> RuleModel:
        return cls.from_json(data.decode("utf-8"))

    def save(self, path: str | Path) -> None:
        dest = Path(path)
        data = self.to_bytes()
        temp = None
        try:
            with NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
                temp = Path(stream.name)
                stream.write(data)
            temp.replace(dest)
        except BaseException:
            if temp is not None and temp.exists():
                temp.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: str | Path) -> RuleModel:
        return cls.from_bytes(Path(path).read_bytes())

    def __repr__(self) -> str:
        return f"RuleModel(kind={self.kind!r}, prune={self.prune}, cf={self.cf})"

    def __str__(self) -> str:
        if self._ruleset is not None:
            return str(self._ruleset)
        return repr(self)
