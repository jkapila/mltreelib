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
from mltreelib._model_inputs import _numeric_cell, _numeric_rows, _refuse_categorical
from mltreelib._tables import to_rows
from mltreelib._warnings import quiet_predict
from mltreelib.data.split import train_test_split
from mltreelib.report import ModelReport, build_report

__all__ = ["RuleExplanation", "RuleModel", "RuleResult", "explain_rules", "rule_ladder"]

_BASELINES = ("zeror", "oner")


def _resolve_task(y: Sequence[float], task: str) -> str:
    """``"auto"``: classification when every target is an integer with at most 10 distinct values."""
    if task != "auto":
        return task
    labels = all(v == int(v) for v in y) and len(set(y)) <= 10
    return "classification" if labels else "regression"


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

    Categorical columns: not currently implemented for a feature matrix
    (``kind="oner"`` takes integer codes named in ``categorical``).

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
        dtypes: Sequence[str] | None = None,
    ) -> RuleModel:
        """Fit rule set on training data (X, y) or extract rules from an existing tree.

        Categorical columns in a feature matrix, by text or by `dtypes`, are not
        currently implemented; `kind="oner"` takes integer codes named in
        `categorical`. An existing tree keeps its own handling.
        """
        if not hasattr(x, "extract_rules"):
            _refuse_categorical(f"RuleModel(kind='{self.kind}')", x, col_names, dtypes)
        if self.kind in _BASELINES:
            return self._fit_baseline(x, y, col_names)
        if hasattr(x, "extract_rules"):
            self._tree = x
            self._ruleset = x.extract_rules(prune=self.prune, cf=self.cf)
            self._fitted = True
            return self

        if y is None:
            raise ValueError(
                "RuleModel.fit requires target values y when X is a feature matrix."
            )

        x_dense = _numeric_rows(x)
        self._n_samples = len(x_dense)
        if self._n_samples == 0:
            raise ValueError("RuleModel requires at least one training row.")
        self._n_features = len(x_dense[0])

        tree = _CoreModelTree(
            max_depth=self.max_depth,
            min_rows=self.min_rows,
            task=self.task,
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

    def _fit_baseline(
        self, x: Any, y: Sequence[float] | None, col_names: Sequence[str] | None
    ) -> RuleModel:
        if y is None:
            raise ValueError(
                "RuleModel.fit requires target values y when X is a feature matrix."
            )
        dense = _numeric_rows(x)
        yv = [float(v) for v in y]
        if not dense or len(dense) != len(yv):
            raise ValueError(
                "RuleModel needs at least one row and as many targets as rows."
            )
        self._n_samples, self._n_features = len(dense), len(dense[0])
        names = list(col_names) if col_names is not None else to_rows(x)[1]
        names = names or [f"x{j}" for j in range(self._n_features)]
        if self.task == "auto":
            self._regression = _resolve_task(yv, "auto") == "regression"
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
        return self._ruleset.predict(self._rows(x))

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
        return self._ruleset.metrics(self._rows(x), [float(v) for v in y], task)

    def _rows(self, x: Any) -> list[list[Any]]:
        """Numeric rows, keeping level names in the columns fitted on text."""
        text = set(self._ruleset.text_columns)
        if not text:
            return _numeric_rows(x)
        return [
            [v if j in text and isinstance(v, str) else _numeric_cell(v) for j, v in enumerate(row)]
            for row in to_rows(x)[0]
        ]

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
            raise NotImplementedError(
                f"Saving kind={self.kind!r} is not supported yet."
            )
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
        if (
            not isinstance(payload, dict)
            or payload.get("format") != cls._snapshot_format
        ):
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


def _fidelity(
    rules: Sequence[float], model: Sequence[float], classification: bool
) -> tuple[float, str]:
    """Agreement share (classification) or R-squared of rules against the model (regression)."""
    n = len(model)
    if classification:
        return sum(a == b for a, b in zip(rules, model)) / n, "agreement"
    mean = sum(model) / n
    sst = sum((m - mean) ** 2 for m in model)
    sse = sum((a - b) ** 2 for a, b in zip(rules, model))
    return (1.0 - sse / sst if sst > 0 else float(sse == 0)), "r2"


def _labels(pred: Sequence[float], binary: bool) -> list[float]:
    """Binary trees give rules that predict a probability; cut at 0.5 to get the class."""
    return [float(p >= 0.5) for p in pred] if binary else list(pred)


def _is_binary(y: Sequence[float]) -> bool:
    return set(y) <= {0.0, 1.0}


@dataclass
class RuleExplanation:
    """Rules that imitate a fitted model, with a measure of how well they do."""

    rules: _CoreRuleSet
    model: Any
    fidelity: float
    fidelity_metric: str
    task: str
    n_rows: int
    n_rules: int
    mean_length: float
    floor_fidelity: float
    binary: bool = False
    classes: list[float] | None = None

    def fidelity_on(self, x: Any) -> float:
        """Fidelity of the rules on other rows (for example held-out rows)."""
        rows = _numeric_rows(x)
        pred = _labels(self.rules.predict(rows), self.binary)
        truth = [float(v) for v in quiet_predict(self.model, x)]
        if self.classes is not None:  # rules work on class indices
            truth = [float(self.classes.index(v)) if v in self.classes else -1.0 for v in truth]
        return _fidelity(pred, truth, self.task == "classification")[0]


def explain_rules(
    model: Any,
    x: Any,
    *,
    max_depth: int = 3,
    min_rows: int = 20,
    simplify: str = "none",
    task: str = "auto",
) -> RuleExplanation:
    """Fit a tree to any fitted model's own predictions and return its rules with fidelity.

    The model needs only ``predict(x)``. Class labels (``task="auto"``: integer
    predictions with at most 10 distinct values) give classification rules and
    ``fidelity`` is the share of rows where the rules agree with the model.
    Otherwise ``fidelity`` is the R-squared of the rules against the model's predictions
    (1.0 means identical; 0.0 is no better than predicting their mean). Missing values
    stay missing: the surrogate tree routes them as any tree does. ``x`` must be numeric.
    ``floor_fidelity`` is the same score for ZeroR (the majority label share, or 0.0).

    Fidelity is measured on ``x``, the rows the surrogate was grown on; use
    ``fidelity_on`` with other rows for an out-of-sample figure.
    """
    from mltreelib import ModelTree

    rows, names = to_rows(x)
    dense = _numeric_rows(x)
    preds = [float(v) for v in quiet_predict(model, x)]
    if not preds or len(preds) != len(dense):
        raise ValueError("model.predict must return one value per row of x.")
    resolved = _resolve_task(preds, task)
    classes = sorted(set(preds)) if resolved == "classification" else None
    if classes is not None:  # the tree's class rules predict indices 0..k-1
        preds = [float(classes.index(v)) for v in preds]
    tree = ModelTree(task=resolved, leaf="mean", max_depth=max_depth, min_rows=min_rows)
    tree.fit(rows, preds, col_names=names) if names else tree.fit(rows, preds)
    rs = tree.extract_rules(dense, preds, simplify=simplify)
    clf = resolved == "classification"
    binary = clf and len(classes or []) == 2
    fid, metric = _fidelity(_labels(rs.predict(dense), binary), preds, clf)
    rep = rs.metrics(dense, preds, "binary" if binary else "class" if clf else "regression")
    floor = max(preds.count(v) for v in set(preds)) / len(preds) if clf else 0.0
    return RuleExplanation(
        rs, model, fid, metric, resolved, len(preds), len(rs), rep["mean_length"], floor, binary, classes
    )


def rule_ladder(
    x: Any,
    y: Sequence[float],
    *,
    depths: Sequence[int] = (1, 2, 3),
    task: str = "auto",
    test_size: float = 0.3,
    seed: int = 0,
    min_rows: int = 20,
    min_bucket: int = 6,
) -> list[dict[str, Any]]:
    """Fit ZeroR, OneR, trees of the given depths and the C5.0-style rules on one split.

    Returns one dict per step, ZeroR first: ``step``, ``n_rules``, ``mean_length``
    (conditions per rule), ``metric`` (``"accuracy"`` or ``"rmse"``), ``train`` and
    ``test`` scores, and ``fidelity``: how well the rules agree with the tree they came
    from on the test rows (agreement share, or R-squared for regression); ``None`` for
    ZeroR and OneR, which have no tree. The ``depthN`` steps keep one rule per leaf, so
    their fidelity is near 1.0; ``c50`` drops preconditions and may fall below 1.0.
    Rows are split once with a seeded (stratified for classification) split, so the
    ``test`` columns are out of sample. Missing values are never imputed.
    """
    dense = _numeric_rows(x)
    yv = [float(v) for v in y]
    names = to_rows(x)[1]
    resolved = _resolve_task(yv, task)
    clf = resolved == "classification"
    if clf:  # class rules predict indices 0..k-1; accuracy does not depend on the labels
        levels = sorted(set(yv))
        yv = [float(levels.index(v)) for v in yv]
    tr, te = train_test_split(
        len(dense), test_size=test_size, seed=seed, stratify=yv if clf else None
    )
    xt, yt = [dense[i] for i in tr], [yv[i] for i in tr]
    xe, ye = [dense[i] for i in te], [yv[i] for i in te]
    binary = clf and _is_binary(yv)
    key, tk = ("accuracy", "binary" if binary else "class") if clf else ("rmse", "regression")

    steps = [
        ("zeror", RuleModel("zeror", task=resolved), None),
        ("oner", RuleModel("oner", task=resolved, min_bucket=min_bucket), None),
    ]
    steps += [
        (
            f"depth{d}",
            RuleModel(
                "tree", max_depth=d, min_rows=min_rows, simplify="none", task=resolved
            ),
            d,
        )
        for d in depths
    ]
    steps.append(
        (
            "c50",
            RuleModel("c50", min_rows=min_rows, simplify="pessimistic", task=resolved),
            6,
        )
    )
    out = []
    for name, m, _ in steps:
        m.fit(xt, yt, col_names=names) if m.kind in _BASELINES else m.fit(xt, yt)
        rs = m._ruleset
        score = {
            s: rs.metrics(d, t, tk)
            for s, (d, t) in {"train": (xt, yt), "test": (xe, ye)}.items()
        }
        fid = (
            None
            if m._tree is None
            else _fidelity(_labels(m.predict(xe), binary), quiet_predict(m._tree, xe), clf)[0]
        )
        out.append(
            {
                "step": name,
                "n_rules": len(rs),
                "mean_length": score["test"]["mean_length"],
                "metric": key,
                "train": score["train"][key],
                "test": score["test"][key],
                "fidelity": fid,
            }
        )
    return out
