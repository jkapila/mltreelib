"""ModelStump: one leaf model fitted to all rows, with no splits."""

from __future__ import annotations

from mltreelib._controls import _GROWTH_FIELDS, GrowthControl
from mltreelib._core import ModelTree

# n_classes is grouped with growth options but also sizes the leaf model.
_REJECTED = (_GROWTH_FIELDS - {"n_classes"}) | {"growth_control", "preset"}
# fit() keywords that only steer splitting.
_FIT_REJECTED = _REJECTED | {"feature_weights", "protected_attribute"}


def _reject(options, where):
    bad = sorted(
        options.keys() & _FIT_REJECTED if where == "fit" else options.keys() & _REJECTED
    )
    if bad:
        raise ValueError(
            f"ModelStump {where} does not accept {bad[0]!r}: it fits one leaf model "
            "with no splits. Use ModelTree for tree growth options."
        )


class ModelStump:
    """One leaf model fitted to all rows: a ModelTree with ``max_depth=0``.

    A ModelStump has no splits. (Elsewhere "stump" often means a tree with
    one split; here it does not.) It accepts every leaf option of ModelTree
    and uses the same fit, defaults, summary and report, so
    ``ModelStump(**leaf_options)`` predicts exactly like
    ``ModelTree(max_depth=0, **leaf_options)``. Options that only grow a
    tree, such as ``min_rows`` or ``gain``, raise a ValueError.

    Example::

        ModelStump(leaf="linear", leaf_family="binomial").fit(x, y).summary()
    """

    __slots__ = ("_tree",)

    def __init__(self, **options):
        _reject(options, "constructor")
        control = options.get("control")
        if isinstance(control, GrowthControl):
            raise TypeError(
                "ModelStump does not accept a GrowthControl; use ModelTree."
            )
        self._tree = ModelTree(max_depth=0, **options)

    @classmethod
    def _wrap(cls, tree):
        if tree.config().get("max_depth") != 0 or tree.n_leaves() != 1:
            raise ValueError(
                "This snapshot is a ModelTree with splits, not a ModelStump; load it with ModelTree."
            )
        stump = object.__new__(cls)
        stump._tree = tree
        return stump

    @property
    def classes_(self):
        """Class labels after a classification fit."""
        return self._tree.classes_

    def fit(self, x, y=None, **kwargs):
        """Fit the leaf model on all rows and return the model.

        Accepts the ModelTree.fit inputs (lists, NumPy, pandas, Dataset,
        weights, events, treatments) except options that steer splits.
        """
        _reject(kwargs, "fit")
        self._tree.fit(x, y, **kwargs)
        return self

    def retrain(self, x, y, **kwargs):
        """Refit the leaf model on new or existing data and return the model."""
        self._tree.retrain(x, y, **kwargs)
        return self

    def summary(self, *args, **kwargs):
        """Return the statsmodels-style text summary of the leaf model."""
        return self._tree.summary(*args, **kwargs).replace(
            "mltreelib ModelTree Summary", "mltreelib ModelStump Summary"
        )

    def save(self, path):
        """Save the fitted model to a UTF-8 JSON file."""
        self._tree.save(path)

    @classmethod
    def load(cls, path):
        """Load a ModelStump saved with ``save``."""
        return cls._wrap(ModelTree.load(path))

    def to_json(self):
        """Serialize the fitted model as versioned JSON."""
        return self._tree.to_json()

    @classmethod
    def from_json(cls, data):
        """Restore a ModelStump from ``to_json`` output."""
        return cls._wrap(ModelTree.from_json(data))

    def to_bytes(self):
        """Serialize the fitted model as UTF-8 JSON bytes."""
        return self._tree.to_bytes()

    @classmethod
    def from_bytes(cls, data):
        """Restore a ModelStump from ``to_bytes`` output."""
        return cls._wrap(ModelTree.from_bytes(data))

    def __repr__(self):
        cfg = self._tree.config()
        family = cfg.get("leaf_family") or cfg.get("family")
        return f"ModelStump(leaf={cfg.get('leaf')!r}" + (
            f", leaf_family={family!r})" if family else ")"
        )


# One leaf has no splits, so split, rule and path methods are left out.
# shapley and break_down are left out until they handle linear leaves.
_FORWARDED = (
    "predict",
    "data_checks",
    "predict_proba",
    "predict_label",
    "predict_vector",
    "predict_interval",
    "predict_adjusted",
    "cdf",
    "quantile",
    "report",
    "config",
    "core_defaults",
    "leaves",
    "leaf_summary",
    "leaf_stats",
    "explain_knn",
    "permutation_importance",
    "training_log",
)


def _forward(name):
    method = getattr(ModelTree, name)

    def call(self, *args, **kwargs):
        return getattr(self._tree, name)(*args, **kwargs)

    call.__name__ = name
    call.__doc__ = method.__doc__
    return call


for _name in _FORWARDED:
    setattr(ModelStump, _name, _forward(_name))

__all__ = ["ModelStump"]
