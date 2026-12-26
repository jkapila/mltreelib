"""ModelForest: bagging and random forest over ModelTree members."""

from __future__ import annotations

from mltreelib._core import ModelTree, _ModelForest


class ModelForest:
    """Bagging or random forest whose members are complete ``ModelTree``s.

    ``kind="bagging"`` (default) averages trees fitted on bootstrap samples.
    ``kind="rf"`` also draws ``max_features`` columns afresh at every split
    (``"sqrt"`` by default; ``"log2"``, ``"all"``, an int or a fraction).
    Every other keyword is a ``ModelTree`` option and applies to each member,
    with the same default, except that ``split_eval`` defaults to
    ``"histogram"`` and each member gets its own seed from ``random_state``.
    ``split_cols`` restricts all members to one column set; it is not a
    per-split draw.

    Regression predicts the mean of the members. Classification ``predict``
    is their plurality vote and ``predict_proba`` the mean class
    distribution. Predictions are never clipped to the training range.
    ``n_jobs`` sets the threads (None: all); results do not depend on it.

    Example::

        forest = ModelForest(kind="rf", n_estimators=100).fit(x, y)
        forest.predict(x), forest.oob_score()
    """

    __slots__ = ("_forest",)
    _forest: _ModelForest

    def __init__(
        self,
        kind="bagging",
        n_estimators=200,
        max_features=None,
        bootstrap=True,
        max_samples=None,
        random_state=0,
        n_jobs=None,
        **tree_options,
    ):
        if "seed" in tree_options:
            raise ValueError(
                "ModelForest seeds its members from random_state, not seed."
            )
        tree_options.setdefault("split_eval", "histogram")
        self._forest = _ModelForest(
            ModelTree(**tree_options),
            kind,
            n_estimators,
            max_features,
            bootstrap,
            max_samples,
            random_state,
            n_jobs,
        )

    @classmethod
    def _wrap(cls, core):
        forest = object.__new__(cls)
        forest._forest = core
        return forest

    def fit(self, x, y=None, w=None, dtypes=None, col_names=None, sample_weight=None):
        """Fit every member and the out-of-bag score; return the forest.

        Inputs are those of ``ModelTree.fit``: rows, NumPy, a data frame or a
        ``Dataset``. Survival and causal targets are not supported.
        """
        self._forest.fit(x, y, w, dtypes, col_names, sample_weight)
        return self

    def predict(self, x, *, data_check=None):
        """Mean member prediction, or the voted class labels.

        ``data_check`` overrides the model's setting for this call.
        """
        return self._forest.predict(x, data_check=data_check)

    def data_checks(self, x=None, *, all_columns=False):
        """Values of ``x`` that do not fit their leaf, and the training columns
        to look at; see ``ModelTree.data_checks``."""
        return self._forest.data_checks(x, all_columns=all_columns)

    def predict_proba(self, x):
        """P(class 1) per row for two classes, else one probability per class."""
        return self._forest.predict_proba(x)

    def apply(self, x):
        """Leaf id of every row in every member: ``[row][member]``."""
        return self._forest.apply(x)

    @property
    def members(self):
        """The fitted ``ModelTree`` members, for rules, summaries and paths."""
        return self._forest.members

    @property
    def sample_indices(self):
        """Training row indices of each member, with repeats, in fitted order."""
        return self._forest.sample_indices

    @property
    def member_seeds(self):
        """The tree seed of each member."""
        return self._forest.member_seeds

    @property
    def classes_(self):
        """Class labels after a classification fit."""
        return self._forest.classes_

    def oob_score(self):
        """Out-of-bag score: ``rmse``/``r2`` or ``log_loss``/``accuracy``, and ``rows``."""
        return self._forest.oob_score()

    def oob_predictions(self):
        """Out-of-bag prediction per training row; None if every member drew it."""
        return self._forest.oob_predictions()

    def feature_importances(self):
        """Mean impurity importance over members, largest first."""
        return self._forest.feature_importances()

    def config(self):
        """Effective forest and member options."""
        return self._forest.config()

    def report(self):
        """Objective, learner, controller and diagnostics as a ModelReport."""
        return self._forest.report()

    def summary(self, full=True):
        """The report as text."""
        return self._forest.report().to_text(full)

    def to_json(self):
        """Serialize the fitted forest as versioned JSON."""
        return self._forest.to_json()

    @classmethod
    def from_json(cls, data):
        """Restore a forest from ``to_json`` output."""
        return cls._wrap(_ModelForest.from_json(data))

    def save(self, path):
        """Save the fitted forest to a UTF-8 JSON file."""
        self._forest.save(path)

    @classmethod
    def load(cls, path):
        """Load a forest saved with ``save``."""
        return cls._wrap(_ModelForest.load(path))

    def __reduce__(self):
        return (type(self).from_json, (self.to_json(),))

    def __repr__(self):
        cfg = self._forest.config()
        return (
            f"ModelForest(kind={cfg['kind']!r}, n_estimators={cfg['n_estimators']}, "
            f"leaf={cfg['leaf']!r})"
        )


__all__ = ["ModelForest"]
