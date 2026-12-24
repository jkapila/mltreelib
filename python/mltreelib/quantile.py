"""Several conditional quantiles from one call (Spec 27 Phase 2)."""

from __future__ import annotations

from mltreelib._core import ModelTree, detect_quantile_crossings, enforce_quantile_order


class QuantileCurves:
    """One quantile :class:`~mltreelib.ModelTree` per tau, in ascending tau order.

    Each tau is fitted on its own, so trees can differ between levels and the
    predicted curves can cross. ``crossings`` reports that on the raw
    predictions; with ``enforce_monotone=True`` ``predict`` reorders the values
    of each row so a larger tau never predicts lower (monotone rearrangement).
    """

    def __init__(self, models, enforce_monotone):
        self.models = models
        self.taus = list(models)
        self.enforce_monotone = enforce_monotone

    def _raw(self, X):
        return [list(model.predict(X)) for model in self.models.values()]

    def predict(self, X):
        """Return one list of predictions per tau, in the order of ``taus``."""
        preds = self._raw(X)
        return enforce_quantile_order(preds, self.taus) if self.enforce_monotone else preds

    def crossings(self, X):
        """Crossing report of the unordered predictions on ``X``."""
        # Row-major, so a query with as many rows as taus is not misread.
        return detect_quantile_crossings([list(row) for row in zip(*self._raw(X))], self.taus)


def fit_quantiles(X, y, taus, *, enforce_monotone=False, sample_weight=None, **model_params):
    """Fit one quantile model tree per tau and return :class:`QuantileCurves`.

    ``model_params`` are ``ModelTree`` parameters, shared by every tau.
    """
    taus = sorted(float(t) for t in taus)
    if not taus or len(set(taus)) != len(taus) or not all(0.0 < t < 1.0 for t in taus):
        raise ValueError("taus must be distinct values in (0, 1)")
    clash = {"tau", "leaf_family", "family"} & model_params.keys()
    if clash:
        raise ValueError(f"fit_quantiles sets {sorted(clash)}; remove it")
    models = {}
    for tau in taus:
        model = ModelTree(leaf_family="quantile", tau=tau, **model_params)
        model.fit(X, y, w=sample_weight)
        models[tau] = model
    return QuantileCurves(models, enforce_monotone)
