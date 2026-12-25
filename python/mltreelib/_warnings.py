"""Warning categories, so users can silence or escalate them with ``warnings``."""

import warnings


class LeafDataWarning(UserWarning):
    """A value does not fit its leaf: at fit, or in a row being predicted."""


class LeafExtrapolationWarning(LeafDataWarning):
    """A regression prediction is far outside its leaf's training targets.

    A call also reports its data check in this one warning."""


class LeafFallbackWarning(UserWarning):
    """A leaf could not train its model and predicts a constant; ``fit`` says why."""


class UpliftWarning(UserWarning):
    """A causal fit whose effects need care: thin leaves, non-random treatment,
    no reliable difference, or rows left out of the effect."""


class UnstableAPIWarning(UserWarning):
    """An experimental method whose results can be wrong."""


def quiet_predict(model, rows, **kwargs):
    """Predict for internal use (rule fidelity): no leaf warning, no data check."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LeafDataWarning)
        if hasattr(model, "data_checks"):  # "error" must not stop internal use
            kwargs.setdefault("data_check", "off")
        return model.predict(rows, **kwargs)


__all__ = ["LeafDataWarning", "LeafExtrapolationWarning", "LeafFallbackWarning", "UnstableAPIWarning", "UpliftWarning"]
