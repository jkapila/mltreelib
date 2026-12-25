"""Warning categories, so users can silence or escalate them with ``warnings``."""

import warnings


class LeafExtrapolationWarning(UserWarning):
    """A regression prediction is far outside its leaf's training targets."""


class LeafFallbackWarning(UserWarning):
    """A leaf could not train its model and predicts a constant; ``fit`` says why."""


class UnstableAPIWarning(UserWarning):
    """An experimental method whose results can be wrong."""


def quiet_predict(model, rows, **kwargs):
    """Predict for internal use (rule fidelity), without the user-facing leaf warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LeafExtrapolationWarning)
        return model.predict(rows, **kwargs)


__all__ = ["LeafExtrapolationWarning", "LeafFallbackWarning", "UnstableAPIWarning"]
