import json
import random
import warnings

import pytest
from mltreelib import (
    LeafExtrapolationWarning,
    ModelStump,
    ModelTree,
    UnstableAPIWarning,
)


def _data(n=200, seed=0):
    r = random.Random(seed)
    # "narrow" spans 0..0.02 in training; "wide" spans 0..10.
    x = [[r.uniform(0, 10), r.uniform(0, 0.02)] for _ in range(n)]
    y = [2 * a + 400 * b + r.gauss(0, 0.1) for a, b in x]
    return x, y


def _fit(**options):
    x, y = _data()
    return ModelTree(max_depth=0, **options).fit(x, y, col_names=["wide", "narrow"])


def _silent(model, x, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", LeafExtrapolationWarning)
        return model.predict(x, **kwargs)


@pytest.mark.parametrize("make", [ModelTree, ModelStump])
def test_far_row_warns_once_and_names_the_column(make):
    x, y = _data()
    model = make(leaf="linear").fit(x, y, col_names=["wide", "narrow"])
    far = [[5.0, 15.0], [5.0, 0.01], [5.0, 30.0]]
    with pytest.warns(LeafExtrapolationWarning) as caught:
        noisy = model.predict(far)
    assert len(caught) == 1
    # ModelStump forwards predict, so its warning points at stump.py.
    assert make is ModelStump or caught[0].filename == __file__
    text = str(caught[0].message)
    assert text.startswith("2 of 3 predictions")
    assert "Column 'narrow' = 30" in text and "all training data" in text
    assert text.index("row 2") < text.index("row 0")
    assert text.endswith("Predictions are unchanged; check these rows.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LeafExtrapolationWarning)
        assert model.predict(far) == noisy


def test_ordinary_held_out_rows_do_not_warn():
    _silent(_fit(), _data(seed=1)[0])


def test_mean_fallback_for_a_missing_value_does_not_warn():
    _silent(_fit(), [[None, 30.0]])


def test_fallback_model_row_names_its_column():
    x, y = _data()
    x = [[None if i % 2 else a, b] for i, (a, b) in enumerate(x)]
    model = ModelTree(max_depth=0).fit(x, y, col_names=["wide", "narrow"])
    assert model.leaves()[0]["na_fallback"] is not None
    with pytest.warns(LeafExtrapolationWarning, match="'narrow'"):
        model.predict([[None, 30.0]])


def test_constant_target_leaf_does_not_warn():
    x, _ = _data()
    model = ModelTree(max_depth=0).fit(x, [0.1] * len(x))
    _silent(model, [[1000.0, 1000.0]])


def test_without_leaf_digest_the_range_still_works():
    with pytest.warns(LeafExtrapolationWarning, match="'narrow'"):
        _fit(leaf_digest=False).predict([[5.0, 30.0]])
    _silent(_fit(leaf_digest=False), _data(seed=1)[0])


def test_log_link_names_the_scale():
    x, _ = _data()
    r = random.Random(2)
    y = [float(r.randint(0, 3) + int(100 * b)) for _, b in x]
    model = ModelTree(max_depth=0, leaf_family="poisson").fit(x, y)
    with pytest.warns(LeafExtrapolationWarning, match="on the link scale"):
        model.predict([[5.0, 1.0]])


def test_adjusted_predictions_warn():
    model = _fit()
    with pytest.warns(LeafExtrapolationWarning):
        model.predict([[5.0, 30.0]], kind="adjusted")
    with pytest.warns(LeafExtrapolationWarning):
        model.predict_adjusted([[5.0, 30.0]])


def test_classification_does_not_warn():
    x, y = _data()
    labels = [int(v > 14) for v in y]
    _silent(ModelTree(max_depth=0, leaf_family="binomial").fit(x, labels), [[1e6, 1e6]])
    model = ModelTree(max_depth=0).fit(x, ["hi" if v else "lo" for v in labels])
    _silent(model, [[1e6, 1e6]])


def test_snapshot_keeps_ranges_and_old_snapshot_still_loads():
    model = _fit()
    restored = ModelTree.from_json(model.to_json())
    with pytest.warns(LeafExtrapolationWarning, match="all training data"):
        restored.predict([[5.0, 30.0]])

    old = json.loads(model.to_json())
    old["model"].pop("col_ranges")
    for node in old["model"]["nodes"]:
        node["leaf"].pop("col_ranges")
    loaded = ModelTree.from_json(json.dumps(old))
    with pytest.warns(LeafExtrapolationWarning, match="No column explanation is available"):
        preds = loaded.predict([[5.0, 30.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LeafExtrapolationWarning)
        assert preds == model.predict([[5.0, 30.0]])


def test_retrain_refreshes_ranges():
    model = _fit()
    x, y = _data()
    x = [[a, b * 100] for a, b in x]
    model.retrain(x, y)
    with pytest.warns(LeafExtrapolationWarning, match="all training data 0"):
        model.predict([[5.0, 3000.0]])
    _silent(model, x)


def test_shapley_is_marked_unstable():
    model = _fit()
    with pytest.warns(UnstableAPIWarning, match="experimental.*Spec 39"):
        model.shapley([1.0, 0.01])
    with pytest.warns(UnstableAPIWarning):
        model.feature_importance(method="shapley", x=[[1.0, 0.01]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnstableAPIWarning)
        model.feature_importance()


def _sporf(**options):
    r = random.Random(3)
    x = [[r.gauss(0, 1), r.gauss(0, 1)] for _ in range(400)]
    y = [float(a + b > 0) for a, b in x]
    return ModelTree(sporf_d=2, sporf_projections=30, leaf="mean", min_rows=20, **options).fit(x, y), x


def test_oblique_splits_refuse_rules_and_shapley():
    model, x = _sporf()
    with pytest.raises(ValueError, match="oblique"):
        model.extract_rules()
    with pytest.raises(ValueError, match="oblique"):
        model.shapley(x[0])
    with pytest.raises(ValueError, match="oblique"):
        model.feature_importance(method="shapley", x=x[:3])


def test_sporf_tree_without_oblique_splits_still_extracts_rules():
    model, _ = _sporf(max_depth=0)
    assert model.extract_rules().rules is not None


def test_mars_leaf_names_the_column():
    with pytest.warns(LeafExtrapolationWarning, match="'narrow'"):
        _fit(leaf="mars").predict([[5.0, 30.0]])
