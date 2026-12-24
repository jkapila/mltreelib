"""Ordinal, discriminant and naive Bayes leaves (Spec 23)."""

import math
from random import Random

import pytest
from mltreelib import LeafControl, ModelStump, ModelTree

LEAVES = ("ordinal_logit", "ordinal_probit", "lda", "rda", "naive_bayes")

RNG = Random(3)
X = [[RNG.gauss(0, 1), RNG.gauss(0, 1)] for _ in range(300)]
TWO = [int(a + 0.5 * b + RNG.gauss(0, 1) > 0) for a, b in X]
THREE = [min(2, max(0, int(a + RNG.gauss(0, 0.5) + 1.5))) for a, _ in X]


@pytest.mark.parametrize("leaf", LEAVES)
@pytest.mark.parametrize("y", [TWO, THREE], ids=["two", "three"])
def test_probabilities_labels_and_snapshot(leaf, y):
    model = ModelTree(max_depth=2, leaf=leaf).fit(X, y)
    proba = model.predict_proba(X)
    if len(set(y)) == 2:
        labels = [int(p >= 0.5) for p in proba]
    else:
        assert all(math.isclose(sum(row), 1.0, abs_tol=1e-12) for row in proba)
        labels = [row.index(max(row)) for row in proba]
    assert model.predict_label(X) == labels
    assert sum(a == b for a, b in zip(labels, y)) / len(y) > 0.6
    restored = ModelTree.from_json(model.to_json())
    assert restored.predict_proba(X) == proba
    assert restored.summary() == model.summary()
    assert model.config()["leaf"] == leaf
    assert f"{leaf} leaf model" in model.summary()
    assert model.report().to_dict()


@pytest.mark.parametrize(("leaf", "family"), [("ordinal_logit", "binomial"), ("ordinal_probit", "probit")])
def test_two_class_ordinal_is_the_binary_glm(leaf, family):
    ordinal = ModelStump(leaf=leaf).fit(X, TWO).predict_proba(X)
    glm = ModelStump(leaf="linear", leaf_family=family).fit(X, TWO).predict_proba(X)
    assert ordinal == pytest.approx(glm, abs=1e-7)


def test_ordinal_orders_integer_labels_numerically_and_refuses_strings():
    model = ModelStump(leaf="ordinal_logit").fit(X, [[2, 9, 10][v] for v in THREE])
    assert model.classes_ == [2, 9, 10]
    with pytest.raises(ValueError, match="numeric labels"):
        ModelStump(leaf="ordinal_logit").fit(X, [["low", "mid", "top"][v] for v in THREE])


@pytest.mark.parametrize("leaf", ["lda", "rda", "naive_bayes"])
def test_string_labels(leaf):
    model = ModelStump(leaf=leaf).fit(X, [["no", "yes"][v] for v in TWO])
    assert model.classes_ == ["no", "yes"]
    assert "yes" in model.summary()


def test_missing_values_are_skipped_or_get_class_frequencies():
    holes = [[None if i % 7 == 0 else a, b] for i, (a, b) in enumerate(X)]
    kept = [list(row) for row in holes]
    share = sum(TWO) / len(TWO)
    nb = ModelStump(leaf="naive_bayes").fit(holes, TWO)
    complete = [(row, y) for row, y in zip(holes, TWO) if row[0] is not None]
    lda = ModelStump(leaf="lda").fit(holes, TWO)
    only = ModelStump(leaf="lda").fit([r for r, _ in complete], [y for _, y in complete])
    nan = [[float("nan"), 0.0]]
    assert lda.predict_proba(X) == only.predict_proba(X)
    assert lda.predict_proba(nan) == lda.predict_proba([[None, 0.0]])
    # Naive Bayes still uses the observed column.
    assert nb.predict_proba([[None, 2.0]])[0] > share > nb.predict_proba([[None, -2.0]])[0]
    imputed = ModelStump(leaf="lda", leaf_na_policy="impute_local").fit(holes, TWO)
    assert imputed.predict_proba(nan) != lda.predict_proba(nan)
    assert holes == kept


def test_categorical_columns():
    rows = [["a" if a > 0 else "b", b] for a, b in X]
    y = [int(a > 0) if i % 5 else 1 - int(a > 0) for i, (a, _) in enumerate(X)]
    kinds = {"dtypes": ["categorical", "numeric"]}
    nb = ModelStump(leaf="naive_bayes").fit(rows, y, **kinds)
    assert "mixed naive Bayes" in nb.summary()
    assert nb.predict_proba([["a", None]])[0] > 0.7
    lda = ModelStump(leaf="lda").fit(rows, y, **kinds)
    assert "Categorical columns not used by this leaf: x0" in lda.summary()
    assert any("x0 are not currently implemented for lda" in w for w in lda.report().to_dict()["diagnostics"]["warnings"])
    with pytest.raises(ValueError, match="no varying numeric"):
        ModelStump(leaf="lda").fit([[r[0]] for r in rows], y, dtypes=["categorical"])


def test_small_leaf_falls_back_visibly():
    x = [[float(i)] for i in range(60)]
    y = [0] * 20 + [1] * 20 + [2] * 20
    model = ModelTree(max_depth=2, min_rows=10, leaf="ordinal_logit", prune="none").fit(x, y)
    assert "Fallback: " in model.summary()
    assert any("fallback" in w for w in model.report().to_dict()["diagnostics"]["warnings"])


def test_settings_reach_the_model():
    base = ModelStump(leaf="rda").fit(X, TWO).predict_proba(X)
    control = LeafControl(leaf="rda", rda_lambda=1.0, rda_gamma=0.0)
    as_lda = ModelStump(leaf="rda", rda_lambda=1.0, rda_gamma=0.0).fit(X, TWO)
    lda = ModelStump(leaf="lda", lda_shrinkage=0.0).fit(X, TWO)
    assert as_lda.predict_proba(X) == pytest.approx(lda.predict_proba(X), abs=1e-12)
    assert ModelStump(control=control).fit(X, TWO).predict_proba(X) == as_lda.predict_proba(X)
    assert base != as_lda.predict_proba(X)
    assert as_lda.config()["rda_lambda"] == 1.0


def test_retrain_refits_the_leaves():
    model = ModelTree(max_depth=2, leaf="lda").fit(X, TWO)
    flipped = [1 - v for v in TWO]
    model.retrain(X, flipped)
    labels = model.predict_label(X)
    assert sum(a == b for a, b in zip(labels, flipped)) / len(flipped) > 0.6


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"leaf": "lda", "l1": 1.0}, "l1"),
        ({"leaf": "lda", "shrinkage": 5.0}, "shrinkage"),
        ({"leaf": "naive_bayes", "leaf_na_policy": "indicator"}, "leaf_na_policy"),
        ({"leaf": "rda", "rda_gamma": 2.0}, "rda_gamma"),
        ({"leaf": "lda", "leaf_family": "poisson"}, "classifier leaf"),
    ],
)
def test_unsupported_settings_raise(options, message):
    with pytest.raises(ValueError, match=message):
        ModelTree(max_depth=0, **options).fit(X, TWO)


def test_continuous_target_is_refused():
    with pytest.raises(ValueError, match="class labels"):
        ModelStump(leaf="lda").fit(X, [a for a, _ in X])


@pytest.mark.parametrize("labels", [["low", "mid", "top"], [2, 9, 10]])
def test_retrain_to_ordinal_refuses_a_non_numeric_order(labels):
    y = [labels[v] for v in THREE]
    model = ModelTree(max_depth=0, leaf="prob", task="classification").fit(X, y)
    with pytest.raises(ValueError, match="increasing order"):
        model.retrain(X, y, leaf="ordinal_logit")


def test_control_passed_to_fit():
    y = [["no", "yes"][v] for v in TWO]
    via_fit = ModelTree(max_depth=0).fit(X, y, control=LeafControl(leaf="lda"))
    assert via_fit.predict_proba(X) == ModelStump(leaf="lda").fit(X, y).predict_proba(X)
    with pytest.raises(ValueError, match="numeric labels"):
        ModelTree(max_depth=0).fit(X, y, control=LeafControl(leaf="ordinal_logit"))


def test_summary_and_report_show_the_settings():
    nb = ModelStump(leaf="naive_bayes").fit([["a" if a > 0 else "b"] for a, _ in X], TWO, dtypes=["categorical"])
    assert "bayes_smoothing=1" in nb.summary()
    assert "x0 = a" in nb.summary()
    assert "rda_lambda=0.5 rda_gamma=0.1" in ModelStump(leaf="rda").fit(X, TWO).summary()
    report = ModelStump(leaf="rda").fit(X, TWO).report().to_dict()
    assert "Classifier(" not in str(report)
    assert report["controller"]["config"]["rda_gamma"] == "0.1"


def test_mostly_missing_column_is_reported():
    holes = [[None if i % 4 else a, b] for i, (a, b) in enumerate(X)]
    model = ModelStump(leaf="lda").fit(holes, TWO)
    assert any("dropped" in w for w in model.report().to_dict()["diagnostics"]["warnings"])


def test_rules_reproduce_classifier_leaves():
    model = ModelTree(max_depth=2, leaf="lda", prune="none").fit(X, TWO)
    assert model.extract_rules(simplify="none").predict(X) == model.predict_proba(X)
