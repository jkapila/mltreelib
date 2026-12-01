"""Check the evaluation boundaries used by the real-data blog examples."""

import importlib.util
from pathlib import Path

import pytest
from mltreelib.data import Dataset


def _example(name):
    path = Path(__file__).resolve().parents[1] / "examples" / "guides" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_clinical_baseline_learns_from_training_only():
    example = _example("clinical_triage_missing_labs")
    train = Dataset({"lab": [1.0, 3.0, None], "EarlyReadmission": [0, 1, 0]}, target="EarlyReadmission")
    test = Dataset({"lab": [10000.0, None], "EarlyReadmission": [1, 0]}, target="EarlyReadmission")
    train_imp, test_imp = example.imputed_baseline(train, test)
    assert train_imp.columns["lab"] == [1.0, 3.0, 2.0]
    assert test_imp.columns["lab"] == [10000.0, 2.0]
    assert train.columns["lab"] == [1.0, 3.0, None]
    assert test.columns["lab"] == [10000.0, None]
    assert train_imp.y == train.y and test_imp.y == test.y


def test_clinical_baseline_refuses_unlearnable_fill_value():
    example = _example("clinical_triage_missing_labs")
    train = Dataset({"lab": [None, None], "EarlyReadmission": [0, 1]}, target="EarlyReadmission")
    with pytest.raises(ValueError, match="lab is all missing"):
        example.imputed_baseline(train, train)


def test_review_budget_metrics_use_ranked_heldout_labels():
    example = _example("review_queue_triage")
    scores, labels = [0.2, 0.9, 0.9, 0.1], [1, 0, 1, 0]
    assert example._precision_at_k(scores, labels, 2) == 0.5
    assert example._recall_at_k(scores, labels, 2) == 0.5
    assert example._recall_at_k(scores, [0, 0, 0, 0], 2) == 0.0
