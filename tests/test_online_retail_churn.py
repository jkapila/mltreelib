"""Online Retail II loader error path and the churn-duration definition of the churn example."""

import sys
import types
from datetime import date, datetime, timedelta
from pathlib import Path
from runpy import run_path

import pytest
from mltreelib import datasets

snap = run_path(str(Path(__file__).parents[1] / "examples/guides/retail_snapshot.py"))
churn_outcome = snap["churn_outcome"]
prepare = snap["prepare"]
build_snapshot = snap["build_snapshot"]


def test_loader_without_openpyxl_tells_how_to_run(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "openpyxl", None)  # makes `import openpyxl` raise ImportError
    with pytest.raises(ImportError, match=r"uv run --with openpyxl python"):
        datasets.load_online_retail_ii(cache_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []  # nothing downloaded before the check


def test_loader_rejects_a_cached_file_with_the_wrong_hash(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "openpyxl", types.ModuleType("openpyxl"))  # only the hash check runs
    (tmp_path / "online_retail_ii.zip").write_bytes(b"not the pinned file")
    with pytest.raises(ValueError, match="sha256"):
        datasets.load_online_retail_ii(cache_dir=tmp_path)


def test_duration_runs_to_last_purchase_before_the_first_gap():
    # snapshot day 100, data ends day 1000: purchases day 120 and 150, then silence
    assert churn_outcome([10, 95, 120, 150], 100, 1000) == (50.0, 1.0)
    # a later return after the gap does not extend the life
    assert churn_outcome([10, 95, 120, 150, 500], 100, 1000) == (50.0, 1.0)
    # no purchase after the snapshot: duration 0
    assert churn_outcome([10, 95], 100, 1000) == (0.0, 1.0)


def test_gap_of_89_empty_days_is_not_churn_and_90_is():
    assert churn_outcome([190, 400], 100, 1000)[0] == 90.0  # 89 empty days, then 209
    assert churn_outcome([191, 400], 100, 1000) == (0.0, 1.0)  # 90 empty days from the snapshot


def test_censored_when_no_gap_is_observed():
    # last purchase day 250, data ends day 300: a gap is not observed; at risk until 300 - 90
    assert churn_outcome([180, 250], 100, 300) == (110.0, 0.0)
    # data ends exactly 90 days after the last purchase: the gap is observed
    assert churn_outcome([180, 250], 100, 340) == (150.0, 1.0)


def test_build_snapshot_on_a_tiny_table():
    d0 = datetime(2010, 1, 1)

    def line(cid, day, inv, qty=2, price=5.0, stock="A", country="United Kingdom"):
        return (inv, stock, "x", qty, d0 + timedelta(days=day), price, cid, country)

    rows = [
        line(1, 20, 1001), line(1, 20, 1001, stock="B"), line(1, 300, 1002),
        line(1, 310, "C1003", qty=-1),  # cancellation: feeds only return share
        line(1, 320, 1004, qty=0),  # zero quantity: dropped
        line(1, 400, 1005, qty=100, price=100.0),  # after the snapshot: no feature may see it
        line(2, 0, 2001), line(2, 3, 2002),  # nothing in the 365 days before the snapshot: left out
        line(None, 340, 3001),  # no customer ID: not used
        line(3, 1200, 4001),  # sets the end of the data (day 1200)
    ]
    cols = {k: [r[i] for r in rows] for i, k in enumerate(
        ["invoice", "stock_code", "description", "quantity", "invoice_date", "unit_price", "customer_id", "country"])}
    prep = prepare(cols)
    assert prep["n_no_id"] == 1 and prep["data_end"] == d0.toordinal() + 1200
    s = d0.date() + timedelta(days=370)  # the look-back covers days 6 to 370
    out = build_snapshot(prep, s)
    assert out["ids"] == [1]
    f = dict(zip(out["names"], out["x"][0]))
    assert f["recency_days"] == 70.0  # last purchase on day 300
    assert f["frequency"] == 2.0 and f["active_days"] == 2.0 and f["distinct_products"] == 2.0
    assert f["monetary"] == 30.0 and f["avg_basket_value"] == 15.0
    assert f["return_share"] == pytest.approx(5.0 / 30.0)  # the cancellation of 1 x 5.0
    assert f["avg_gap_days"] == 280.0 and f["tenure_days"] == 350.0
    assert f["frequency_last_90d"] == 1.0  # day 300 is within 90 days of day 370
    # the day-400 purchase (30 days after the snapshot) is followed by silence to the data end:
    # duration 30, event; and it is the only spend after the snapshot
    assert (out["t"][0], out["e"][0]) == (30.0, 1.0)
    assert out["spend"][0] == 100 * 100.0


def test_features_ignore_the_future():
    d0 = datetime(2010, 1, 1)
    base = [("1", "A", "x", 2, d0 + timedelta(days=50), 5.0, 1, "United Kingdom"),
            ("9", "A", "x", 1, d0 + timedelta(days=1000), 1.0, 9, "France")]
    extra = base + [("2", "B", "x", 7, d0 + timedelta(days=200), 9.0, 1, "France")]

    def cols(rows):
        return {k: [r[i] for r in rows] for i, k in enumerate(
            ["invoice", "stock_code", "description", "quantity", "invoice_date", "unit_price", "customer_id", "country"])}

    s = date(2010, 1, 1) + timedelta(days=100)
    a = build_snapshot(prepare(cols(base)), s)
    b = build_snapshot(prepare(cols(extra)), s)
    assert a["x"] == b["x"] and a["x"][0][-1] == 1.0  # the later French purchase does not change "uk"
