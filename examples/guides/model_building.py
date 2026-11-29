"""Model building & predictions: every parameter and nuance the tree handles.

One big dataset runs throughout: the registered diamonds dataset (numeric and
categorical columns with missing cells), with deeper trees than the quickstart.
The tour includes one fit without regularization; other fits use defaults.

    uv run --with pyarrow python examples/guides/model_building.py
"""

from mltreelib import MetricsReport, ModelTree
from mltreelib.data import Dataset

ds = Dataset.load("diamonds", target="price")
names = ds.names
print(f"diamonds: {ds.n_rows} rows x {len(names)} cols (deeper trees below)")

# Deterministic 80/20 split, no shuffling: first 80% of rows train, last 20% test.
train, test = ds.split(test_size=0.2, time=True)
xtr, ytr, xte, yte = train.x, train.y, test.x, test.y

# Fits use the SHIPPED DEFAULTS (linear leaves + small ridge, closed-form
# fast). Regularization gets its own dedicated example; the one thing to know
# now is why the default keeps the ridge - shown at the end of section 2.


def show(label, model, w=None):
    model.fit(xtr, ytr, w, col_names=names, dtypes=ds.dtypes)
    pred = model.predict(xte)
    m = MetricsReport("regression", y_true=yte, y_pred=pred)
    print(
        f"{label:<38} rmse={m['rmse']:>10.1f}  r2={m['r2']:>11.3f}  leaves={model.n_leaves():>4}"
    )


# 1) depth / min_rows / min_gain - the growth knobs
show("baseline depth=8", ModelTree(max_depth=8, min_rows=50))
show("deeper depth=12", ModelTree(max_depth=12, min_rows=50))
show("coarser leaves min_rows=500", ModelTree(max_depth=12, min_rows=500))

# 2) leaf model kinds: mean (piecewise constant) vs linear (piecewise slopes)
show('leaf="mean"', ModelTree(max_depth=8, min_rows=50, leaf="mean"))
show(
    'leaf="linear", leaf_cols="path"',
    ModelTree(max_depth=8, min_rows=50, leaf_cols="path"),
)
show(
    "linear, l1=0 l2=0 (no ridge!)", ModelTree(max_depth=8, min_rows=50, l1=0.0, l2=0.0)
)

# 3) row weights: upweight the small stones, the fit follows the weight
w = [
    2.0 if carat is not None and carat < 1.0 else 1.0
    for carat in (r[names.index("carat")] for r in xtr)
]
show("row weights (2x carat<1)", ModelTree(max_depth=8, min_rows=50, leaf="mean"), w)

# 4) monotone constraints - an imposed modeling assumption: price rises with carat.
# The winnow helper is numeric-only, so this native mixed-input tour omits it.
mono = [0] * len(names)
mono[names.index("carat")] = 1
show("monotone +1 on carat", ModelTree(max_depth=8, min_rows=50, monotone=mono))

# 5) interaction groups: limit which columns may split along one path
groups = [
    [names.index(c) for c in names if c.startswith("carat")],
    [names.index(c) for c in names if not c.startswith("carat")],
]
show(
    "interaction_groups [[carat],[rest]]",
    ModelTree(max_depth=8, min_rows=50, interaction_groups=groups),
)

# 6) missing values are first-class: None cells train and predict fine
m = ModelTree(max_depth=8, min_rows=50)
m.fit(xtr, ytr, col_names=names, dtypes=ds.dtypes)
probe = [dict(zip(names, r)) for r in xte[:3]]
sparse = [[r.get(n) for n in names] for r in probe]
for r in sparse:
    r[names.index("carat")] = None  # pretend the carat cell is missing
print("predictions with missing carat:", [round(v, 1) for v in m.predict(sparse)])
