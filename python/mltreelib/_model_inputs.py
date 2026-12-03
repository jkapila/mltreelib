"""Input conversion shared by clustering, anomaly, and component models."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from typing import Any

from mltreelib._tables import to_rows


def _extract_unsupervised_x(
    x: Any,
    col_names: Sequence[str] | None = None,
    dtypes: Sequence[str] | None = None,
    expected_cols: int | None = None,
) -> tuple[list[list[Any]], list[str] | None, list[str] | None]:
    """Extract feature rows, column names, and dtypes from a Dataset or table."""
    if (
        callable(getattr(x, "predict_args", None))
        and hasattr(x, "x")
        and hasattr(x, "names")
        and hasattr(x, "dtypes")
    ):
        rows = x.x
        names = list(col_names) if col_names is not None else list(x.names)
        dts = list(dtypes) if dtypes is not None else list(x.dtypes)
    else:
        rows, table_names = to_rows(x)
        names = list(col_names) if col_names is not None else table_names
        dts = list(dtypes) if dtypes is not None else None
    if expected_cols is not None and rows and len(rows[0]) != expected_cols:
        raise ValueError(
            f"Expected {expected_cols} feature columns, got {len(rows[0])}"
        )
    return rows, names, dts


def _numeric_rows(x: Any) -> list[list[float | None]]:
    """Convert numeric inputs while preserving missing cells.

    Accepts anything `mltreelib._tables.to_rows` understands (rows, NumPy,
    dict of columns, data frame, Arrow table).
    """
    rows, _ = to_rows(x)
    return [[_numeric_cell(value) for value in row] for row in rows]


def _numeric_cell(value: Any) -> float | None:
    if value is None or type(value).__name__ in ("NAType", "NaTType"):
        return None
    result = float(value)
    return result if isfinite(result) else None
