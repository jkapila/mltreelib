//! Python side of the leaf data checks: one message per call, the records and
//! the column report. The rules are the core's (`mltreelib_core::datacheck`).

use std::collections::HashMap;

use mltreelib_core::datacheck::{DataCheck, DataRecord, Findings, Pattern};
use mltreelib_core::extrapolation::UNCHANGED;

use super::*;

/// `(row, column, name)` of string cells no training row had. They are coded
/// as missing, so they have to be noted before coding.
pub(crate) fn new_levels(rows: &[Vec<Option<Bound<'_, PyAny>>>], vocabs: &Vocabs) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    for (j, vocab) in vocabs.iter().enumerate() {
        let Some(vocab) = vocab else {
            continue;
        };
        for (i, row) in rows.iter().enumerate() {
            let cell = row.get(j).and_then(Option::as_ref);
            if let Some(name) = cell.and_then(|c| c.cast::<pyo3::types::PyString>().ok()) {
                if let Ok(name) = name.to_str() {
                    if !vocab.contains_key(name) {
                        out.push((i, j, name.to_string()));
                    }
                }
            }
        }
    }
    out
}

/// Append the records of `new_levels` for the coded rows `x`: from the tree, or
/// from the first forest member whose leaf reads the column.
pub(crate) fn add_new_levels(
    trees: &[ModelTree],
    records: &mut Vec<DataRecord>,
    levels: Vec<(usize, usize, String)>,
    x: &[Vec<Option<f64>>],
    all_columns: bool,
) {
    let forest = trees.len() > 1;
    records.extend(levels.into_iter().filter_map(|(i, j, name)| {
        trees.iter().enumerate().find_map(|(b, tree)| {
            let mut record = tree.new_level_record(i, j, name.clone(), &x[i], all_columns)?;
            record.member = forest.then_some(b);
            Some(record)
        })
    }));
    records.sort_by_key(|r| (r.row, r.col));
}

pub(crate) type Vocabs = [Option<HashMap<String, f64>>];

const OLD_SNAPSHOT: &str = "This model was saved by an older version, so the leaf data check is \
                            skipped. Refit to turn it on.";

/// The `data_check` of one call: the argument, else the model's setting.
pub(crate) fn mode_of(arg: Option<&str>, params: &ModelTreeParams) -> PyResult<DataCheck> {
    arg.map_or(Ok(params.data_check), |name| DataCheck::parse(name).map_err(PyValueError::new_err))
}

/// Say once per model object that an old snapshot cannot be checked.
pub(crate) fn note_old_snapshot(
    py: Python<'_>,
    tree: &ModelTree,
    mode: DataCheck,
    noted: &mut bool,
) -> PyResult<()> {
    if tree.has_data_profile() || mode == DataCheck::Off || *noted {
        return Ok(());
    }
    *noted = true;
    emit_warning(py, "LeafDataWarning", OLD_SNAPSHOT.to_string())
}

/// The name of a category code, including levels first seen at predict time.
fn level_name(vocabs: &Vocabs, col: usize, code: f64) -> String {
    vocabs
        .get(col)
        .and_then(Option::as_ref)
        .and_then(|levels| levels.iter().find(|(_, &c)| c == code))
        .map_or_else(|| code.to_string(), |(name, _)| name.clone())
}

/// One warning for one prediction call, or the refusal of `data_check="error"`.
pub(crate) fn report_prediction(
    py: Python<'_>,
    tree: &ModelTree,
    vocabs: &Vocabs,
    mode: DataCheck,
    n_rows: usize,
    extrapolation: Option<String>,
    records: &[DataRecord],
    limited: &[DataRecord],
) -> PyResult<()> {
    let mut findings = Findings {
        records,
        limited,
        patterns: &[],
        n_rows,
        k: tree.params.data_check_k,
        limit: tree.params.input_limit,
    };
    let level = |col, code| level_name(vocabs, col, code);
    let data = findings.text(&tree.col_names, &level, false);
    // Unseen levels are reported but never refused: their prediction rule is unchanged.
    if mode == DataCheck::Error && records.iter().any(|r| !r.unseen) {
        findings.limited = &[];
        let text = findings.text(&tree.col_names, &level, false).unwrap_or_default();
        return Err(PyValueError::new_err(format!(
            "{text}\nNo predictions were returned (data_check='error'); data_checks(x) lists every record."
        )));
    }
    // A subclass, so filters written for the older warning still apply.
    let category =
        if extrapolation.is_some() { "LeafExtrapolationWarning" } else { "LeafDataWarning" };
    let message = match (extrapolation, data) {
        (None, None) => return Ok(()),
        (Some(text), None) => text,
        (extrapolation, Some(data)) => {
            let first = extrapolation
                .map(|t| format!("{}\n", t.strip_suffix(UNCHANGED).unwrap_or(&t)))
                .unwrap_or_default();
            let last = if limited.is_empty() { UNCHANGED } else { "\nCheck these rows." };
            format!("{first}{data}{last}")
        }
    };
    emit_warning(py, category, message)
}

/// The one warning of a fit.
pub(crate) fn report_fit(
    py: Python<'_>,
    tree: &ModelTree,
    vocabs: &Vocabs,
    n_rows: usize,
    records: &[DataRecord],
    patterns: &[Pattern],
) -> PyResult<()> {
    let findings = Findings {
        records,
        limited: &[],
        patterns,
        n_rows,
        k: tree.params.data_check_k,
        limit: None,
    };
    match findings.text(&tree.col_names, &|col, code| level_name(vocabs, col, code), true) {
        Some(text) => emit_warning(
            py,
            "LeafDataWarning",
            format!("{text}\nNothing was changed; data_checks(x) lists every record."),
        ),
        None => Ok(()),
    }
}

/// `data_checks`: `{"rows": [...], "columns": [...]}`.
pub(crate) fn checks_to_py<'py>(
    py: Python<'py>,
    tree: &ModelTree,
    vocabs: &Vocabs,
    records: &[DataRecord],
    patterns: &[Pattern],
) -> PyResult<Bound<'py, PyDict>> {
    let rows = PyList::empty(py);
    for r in records {
        let d = PyDict::new(py);
        d.set_item("row", r.row)?;
        d.set_item("column", &tree.col_names[r.col])?;
        if r.unseen {
            d.set_item("kind", "unseen_level")?;
            let name = r.level.clone().unwrap_or_else(|| level_name(vocabs, r.col, r.value));
            d.set_item("value", name)?;
            for key in ["median", "low", "high", "score"] {
                d.set_item(key, py.None())?;
            }
        } else {
            d.set_item("kind", "far")?;
            d.set_item("value", r.value)?;
            d.set_item("median", r.median)?;
            d.set_item("low", r.low)?;
            d.set_item("high", r.high)?;
            d.set_item("score", r.score)?;
        }
        d.set_item("leaf", r.leaf)?;
        if let Some(m) = r.member {
            d.set_item("member", m)?;
        }
        rows.append(d)?;
    }
    let columns = PyList::empty(py);
    for p in patterns {
        let d = PyDict::new(py);
        d.set_item("column", &tree.col_names[p.col])?;
        d.set_item("value", p.value)?;
        d.set_item("rows", p.count)?;
        d.set_item("of", p.n)?;
        d.set_item("low", p.low)?;
        d.set_item("high", p.high)?;
        columns.append(d)?;
    }
    let out = PyDict::new(py);
    out.set_item("rows", rows)?;
    out.set_item("columns", columns)?;
    Ok(out)
}
