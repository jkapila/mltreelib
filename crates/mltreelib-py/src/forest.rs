//! `ModelForest` binding: the input boundary is `PyModelTree`'s, the model is the core's.

use std::path::PathBuf;

use mltreelib_core::ensemble::{oob::OobScore, ForestKind, ForestParams, MaxFeatures, ModelForest};

use super::*;

#[pyclass(name = "_ModelForest", module = "mltreelib._core")]
pub struct PyModelForest {
    /// Tree options before `fit`; also carries the fitted vocabularies after it.
    template: PyModelTree,
    params: ForestParams,
    inner: Option<ModelForest>,
}

fn parse_max_features(value: &Bound<'_, PyAny>) -> PyResult<MaxFeatures> {
    if let Ok(name) = value.extract::<String>() {
        return match name.as_str() {
            "sqrt" => Ok(MaxFeatures::Sqrt),
            "log2" => Ok(MaxFeatures::Log2),
            "all" => Ok(MaxFeatures::All),
            other => Err(PyValueError::new_err(format!(
                "max_features must be 'sqrt', 'log2', 'all', an int or a fraction, got {other:?}"
            ))),
        };
    }
    if value.is_instance_of::<pyo3::types::PyFloat>() {
        Ok(MaxFeatures::Fraction(value.extract()?))
    } else {
        Ok(MaxFeatures::Count(value.extract()?))
    }
}

impl PyModelForest {
    /// Run `ModelTree.fit` or `.predict` on a copy of the template up to the
    /// model, and take the converted inputs.
    fn convert<'py>(
        &mut self,
        py: Python<'py>,
        method: &str,
        args: impl pyo3::call::PyCallArgs<'py>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<HandOff> {
        let mut tree = self.template.clone();
        tree.hand_off = Some(HandOff::Wanted);
        let tree = Py::new(py, tree)?;
        tree.bind(py).call_method(method, args, kwargs)?;
        let mut tree = tree.borrow_mut(py);
        // Predicting can add codes for unseen categories.
        self.template.vocabs = std::mem::take(&mut tree.vocabs);
        Ok(tree.hand_off.take().expect("set above"))
    }

    fn forest(&self) -> PyResult<&ModelForest> {
        self.inner
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("ModelForest is not fitted"))
    }

    fn classification(&self) -> PyResult<&ModelForest> {
        let forest = self.forest()?;
        if !forest.is_classification() {
            return Err(PyValueError::new_err(
                "class probabilities need a classification forest",
            ));
        }
        Ok(forest)
    }

    fn rows<'py>(&mut self, py: Python<'py>, x: Bound<'py, PyAny>) -> PyResult<Vec<Vec<Option<f64>>>> {
        self.forest()?;
        match self.convert(py, "predict", (x,), None)? {
            HandOff::Rows(rows) => Ok(rows),
            _ => unreachable!("predict hands off rows"),
        }
    }

    fn from_fitted(forest: ModelForest) -> Self {
        let mut template = PyModelTree::from_fitted_tree(forest.members[0].clone());
        template.params = forest.options.clone();
        Self {
            template,
            params: forest.params.clone(),
            inner: Some(forest),
        }
    }

    fn warn_never_oob(&self, py: Python<'_>) -> PyResult<()> {
        let forest = self.forest()?;
        let never = forest.oob_predictions().iter().filter(|p| p.is_none()).count();
        if never > 0 {
            emit_warning_builtin(
                py,
                format!(
                    "{never} of {} rows were drawn by every member and have no out-of-bag \
                     prediction; add members or check bootstrap/max_samples.",
                    forest.n_train
                ),
            )?;
        }
        Ok(())
    }
}

fn emit_warning_builtin(py: Python<'_>, msg: String) -> PyResult<()> {
    let category = py.import("builtins")?.getattr("UserWarning")?;
    py.import("warnings")?.call_method1("warn", (msg, category))?;
    Ok(())
}

#[pymethods]
impl PyModelForest {
    #[new]
    fn new(
        tree: PyRef<'_, PyModelTree>,
        kind: &str,
        n_estimators: usize,
        max_features: Option<Bound<'_, PyAny>>,
        bootstrap: bool,
        max_samples: Option<f64>,
        random_state: u64,
        n_jobs: Option<isize>,
    ) -> PyResult<Self> {
        let kind = match kind {
            "bagging" => ForestKind::Bagging,
            "rf" => ForestKind::Rf,
            other => {
                return Err(PyValueError::new_err(format!(
                    "kind must be 'bagging' or 'rf', got {other:?}"
                )))
            }
        };
        let n_jobs = match n_jobs {
            None | Some(-1) => None,
            Some(n) if n >= 1 => Some(n as usize),
            Some(n) => {
                return Err(PyValueError::new_err(format!(
                    "n_jobs must be a positive int, -1 or None, got {n}"
                )))
            }
        };
        Ok(Self {
            template: tree.clone(),
            params: ForestParams {
                kind,
                n_estimators,
                max_features: max_features.as_ref().map(parse_max_features).transpose()?,
                bootstrap,
                max_samples,
                random_state,
                n_jobs,
            },
            inner: None,
        })
    }

    fn fit<'py>(
        &mut self,
        py: Python<'py>,
        x: Bound<'py, PyAny>,
        y: Option<Bound<'py, PyAny>>,
        w: Option<Vec<f64>>,
        dtypes: Option<Vec<String>>,
        col_names: Option<Vec<String>>,
        sample_weight: Option<Vec<f64>>,
    ) -> PyResult<()> {
        let kwargs = PyDict::new(py);
        kwargs.set_item("w", w)?;
        kwargs.set_item("dtypes", dtypes)?;
        kwargs.set_item("col_names", col_names)?;
        kwargs.set_item("sample_weight", sample_weight)?;
        let HandOff::Fit(prepared) = self.convert(py, "fit", (x, y), Some(&kwargs))? else {
            unreachable!("fit hands off its inputs")
        };
        let Prepared { names, x, y, w, params: tree, vocabs, class_labels, class_values, dropped_indices, dropped_names } = *prepared;
        let params = self.params.clone();
        // Members fit in parallel; a Python gain callable re-acquires the GIL.
        let mut forest = py
            .detach(move || ModelForest::fit(names, &x, &y, &w, tree, params))
            .map_err(PyValueError::new_err)?;
        forest.options = self.template.params.clone();
        forest.set_metadata(&category_levels(&vocabs), class_labels.as_deref(), class_values.as_deref());
        if let Some(member) = forest.members.iter().find(|m| !m.categorical_leaf_warnings().is_empty()) {
            warn_categorical_leaves(py, member)?;
        }
        warn_constant_leaves(py, &forest.members.iter().collect::<Vec<_>>())?;
        self.template.inner = Some(forest.members[0].clone());
        self.template.vocabs = vocabs;
        self.template.dropped_indices = dropped_indices;
        self.template.dropped_names = dropped_names;
        self.inner = Some(forest);
        Ok(())
    }

    /// Mean member prediction, or the plurality vote's class labels.
    fn predict(&mut self, py: Python<'_>, x: Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let x = self.rows(py, x)?;
        let forest = self.forest()?;
        let tree = &forest.members[0];
        if tree.class_values.is_some() || tree.class_labels.is_some() {
            let votes = py
                .detach(|| forest.predict_vote(&x))
                .map_err(PyValueError::new_err)?;
            if let Some(values) = tree.class_values.as_ref() {
                return class_values_to_py(py, values, votes);
            }
            let labels = tree.class_labels.as_ref().expect("checked above");
            return votes.into_iter().map(|i| labels[i].clone()).collect::<Vec<_>>().into_py_any(py);
        }
        let (preds, warning) = py.detach(|| forest.predict_checked(&x));
        if let Some(msg) = warning {
            emit_warning(py, "LeafExtrapolationWarning", msg)?;
        }
        preds.into_py_any(py)
    }

    /// P(class 1) per row for two classes, else one probability per class.
    fn predict_proba(&mut self, py: Python<'_>, x: Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let x = self.rows(py, x)?;
        let forest = self.classification()?;
        let proba = py
            .detach(|| forest.predict_proba(&x))
            .map_err(PyValueError::new_err)?;
        if proba.first().is_some_and(|row| row.len() == 2) {
            proba.into_iter().map(|row| row[1]).collect::<Vec<_>>().into_py_any(py)
        } else {
            proba.into_py_any(py)
        }
    }

    fn apply(&mut self, py: Python<'_>, x: Bound<'_, PyAny>) -> PyResult<Vec<Vec<usize>>> {
        let x = self.rows(py, x)?;
        Ok(self.forest()?.apply(&x))
    }

    /// The fitted member trees (copies), each a complete `ModelTree`.
    #[getter]
    fn members(&self) -> PyResult<Vec<PyModelTree>> {
        Ok(self
            .forest()?
            .members
            .iter()
            .map(|member| {
                let mut tree = PyModelTree::from_fitted_tree(member.clone());
                tree.dropped_indices = self.template.dropped_indices.clone();
                tree.dropped_names = self.template.dropped_names.clone();
                tree
            })
            .collect())
    }

    #[getter]
    fn sample_indices(&self) -> PyResult<Vec<Vec<usize>>> {
        Ok(self.forest()?.samples.clone())
    }

    #[getter]
    fn member_seeds(&self) -> PyResult<Vec<u64>> {
        Ok(self.forest()?.member_seeds())
    }

    #[getter]
    fn classes_(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.forest()?;
        self.template.classes_(py)
    }

    fn oob_score<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let forest = self.forest()?;
        let out = PyDict::new(py);
        match forest.oob_score() {
            Some(&OobScore::Regression { rmse, r2, rows }) => {
                out.set_item("rmse", rmse)?;
                out.set_item("r2", r2)?;
                out.set_item("rows", rows)?;
            }
            Some(&OobScore::Classification { log_loss, accuracy, rows }) => {
                out.set_item("log_loss", log_loss)?;
                out.set_item("accuracy", accuracy)?;
                out.set_item("rows", rows)?;
            }
            None => {
                return Err(PyValueError::new_err(
                    "no out-of-bag rows: every member drew every row (bootstrap=False needs max_samples < 1)",
                ))
            }
        }
        self.warn_never_oob(py)?;
        Ok(out)
    }

    /// One entry per training row: the mean prediction, P(class 1) or class
    /// distribution of the members that did not draw it, else None.
    fn oob_predictions(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.warn_never_oob(py)?;
        self.forest()?
            .oob_predictions()
            .iter()
            .map(|p| match p {
                None => Ok(py.None()),
                Some(p) if p.len() == 1 => p[0].into_py_any(py),
                Some(p) if p.len() == 2 => p[1].into_py_any(py),
                Some(p) => p.clone().into_py_any(py),
            })
            .collect()
    }

    fn feature_importances(&self) -> PyResult<Vec<(String, f64)>> {
        Ok(self.forest()?.feature_importances())
    }

    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = params_dict(py, &self.template.params)?.into_bound(py).cast_into::<PyDict>()?;
        let p = &self.params;
        if let Some(forest) = &self.inner {
            out.set_item("features_per_split", forest.features_per_split)?;
        }
        // Members get their own seeds; the template's is not used.
        out.del_item("seed")?;
        out.set_item("kind", p.kind.name())?;
        out.set_item("n_estimators", p.n_estimators)?;
        out.set_item("max_features", match p.max_features {
            None => py.None(),
            Some(MaxFeatures::All) => "all".into_py_any(py)?,
            Some(MaxFeatures::Sqrt) => "sqrt".into_py_any(py)?,
            Some(MaxFeatures::Log2) => "log2".into_py_any(py)?,
            Some(MaxFeatures::Count(k)) => k.into_py_any(py)?,
            Some(MaxFeatures::Fraction(f)) => f.into_py_any(py)?,
        })?;
        out.set_item("bootstrap", p.bootstrap)?;
        out.set_item("max_samples", p.max_samples)?;
        out.set_item("random_state", p.random_state)?;
        out.set_item("n_jobs", p.n_jobs)?;
        Ok(out)
    }

    fn report(&self) -> PyResult<component::PyModelReport> {
        Ok(component::PyModelReport {
            inner: self.forest()?.report(),
        })
    }

    fn to_json(&self) -> PyResult<String> {
        self.forest()?.to_json().map_err(model_persistence_error)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        ModelForest::from_json(data)
            .map(Self::from_fitted)
            .map_err(model_persistence_error)
    }

    fn save(&self, path: PathBuf) -> PyResult<()> {
        self.forest()?.save(path).map_err(model_persistence_error)
    }

    #[staticmethod]
    fn load(path: PathBuf) -> PyResult<Self> {
        ModelForest::load(path)
            .map(Self::from_fitted)
            .map_err(model_persistence_error)
    }
}
