//! The four report sections of a fitted forest.

use std::collections::{BTreeMap, BTreeSet};

use super::{forest::ModelForest, oob::OobScore, ForestKind};
use crate::report::{
    ControllerSection, DiagnosticsSection, LearnerSection, ModelReport, ObjectiveSection,
    OptimizationDirection,
};

fn spread(values: impl Iterator<Item = usize> + Clone) -> String {
    let (n, sum) = values.clone().fold((0, 0), |a, v| (a.0 + 1, a.1 + v));
    format!(
        "min {}, mean {:.1}, max {}",
        values.clone().min().unwrap_or(0),
        sum as f64 / n.max(1) as f64,
        values.max().unwrap_or(0)
    )
}

impl ModelForest {
    pub fn report(&self) -> ModelReport {
        let b = self.members.len();
        let classification = self.is_classification();
        let tree = &self.members[0].params;
        let rule = if classification {
            format!(
                "plurality vote (predict) and mean class probability (predict_proba) \
                 of {b} independent bagged model trees"
            )
        } else {
            format!("uniform mean of {b} independent bagged model trees")
        };
        let mut components = Vec::new();
        let mut metrics = BTreeMap::new();
        let mut final_value = None;
        let mut warnings = Vec::new();
        match self.oob_score() {
            Some(OobScore::Regression { rmse, r2, rows }) => {
                final_value = Some(*rmse);
                components.push(("oob_rmse".to_string(), *rmse));
                metrics.insert("oob_rmse".to_string(), *rmse);
                metrics.extend(r2.map(|v| ("oob_r2".to_string(), v)));
                metrics.insert("oob_rows".to_string(), *rows as f64);
            }
            Some(OobScore::Classification {
                log_loss,
                accuracy,
                rows,
            }) => {
                final_value = Some(*log_loss);
                components.push(("oob_log_loss".to_string(), *log_loss));
                metrics.insert("oob_log_loss".to_string(), *log_loss);
                metrics.insert("oob_accuracy".to_string(), *accuracy);
                metrics.insert("oob_rows".to_string(), *rows as f64);
            }
            None => warnings.push("No out-of-bag rows: every member drew every row.".to_string()),
        }
        if self.oob_score().is_some() {
            warnings.push(
                "The OOB error is not unbiased, it tends to overstate the full forest's error: each \
                 row is scored by only the members that left it out. Choosing max_features by OOB \
                 error inherits that bias; use a holdout for final claims."
                    .to_string(),
            );
        }
        let never = self.oob_predictions().iter().filter(|p| p.is_none()).count();
        if never > 0 && never < self.n_train {
            warnings.push(format!("{never} rows were never out-of-bag."));
        }

        let scan_paths: BTreeSet<String> =
            self.members.iter().flat_map(|m| m.scan_paths()).collect();
        let structure = BTreeMap::from([
            ("aggregation".to_string(), rule.clone()),
            ("members".to_string(), b.to_string()),
            (
                "rows_per_member".to_string(),
                self.samples[0].len().to_string(),
            ),
            (
                "features_per_split".to_string(),
                self.features_per_split.to_string(),
            ),
            (
                "depth".to_string(),
                spread(
                    self.members
                        .iter()
                        .map(|m| m.split_paths().iter().map(Vec::len).max().unwrap_or(0)),
                ),
            ),
            (
                "leaves".to_string(),
                spread(self.members.iter().map(|m| m.n_leaves())),
            ),
            (
                "scan_paths".to_string(),
                scan_paths.into_iter().collect::<Vec<_>>().join(", "),
            ),
        ]);
        let p = &self.params;
        let config = BTreeMap::from([
            ("kind".to_string(), p.kind.name().to_string()),
            ("n_estimators".to_string(), p.n_estimators.to_string()),
            ("bootstrap".to_string(), p.bootstrap.to_string()),
            (
                "max_samples".to_string(),
                p.max_samples.map_or("all".to_string(), |v| v.to_string()),
            ),
            (
                "features_per_split".to_string(),
                self.features_per_split.to_string(),
            ),
            ("leaf".to_string(), format!("{:?}", tree.leaf)),
            ("leaf_family".to_string(), format!("{:?}", tree.leaf_family)),
            ("gain".to_string(), format!("{:?}", tree.gain)),
            ("split_eval".to_string(), format!("{:?}", tree.split_eval)),
            (
                "max_depth".to_string(),
                tree.max_depth.map_or("none".to_string(), |v| v.to_string()),
            ),
            ("min_rows".to_string(), tree.min_rows.to_string()),
            ("prune".to_string(), format!("{:?}", tree.prune)),
        ]);
        let kind = match p.kind {
            ForestKind::Bagging => "Bagging",
            ForestKind::Rf => "Random forest",
        };
        ModelReport::new(
            format!("ModelForest ({kind})"),
            ObjectiveSection {
                name: rule,
                math_form: None,
                direction: OptimizationDirection::Minimize,
                final_value,
                components,
                units: None,
            },
            LearnerSection {
                family: "bagging ensemble of model trees".to_string(),
                kind: p.kind.name().to_string(),
                representation: "a list of ModelTree members".to_string(),
                structure,
                nominal_complexity: self.members.iter().map(|m| m.n_leaves()).sum(),
                effective_complexity: None,
                capabilities: ["oob", "apply", "feature_importance", "rules_per_member"]
                    .into_iter()
                    .chain(classification.then_some("predict_proba"))
                    .map(str::to_string)
                    .collect(),
            },
            ControllerSection {
                kind: "forest".to_string(),
                config,
                seed: Some(p.random_state),
                iteration_budget: Some(p.n_estimators),
                evaluation_budget: None,
                missing_policy: "each member routes and keeps missing values by its own splits"
                    .to_string(),
                fallback_reason: None,
            },
            DiagnosticsSection {
                linear_leaves: BTreeMap::new(),
                converged: None,
                stop_reason: None,
                fit_time_sec: self.fit_time_sec,
                eval_count: None,
                metrics,
                warnings,
            },
            None,
        )
    }
}
