use mltreelib_core::ensemble::{
    aggregation, cv, oob::OobScore, sampler, ForestKind, ForestParams, MaxFeatures, ModelForest,
};
use mltreelib_core::model_tree::{ModelTree, ModelTreeParams};
use mltreelib_core::solver::groups::{GroupKind, GroupSpec};

type Rows = Vec<Vec<Option<f64>>>;

fn data(n: usize) -> (Rows, Vec<Option<f64>>) {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..n {
        let (a, b, c) = ((i % 17) as f64, (i % 11) as f64, (i % 5) as f64);
        x.push(vec![(i % 13 != 0).then_some(a), Some(b), Some(c)]);
        y.push(Some(if a > 8.0 { 10.0 } else { 0.0 } + 2.0 * b + 0.1 * c));
    }
    (x, y)
}

fn fit(params: ForestParams, tree: ModelTreeParams) -> ModelForest {
    let (x, y) = data(200);
    let names = vec!["a".into(), "b".into(), "c".into()];
    ModelForest::fit(names, &x, &y, &vec![1.0; y.len()], tree, params).unwrap()
}

fn params(kind: ForestKind) -> ForestParams {
    ForestParams {
        kind,
        n_estimators: 8,
        random_state: 7,
        ..Default::default()
    }
}

#[test]
fn samplers_keep_multiplicity_and_subsamples_are_distinct() {
    let drawn = sampler::bootstrap(50, 50, 3);
    let counts = sampler::counts(&drawn, 50);
    assert_eq!(counts.iter().sum::<u32>(), 50);
    assert!(counts.iter().any(|&c| c > 1) && counts.contains(&0));
    let without = sampler::subsample(50, 30, 3);
    assert_eq!(without.len(), 30);
    assert!(sampler::counts(&without, 50).iter().all(|&c| c <= 1));
    assert_eq!(sampler::subsample(4, 4, 3), vec![0, 1, 2, 3]);
}

#[test]
fn folds_partition_rows() {
    let fold = cv::kfold(10, 3, 1).unwrap();
    let mut sizes = [0; 3];
    fold.iter().for_each(|&f| sizes[f] += 1);
    assert_eq!(sizes, [4, 3, 3]);
    assert_eq!(fold, cv::kfold(10, 3, 1).unwrap());
    assert!(cv::kfold(3, 4, 0).is_err());
    assert_eq!(cv::leave_one_out(3).unwrap(), vec![0, 1, 2]);
    for (train, test) in cv::monte_carlo(10, 0.3, 4, 2).unwrap() {
        assert_eq!((train.len(), test.len()), (7, 3));
        assert!(test.iter().all(|r| !train.contains(r)));
    }
}

#[test]
fn plurality_vote_differs_from_mean_probability() {
    let member = |p: f64| vec![vec![1.0 - p, p]];
    let members = [member(0.55), member(0.55), member(0.0)];
    assert_eq!(aggregation::plurality(&members), vec![1]);
    assert_eq!(aggregation::argmax(&aggregation::mean_proba(&members)[0]), 0);
}

/// A member is exactly the ModelTree fitted by hand on the same rows, seed and columns.
#[test]
fn members_reproduce_a_hand_built_bag() {
    let (x, y) = data(200);
    for kind in [ForestKind::Bagging, ForestKind::Rf] {
        let forest = fit(params(kind), ModelTreeParams::default());
        let manual: Vec<Vec<f64>> = (0..8)
            .map(|b| {
                let rows = &forest.samples[b];
                let tree = ModelTreeParams {
                    seed: ModelForest::seed_of(7, b),
                    col_sample: (kind == ForestKind::Rf).then_some(1.0 / 3.0),
                    ..Default::default()
                };
                ModelTree::fit_weighted_named(
                    vec!["a".into(), "b".into(), "c".into()],
                    &rows.iter().map(|&r| x[r].clone()).collect::<Vec<_>>(),
                    &rows.iter().map(|&r| y[r]).collect::<Vec<_>>(),
                    &vec![1.0; rows.len()],
                    tree,
                )
                .unwrap()
                .predict(&x)
            })
            .collect();
        assert_eq!(forest.predict(&x), aggregation::mean(&manual));
    }
}

#[test]
fn thread_count_does_not_change_anything() {
    let (x, _) = data(200);
    let run = |n_jobs| {
        fit(
            ForestParams {
                n_jobs: Some(n_jobs),
                ..params(ForestKind::Rf)
            },
            ModelTreeParams::default(),
        )
    };
    let (one, four) = (run(1), run(4));
    assert_eq!(one.predict(&x), four.predict(&x));
    assert_eq!(one.samples, four.samples);
    assert_eq!(one.member_seeds(), four.member_seeds());
    assert_eq!(one.oob_predictions(), four.oob_predictions());
}

#[test]
fn oob_uses_only_members_that_never_drew_the_row() {
    let (x, y) = data(200);
    let forest = fit(params(ForestKind::Bagging), ModelTreeParams::default());
    let mut squared = 0.0;
    let mut scored = 0;
    for row in 0..200 {
        let preds: Vec<f64> = (0..8)
            .filter(|&b| !forest.samples[b].contains(&row))
            .map(|b| forest.members[b].predict(&x[row..=row])[0])
            .collect();
        match &forest.oob_predictions()[row] {
            None => assert!(preds.is_empty()),
            Some(p) => {
                assert_eq!(p[0], preds.iter().sum::<f64>() / preds.len() as f64);
                squared += (p[0] - y[row].unwrap()).powi(2);
                scored += 1;
            }
        }
    }
    let Some(&OobScore::Regression { rmse, rows, .. }) = forest.oob_score() else {
        panic!("regression OOB score");
    };
    assert_eq!(rows, scored);
    assert!((rmse - (squared / scored as f64).sqrt()).abs() < 1e-12);
}

#[test]
fn no_bootstrap_and_all_rows_has_no_oob() {
    let forest = fit(
        ForestParams {
            bootstrap: false,
            ..params(ForestKind::Bagging)
        },
        ModelTreeParams::default(),
    );
    assert!(forest.oob_score().is_none());
    assert!(forest.oob_predictions().iter().all(Option::is_none));
}

#[test]
fn per_split_sampling_applies_to_every_split_search() {
    use mltreelib_core::criteria::GainFn;
    for gain in [GainFn::Sse, GainFn::Mob, GainFn::Ctree] {
        let tree = ModelTreeParams {
            gain: gain.clone(),
            leaf: mltreelib_core::leaf::LeafKind::Mean,
            ..Default::default()
        };
        let forest = fit(
            ForestParams {
                max_features: Some(MaxFeatures::Count(1)),
                bootstrap: false,
                ..params(ForestKind::Rf)
            },
            tree,
        );
        // Identical rows, so members differ only through the column draw.
        let roots: std::collections::BTreeSet<usize> = forest
            .members
            .iter()
            .filter_map(|m| m.root_split().map(|s| s.col))
            .collect();
        assert!(roots.len() > 1, "{gain:?} ignored max_features: {roots:?}");
    }
}

#[test]
fn members_keep_no_training_rows_and_round_trip_exactly() {
    let (x, _) = data(200);
    let forest = fit(params(ForestKind::Rf), ModelTreeParams::default());
    assert!(forest.members.iter().all(|m| m.training_memory.is_none()));
    let loaded = ModelForest::from_json(&forest.to_json().unwrap()).unwrap();
    assert_eq!(loaded.predict(&x), forest.predict(&x));
    assert_eq!(loaded.samples, forest.samples);
    assert_eq!(loaded.member_seeds(), forest.member_seeds());
    assert_eq!(loaded.oob_predictions(), forest.oob_predictions());
    assert_eq!(loaded.to_json().unwrap(), forest.to_json().unwrap());
}

#[test]
fn invalid_requests_are_rejected() {
    let (x, y) = data(30);
    let names: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    let w = vec![1.0; 30];
    let run = |p: ForestParams, t: ModelTreeParams| {
        ModelForest::fit(names.clone(), &x, &y, &w, t, p).map(|_| ())
    };
    let bagging = ForestParams {
        max_features: Some(MaxFeatures::Sqrt),
        ..params(ForestKind::Bagging)
    };
    assert!(run(bagging, Default::default()).is_err());
    let honest = ModelTreeParams {
        honesty: true,
        ..Default::default()
    };
    assert!(run(params(ForestKind::Rf), honest).is_err());
    let sampled = ModelTreeParams {
        col_sample: Some(0.5),
        ..Default::default()
    };
    assert!(run(params(ForestKind::Rf), sampled).is_err());
    let panel = ModelTreeParams {
        groups: Some(vec![GroupSpec::new(GroupKind::PanelEntity, "id", vec![0, 1])]),
        ..Default::default()
    };
    assert!(run(params(ForestKind::Rf), panel)
        .unwrap_err()
        .contains("coefficient groups"));
}
