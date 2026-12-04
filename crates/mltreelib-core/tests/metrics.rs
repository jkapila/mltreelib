use mltreelib_core::metrics::{
    brier_score, calibration_bins, classification_report, classification_scores, decile_table,
    double_lift, gain_curve, grouped_regression_report, hinge_loss, ks_statistic, lift_curve,
    log_loss, multilabel_scores, pairwise_distances, pr_curve, regression_report, roc_curve,
    stability_index, weighted_kappa,
};

#[test]
fn roc_auc_orders_perfectly() {
    let y = vec![0.0, 0.0, 1.0, 1.0];
    let (pts, auc) = roc_curve(&y, &[0.1, 0.2, 0.8, 0.9]).unwrap();
    assert!((auc - 1.0).abs() < 1e-12, "{auc}");
    assert_eq!(pts.first().unwrap(), &(0.0, 0.0));
    assert_eq!(pts.last().unwrap(), &(1.0, 1.0));
    let (_, auc_rev) = roc_curve(&y, &[0.9, 0.8, 0.2, 0.1]).unwrap();
    assert!(auc_rev.abs() < 1e-12, "{auc_rev}");
}

#[test]
fn pr_average_precision_perfect_and_gains_reach_one() {
    let y = vec![0.0, 1.0, 0.0, 1.0];
    let s = vec![0.1, 0.9, 0.2, 0.8];
    let (pts, ap) = pr_curve(&y, &s).unwrap();
    assert!((ap - 1.0).abs() < 1e-12, "{ap}");
    // perfect ranking: precision 1.0 until recall reaches 1.0; the trailing
    // points are the negative tail at recall 1 (precision falls to prevalence)
    assert!(pts.iter().filter(|(r, _)| *r < 1.0).all(|(_, p)| (*p - 1.0).abs() < 1e-12), "{pts:?}");
    let g = gain_curve(&y, &s).unwrap();
    assert_eq!(g.first().unwrap(), &(0.0, 0.0));
    assert_eq!(g.last().unwrap(), &(1.0, 1.0));
}

#[test]
fn calibration_of_a_perfect_forecaster_is_diagonal() {
    let y = vec![0.0, 1.0, 0.0, 1.0];
    let s = vec![0.0, 1.0, 0.0, 1.0];
    let bins = calibration_bins(&y, &s, 4).unwrap();
    assert!(!bins.is_empty());
    for b in bins {
        assert!((b.mean_score - b.observed).abs() < 1e-12, "{b:?}");
    }
}

#[test]
fn curves_reject_bad_input() {
    assert!(roc_curve(&[0.0, 1.0], &[0.5]).is_err());
    assert!(roc_curve(&[1.0, 1.0], &[0.2, 0.9]).is_err());
    assert!(pr_curve(&[0.0, 0.0], &[0.2, 0.9]).is_err());
    assert!(calibration_bins(&[0.0], &[], 4).is_err());
}

#[test]
fn classification_by_group_reports_each_key() {
    use mltreelib_core::metrics::grouped_classification_report;
    let s = |v: &str| Some(v.to_string());
    let keys = vec![s("a"), s("a"), s("b"), s("b"), s("b"), None];
    let y_true = vec![
        Some(0.0),
        Some(1.0),
        Some(0.0),
        Some(1.0),
        Some(1.0),
        Some(1.0),
    ];
    let y_pred = vec![
        Some(0.0),
        Some(0.0),
        Some(0.0),
        Some(1.0),
        Some(0.0), // group b: 2 of 3 correct
        Some(0.0),
    ];
    let g = grouped_classification_report(&keys, &y_true, &y_pred).unwrap();
    assert_eq!(g.len(), 2);
    assert_eq!(g[0].0, "a");
    assert!((g[0].1.accuracy - 0.5).abs() < 1e-12); // 1 of 2
    assert!((g[1].1.accuracy - 2.0 / 3.0).abs() < 1e-12); // 2 of 3, None key skipped
}

#[test]
fn ks_perfect_separation_is_one() {
    let y = vec![0.0, 0.0, 1.0, 1.0];
    let r = ks_statistic(&y, &[0.1, 0.2, 0.8, 0.9]).unwrap();
    assert!((r.ks - 1.0).abs() < 1e-12, "{}", r.ks);
    assert!(r.score_at_ks > 0.2 && r.score_at_ks <= 0.8, "{}", r.score_at_ks);
    assert_eq!(r.tpr_at_ks, 1.0);
    assert_eq!(r.fpr_at_ks, 0.0);
}

#[test]
fn decile_profile_tracks_the_ranking() {
    // 20 rows, 4 events all at the top scores -> decile 1 holds every event.
    let y: Vec<f64> = (0..20).map(|i| if i < 4 { 1.0 } else { 0.0 }).collect();
    let s: Vec<f64> = (0..20).map(|i| (20 - i) as f64 / 20.0).collect();
    let rows = decile_table(&y, &s, 4).unwrap();
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0].events, 4.0);
    assert!((rows[0].cum_capture - 1.0).abs() < 1e-12);
    assert!((rows[0].lift - 4.0).abs() < 1e-12, "{}", rows[0].lift);
    assert_eq!(rows.iter().map(|r| r.n).sum::<usize>(), 20);
    // cumulative response is non-increasing for a perfect ranking
    for w in rows.windows(2) {
        assert!(w[0].cum_event_rate >= w[1].cum_event_rate - 1e-12);
    }
}

#[test]
fn lift_starts_high_and_ends_one() {
    let y: Vec<f64> = (0..20).map(|i| if i < 4 { 1.0 } else { 0.0 }).collect();
    let s: Vec<f64> = (0..20).map(|i| (20 - i) as f64 / 20.0).collect();
    let pts = lift_curve(&y, &s).unwrap();
    assert!((pts.last().unwrap().1 - 1.0).abs() < 1e-12, "{pts:?}");
    assert!(pts[1].1 > 1.5, "{pts:?}");
}

#[test]
fn psi_zero_for_same_distribution_and_positive_for_shift() {
    let a: Vec<f64> = (0..100).map(|i| i as f64 / 100.0).collect();
    let (same, _) = stability_index(&a, &a, 10).unwrap();
    assert!(same.abs() < 1e-12, "{same}");
    let b: Vec<f64> = (50..150).map(|i| i as f64 / 100.0).collect();
    let (shift, bins) = stability_index(&a, &b, 10).unwrap();
    assert!(shift > 0.1, "{shift}");
    assert_eq!(bins.len(), 10);
}

#[test]
fn double_lift_covers_every_row() {
    let y: Vec<f64> = (0..30).map(|i| i as f64).collect();
    let a: Vec<f64> = (0..30).map(|i| (i as f64 * 2.0) + (i % 3) as f64).collect();
    let b: Vec<f64> = (0..30).map(|i| i as f64).collect();
    let rows = double_lift(&y, &a, &b, 5).unwrap();
    assert_eq!(rows.len(), 5);
    assert_eq!(rows.iter().map(|r| r.n).sum::<usize>(), 30);
    // ranking by A descends -> bucket 1 holds the largest A predictions
    assert!(rows[0].pred_a > rows[4].pred_a);
}

#[test]
fn kappa_quadratic_matches_perfect_and_punishes_reversal() {
    let y = vec![0.0, 1.0, 2.0, 3.0, 2.0, 1.0];
    let perfect = weighted_kappa(&y, &y, "quadratic").unwrap();
    assert!((perfect - 1.0).abs() < 1e-12, "{perfect}");
    let rev: Vec<f64> = y.iter().map(|v| 3.0 - v).collect();
    let bad = weighted_kappa(&y, &rev, "quadratic").unwrap();
    assert!(bad < 0.5, "{bad}");
    let none = weighted_kappa(&y, &rev, "none").unwrap();
    assert!(none < 0.5, "{none}");
    // linear == none for two distinct labels (weights coincide)
    let two_y = vec![0.0, 1.0, 1.0, 0.0];
    let two_p = vec![0.0, 1.0, 0.0, 0.0];
    let lin = weighted_kappa(&two_y, &two_p, "linear").unwrap();
    let non = weighted_kappa(&two_y, &two_p, "none").unwrap();
    assert!((lin - non).abs() < 1e-12, "linear {lin} != none {non}");
}

#[test]
fn probability_scores_reward_confidence() {
    let y = vec![0.0, 1.0];
    let good = vec![0.01, 0.99];
    let bad = vec![0.99, 0.01];
    assert!(log_loss(&y, &good).unwrap() < log_loss(&y, &bad).unwrap());
    assert!(brier_score(&y, &good).unwrap() < brier_score(&y, &bad).unwrap());
    assert!(brier_score(&y, &vec![0.0, 1.0]).unwrap().abs() < 1e-12);
}

#[test]
fn classification_scores_match_hand_computation() {
    // truth [0,0,1,1], pred [0,1,1,1]: tp=2, fp=1, fn=0, tn=1 per class 1
    let s = classification_scores(&[0.0, 0.0, 1.0, 1.0], &[0.0, 1.0, 1.0, 1.0]).unwrap();
    assert!((s.accuracy - 0.75).abs() < 1e-12);
    assert!((s.balanced_accuracy - 0.75).abs() < 1e-12);
    assert!((s.f1_macro - (2.0 / 3.0 + 0.8) / 2.0).abs() < 1e-12);
    assert!((s.mcc - (4.0 / (8.0f64 * 6.0).sqrt())).abs() < 1e-12);
    assert!((s.hamming_loss - 0.25).abs() < 1e-12);
    assert!((s.zero_one_loss - 0.25).abs() < 1e-12);
    assert!((s.jaccard_macro - (0.5 + 2.0 / 3.0) / 2.0).abs() < 1e-12);
}

#[test]
fn multilabel_scores_cover_the_surface() {
    let y = vec![
        vec![1.0, 0.0, 1.0],
        vec![0.0, 1.0, 0.0],
        vec![1.0, 1.0, 0.0],
    ];
    let perfect = vec![
        vec![0.9, 0.2, 0.8],
        vec![0.3, 0.7, 0.1],
        vec![0.6, 0.55, 0.4],
    ];
    let s = multilabel_scores(&y, &perfect).unwrap();
    assert!((s.subset_accuracy - 1.0).abs() < 1e-12);
    assert!(s.hamming_loss.abs() < 1e-12);
    assert!((s.f1_samples - 1.0).abs() < 1e-12);
    assert!((s.label_ranking_ap - 1.0).abs() < 1e-12);
    assert!((s.coverage_error - 5.0 / 3.0).abs() < 1e-12, "{}", s.coverage_error);

    let one_miss = vec![
        vec![0.9, 0.2, 0.8],
        vec![0.3, 0.7, 0.1],
        vec![0.6, 0.55, 0.9], // false positive on label 2
    ];
    let s2 = multilabel_scores(&y, &one_miss).unwrap();
    assert!(s2.subset_accuracy < 1.0);
    assert!((s2.hamming_loss - 1.0 / 9.0).abs() < 1e-12);
}

#[test]
fn hinge_loss_zero_for_confident_margins() {
    assert!(hinge_loss(&[1.0, 0.0], &[2.0, -3.0]).unwrap().abs() < 1e-12);
    let bad = hinge_loss(&[1.0, 0.0], &[-2.0, 3.0]).unwrap();
    assert!((bad - 3.5).abs() < 1e-12, "{bad}"); // (3 + 4) / 2
}

#[test]
fn pairwise_distances_match_geometry() {
    let a = vec![vec![0.0, 0.0]];
    let b = vec![vec![3.0, 4.0]];
    let e = pairwise_distances(&a, &b, "euclidean", 2.0).unwrap();
    assert!((e[0][0] - 5.0).abs() < 1e-12);
    let m = pairwise_distances(&a, &b, "manhattan", 2.0).unwrap();
    assert!((m[0][0] - 7.0).abs() < 1e-12);
    let c = pairwise_distances(&a, &b, "chebyshev", 2.0).unwrap();
    assert!((c[0][0] - 4.0).abs() < 1e-12);
    let mi = pairwise_distances(&a, &b, "minkowski", 3.0).unwrap();
    assert!((mi[0][0] - 91.0f64.powf(1.0 / 3.0)).abs() < 1e-9);

    let u = vec![vec![1.0, 0.0]];
    let v = vec![vec![0.0, 1.0]];
    let cos = pairwise_distances(&u, &v, "cosine", 2.0).unwrap();
    assert!((cos[0][0] - 1.0).abs() < 1e-12);
    let ham = pairwise_distances(&[vec![0.0, 1.0, 1.0]], &[vec![0.0, 1.0, 0.0]], "hamming", 2.0).unwrap();
    assert!((ham[0][0] - 1.0 / 3.0).abs() < 1e-12);
    let jac = pairwise_distances(&[vec![1.0, 1.0, 0.0]], &[vec![1.0, 0.0, 0.0]], "jaccard", 2.0).unwrap();
    assert!((jac[0][0] - 0.5).abs() < 1e-12);
    assert!(pairwise_distances(&a, &b, "nope", 2.0).is_err());
}

fn s(v: &str) -> Option<String> {
    Some(v.to_string())
}

#[test]
fn regression_perfect_and_known_values() {
    let r = regression_report(&[Some(1.0), Some(2.0)], &[Some(1.0), Some(2.0)]).unwrap();
    assert_eq!(r.mae, 0.0);
    assert!((r.r2 - 1.0).abs() < 1e-12);
    assert_eq!(r.max_error, 0.0);
    assert_eq!(r.deciles.len(), 10);

    // off-by-one everywhere: error = actual - fitted = -1 on every row;
    // rmse 1, mad 0, bias 3/2, mape 61.1.., r2 -0.5 (worse than the mean)
    let r = regression_report(
        &[Some(1.0), Some(2.0), Some(3.0)],
        &[Some(2.0), Some(3.0), Some(4.0)],
    )
    .unwrap();
    assert_eq!(r.mean_error, -1.0);
    assert_eq!(r.rmse, 1.0);
    assert_eq!(r.mae, 1.0);
    assert_eq!(r.mad, 0.0);
    assert_eq!(r.bias, 1.5);
    assert!((r.mape - 100.0 * (1.0 + 0.5 + 1.0 / 3.0) / 3.0).abs() < 1e-9);
    assert_eq!(r.max_error, 1.0);
    assert!((r.r2 + 0.5).abs() < 1e-12);
    assert!((r.explained_variance - 1.0).abs() < 1e-12); // constant error
}

#[test]
fn regression_decile_profile_and_missing() {
    // ten rows, one per decile; errors grow with the target -> bathtub shape
    let t: Vec<Option<f64>> = (0..10).map(|i| Some(i as f64)).collect();
    let p: Vec<Option<f64>> = (0..10).map(|i| Some(i as f64 + 1.0)).collect();
    let r = regression_report(&t, &p).unwrap();
    assert_eq!(r.deciles.len(), 10);
    for (i, d) in r.deciles.iter().enumerate() {
        assert_eq!(d.decile, i + 1);
        assert_eq!(d.n, 1);
        assert_eq!(d.mean_error, -1.0); // actual - fitted
        assert_eq!(d.mae, 1.0);
    }

    // missing pairs dropped and counted, never hidden
    let r = regression_report(&[Some(1.0), None, Some(3.0)], &[Some(1.0), Some(2.0), Some(5.0)]).unwrap();
    assert_eq!(r.n, 2);
    assert_eq!(r.n_missing, 1);
    assert_eq!(r.mae, 1.0);
    assert!(regression_report(&[], &[]).is_err());
    assert!(regression_report(&[Some(1.0)], &[Some(1.0), Some(2.0)]).is_err());
}

#[test]
fn classification_report_all_at_once() {
    let y_true = vec![Some(0.0), Some(0.0), Some(1.0), Some(1.0)];
    let y_pred = vec![Some(0.0), Some(1.0), Some(1.0), Some(1.0)];
    let probs = vec![Some(0.1), Some(0.6), Some(0.7), Some(0.9)];
    let c = classification_report(&y_true, &y_pred, Some(&probs)).unwrap();
    assert_eq!(c.n, 4);
    assert!((c.accuracy - 0.75).abs() < 1e-12);
    assert_eq!(c.confusion[0], vec![1.0, 1.0]);
    assert_eq!(c.confusion[1], vec![0.0, 2.0]);
    assert!((c.per_class[1].precision - 2.0 / 3.0).abs() < 1e-12);
    assert!((c.per_class[1].recall - 1.0).abs() < 1e-12);
    assert!((c.auc - 1.0).abs() < 1e-12); // perfect ranking
    let expected_ll = -(0.9f64.ln() + 0.4f64.ln() + 0.7f64.ln() + 0.9f64.ln()) / 4.0;
    assert!((c.logloss - expected_ll).abs() < 1e-9);
    assert!((c.brier - 0.1175).abs() < 1e-9);

    // no probabilities -> probabilistic metrics are NaN
    let c = classification_report(&y_true, &y_pred, None).unwrap();
    assert!(c.logloss.is_nan() && c.brier.is_nan() && c.auc.is_nan());

    // missing pairs counted
    let c = classification_report(
        &[Some(0.0), None, Some(1.0)],
        &[Some(0.0), Some(1.0), Some(1.0)],
        None,
    )
    .unwrap();
    assert_eq!(c.n, 2);
    assert_eq!(c.n_missing, 1);
}

#[test]
fn grouped_regression_matches_ungrouped() {
    let keys = vec![s("a"), s("a"), s("b"), None];
    let t = vec![Some(1.0), Some(3.0), Some(10.0), Some(99.0)];
    let p = vec![Some(2.0), Some(2.0), Some(12.0), Some(0.0)];
    let g = grouped_regression_report(&keys, &t, &p).unwrap();
    assert_eq!(g.len(), 2); // missing key excluded
    assert_eq!(g[0].0, "a");
    assert_eq!(g[0].1.mae, 1.0); // |1-2|, |3-2| -> mean 1
    assert_eq!(g[1].0, "b");
    assert_eq!(g[1].1.mae, 2.0);
    assert!(grouped_regression_report(&keys[..1], &t, &p).is_err());
}

#[test]
fn nan_inputs_drop_incomplete_rows_and_never_hang_or_recode() {
    use mltreelib_core::metrics::{
        calibration_bins, classification_scores, decile_table, gain_curve,
        integrated_calibration_index, ks_statistic, survival_report, time_series_report,
        uplift_report, weighted_kappa,
    };

    let y = [0.0, 1.0, 0.0, 1.0];
    let s = [0.1, 0.9, 0.2, 0.8];
    let y_nan = [0.0, f64::NAN, 1.0, 0.0, 1.0];
    let s_nan = [0.1, 0.5, 0.9, f64::NAN, 0.8];

    // Ranking/calibration curves must not hang on NaN scores or recode NaN y as 0.
    // Note: row 1 has y=NaN, row 3 has s=NaN -> remaining pairs are (0,0.1), (1,0.9), (1,0.8).
    let y_clean = [0.0, 1.0, 1.0];
    let s_clean = [0.1, 0.9, 0.8];
    assert_eq!(roc_curve(&y_nan, &s_nan).unwrap().1, roc_curve(&y_clean, &s_clean).unwrap().1);
    assert_eq!(pr_curve(&y_nan, &s_nan).unwrap().1, pr_curve(&y_clean, &s_clean).unwrap().1);
    assert_eq!(gain_curve(&y_nan, &s_nan).unwrap(), gain_curve(&y_clean, &s_clean).unwrap());
    assert_eq!(ks_statistic(&y_nan, &s_nan).unwrap().ks, ks_statistic(&y_clean, &s_clean).unwrap().ks);
    assert_eq!(
        calibration_bins(&y_nan, &s_nan, 5).unwrap().len(),
        calibration_bins(&y_clean, &s_clean, 5).unwrap().len()
    );
    assert_eq!(
        decile_table(&y_nan, &s_nan, 3).unwrap().len(),
        decile_table(&y_clean, &s_clean, 3).unwrap().len()
    );
    assert_eq!(log_loss(&y_nan, &s_nan).unwrap(), log_loss(&y_clean, &s_clean).unwrap());
    assert_eq!(brier_score(&y_nan, &s_nan).unwrap(), brier_score(&y_clean, &s_clean).unwrap());
    assert_eq!(hinge_loss(&y_nan, &s_nan).unwrap(), hinge_loss(&y_clean, &s_clean).unwrap());

    // classification_scores and weighted_kappa must not panic on NaN.
    let cs = classification_scores(&[0.0, f64::NAN, 1.0, 1.0], &[0.0, 1.0, 1.0, 0.0]).unwrap();
    assert_eq!(cs.n, 3);
    assert!(weighted_kappa(&[0.0, f64::NAN, 1.0, 1.0], &[0.0, 1.0, 1.0, 0.0], "linear").is_ok());

    // uplift_report must not recode NaN treatment as control or propagate NaN.
    let up = uplift_report(
        &[1.0, f64::NAN, 0.0, 1.0, 0.0],
        &[1.0, 1.0, f64::NAN, 0.0, 1.0],
        &[0.5, 0.2, 0.3, 0.1, f64::NAN],
    )
    .unwrap();
    assert_eq!(up.n_total, 2);
    assert_eq!(up.n_treated, 1);
    assert_eq!(up.n_control, 1);
    assert!((up.ate - 0.0).abs() < 1e-12);

    // survival_report must not hang on NaN duration or recode NaN event.
    let sr = survival_report(
        &[5.0, f64::NAN, 8.0, 3.0],
        &[1.0, 1.0, f64::NAN, 0.0],
        &[0.8, 0.5, 0.3, 0.2],
        None,
        None,
    )
    .unwrap();
    assert_eq!(sr.n_samples, 2);
    assert_eq!(sr.n_events, 1);

    // time_series_report must drop NaN pairs and produce finite metrics.
    let ts = time_series_report(
        &[1.0, f64::NAN, 3.0, 4.0],
        &[1.0, 2.0, 2.0, 4.0],
        Some(&[1.0, f64::NAN, 2.0, 3.0]),
        Some(1),
        Some(&[0.5, 0.5, 0.5, 0.5]),
    )
    .unwrap();
    assert_eq!(ts.n_periods, 3);
    assert!(ts.mae.is_finite() && ts.rmse.is_finite() && ts.crps.unwrap().is_finite());

    // integrated_calibration_index must not panic on NaN.
    let ici = integrated_calibration_index(
        &[5.0, f64::NAN, 8.0, 3.0],
        &[1.0, 1.0, 0.0, 1.0],
        &[0.4, 0.5, 0.7, 0.2],
        4.0,
    )
    .unwrap();
    assert!(ici.ici.is_finite());

    // All-NaN inputs return Err instead of panicking or hanging.
    assert!(roc_curve(&[f64::NAN], &[0.5]).is_err());
    assert!(uplift_report(&[f64::NAN], &[1.0], &[0.5]).is_err());
    assert!(survival_report(&[f64::NAN], &[1.0], &[0.5], None, None).is_err());
    assert!(time_series_report(&[f64::NAN], &[1.0], None, None, None).is_err());
    let _ = (y, s);
}

#[test]
fn cluster_validity_ari_silhouette_and_report_tables() {
    use std::collections::BTreeMap;
    use mltreelib_core::metrics::{adjusted_rand_index, cluster_silhouette};
    use mltreelib_core::report::{
        AnomalyQueueCase, AnomalyQueueSection, ClusterProfileRow, ControllerSection,
        DiagnosticsSection, LearnerSection, ModelReport, ObjectiveSection, OptimizationDirection,
        ProfileValue,
    };

    assert!((adjusted_rand_index(&[0, 0, 1, 1], &[2, 2, 5, 5]).unwrap() - 1.0).abs() < 1e-12);
    assert!((adjusted_rand_index(&[0], &[1]).unwrap() - 1.0).abs() < 1e-12);
    assert!((adjusted_rand_index(&[], &[]).unwrap() - 1.0).abs() < 1e-12);
    assert!(adjusted_rand_index(&[0, 0, 1, 1], &[0, 1, 0, 1]).unwrap() < 0.0);
    assert!(adjusted_rand_index(&[0, 1], &[0]).is_err());

    // Hand-checked Gower silhouette:
    // Cluster 0: (0,0), (0,0) -> a=0; Cluster 1: (10,1), (10,1) -> a=0; b=1 -> sil = 1.0
    let exact_rows = vec![
        vec![Some(0.0), Some(0.0)],
        vec![Some(0.0), Some(0.0)],
        vec![Some(10.0), Some(1.0)],
        vec![Some(10.0), Some(1.0)],
    ];
    let exact_sil = cluster_silhouette(&exact_rows, &[false, true], &[0, 0, 1, 1]).unwrap();
    assert!((exact_sil - 1.0).abs() < 1e-12, "expected exact silhouette 1.0, got {exact_sil}");

    // Ragged rows and constant categorical column return None safely
    assert!(cluster_silhouette(&[vec![Some(1.0)], vec![Some(2.0), Some(3.0)]], &[false], &[0, 1]).is_none());
    assert!(cluster_silhouette(
        &[vec![Some(1.0)], vec![Some(1.0)], vec![Some(1.0)], vec![Some(1.0)]],
        &[true],
        &[0, 0, 1, 1]
    ).is_none());

    // Extreme float range (-1e308, 1e308) must not overflow to NaN
    let extreme_rows = vec![
        vec![Some(-1e308)],
        vec![Some(-1e308)],
        vec![Some(1e308)],
        vec![Some(1e308)],
    ];
    let extreme_sil = cluster_silhouette(&extreme_rows, &[false], &[0, 0, 1, 1]).unwrap();
    assert!(extreme_sil.is_finite() && (extreme_sil - 1.0).abs() < 1e-12);

    let rows = vec![
        vec![Some(0.0), Some(0.0)],
        vec![Some(0.1), Some(0.0)],
        vec![Some(10.0), Some(1.0)],
        vec![Some(10.1), Some(1.0)],
        vec![Some(5.0), None], // noise row
    ];
    let sil = cluster_silhouette(&rows, &[false, true], &[0, 0, 1, 1, -1]).unwrap();
    assert!(sil > 0.85, "expected high silhouette for separated mixed clusters, got {sil}");
    assert!(cluster_silhouette(&rows[..4], &[false, true], &[0, 0, 0, 0]).is_none());

    let mut cats = BTreeMap::new();
    cats.insert("a".to_string(), 2);
    let mut rep = ModelReport::new(
        "Clustering Model",
        ObjectiveSection {
            name: "Clustering".into(),
            math_form: None,
            direction: OptimizationDirection::Minimize,
            final_value: None,
            components: vec![],
            units: None,
        },
        LearnerSection {
            family: "Clustering".into(),
            kind: "PCT".into(),
            representation: "Tree".into(),
            structure: BTreeMap::new(),
            nominal_complexity: 2,
            effective_complexity: None,
            capabilities: vec![],
        },
        ControllerSection {
            kind: "cluster_model".into(),
            config: BTreeMap::new(),
            seed: Some(42),
            iteration_budget: None,
            evaluation_budget: None,
            missing_policy: "allow".into(),
            fallback_reason: None,
        },
        DiagnosticsSection {
            linear_leaves: Default::default(),
            converged: Some(true),
            stop_reason: None,
            fit_time_sec: None,
            eval_count: None,
            metrics: BTreeMap::new(),
            warnings: vec![],
        },
        None,
    );
    rep.cluster_profiles = Some(vec![ClusterProfileRow {
        cluster_id: 0,
        size: 2,
        share: 0.5,
        features: vec!["f0".into(), "f1".into(), "f2".into(), "f3".into(), "f4".into()],
        feature_kinds: vec!["numeric".into(); 5],
        prototype: vec![
            Some(ProfileValue::Number(1.0)),
            Some(ProfileValue::Text("a".into())),
            Some(ProfileValue::Number(3.0)),
            Some(ProfileValue::Number(4.0)),
            Some(ProfileValue::Number(5.0)),
        ],
        spread: vec![Some(0.1), None, Some(0.2), Some(0.3), Some(0.4)],
        category_counts: vec![None, Some(cats), None, None, None],
        missing_rate: vec![0.0, 0.0, 0.25, 0.0, 0.5],
    }]);
    rep.anomaly_queue = Some(AnomalyQueueSection {
        cases: vec![AnomalyQueueCase {
            rank: 1,
            row_id: 7,
            score: 0.91,
            threshold: 0.75,
            percentile: 99.0,
            leading_features: vec!["f0".into()],
            standardized_deviations: vec!["f0(|z|=3.20)".into()],
            explanation_note: "marginal numeric |z|-scores".into(),
        }],
        note: Some("Standardized deviations are marginal.".into()),
    });

    let txt = rep.to_text();
    assert!(txt.contains("f4=5.000+/-0.400 [miss=50.0%]"), "{txt}");
    assert!(txt.contains("Threshold"), "{txt}");
    assert!(txt.contains("0.7500"), "{txt}");
    let md = rep.to_markdown();
    assert!(md.contains("## Cluster Profiles") && md.contains("f4=5.000+/-0.400 [miss=50.0%]"), "{md}");
    assert!(md.contains("## Top-Cases Review Queue") && md.contains("| Threshold |"), "{md}");
    let json = rep.to_json().unwrap();
    let rep2 = ModelReport::from_json(&json).unwrap();
    assert_eq!(rep, rep2);
}

#[test]
fn survival_policy_km_and_threshold_opt_match_hand_checks() {
    use mltreelib_core::metrics::{survival_policy_km, survival_threshold_opt};

    // Hand-checkable KM + Greenwood + cost:
    // t=1 (event, n=4 -> S=0.75, gw=1/12), t=2 (censor, n=3), t=3 (event, n=2 -> S=0.375, gw=1/12+1/2=7/12)
    let row = survival_policy_km(&[1.0, 2.0, 3.0, 4.0], &[1.0, 0.0, 1.0, 0.0], 3.0, 4, 10.0).unwrap();
    assert_eq!(row.n, 4);
    assert_eq!(row.events_captured, 2);
    assert!((row.event_prob - 0.625).abs() < 1e-12);
    let expected_se = 0.375 * (7.0_f64 / 12.0).sqrt();
    assert!((row.ci_low - (0.625 - 1.96 * expected_se).max(0.0)).abs() < 1e-12);
    assert!((row.ci_high - (0.625 + 1.96 * expected_se).min(1.0)).abs() < 1e-12);
    assert_eq!(row.cost, Some(40.0));
    assert_eq!(row.cost_per_event, Some(20.0));

    // Hand-checkable threshold selection:
    let d = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let e = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    let r = [0.9, 0.8, 0.7, 0.2, 0.1, 0.1];
    let thr = survival_threshold_opt(&d, &e, &r, Some(4.0), 0.0, 2).unwrap();
    assert!((thr - 0.7).abs() < 1e-12, "expected 0.7, got {thr}");

    // Cost > 0 shifts threshold to smaller cohort when extra flagged rows add cost > excess capture
    let thr_cost = survival_threshold_opt(&d, &e, &r, Some(4.0), 0.6, 2).unwrap();
    assert!((thr_cost - 0.8).abs() < 1e-12, "expected 0.8 with cost=0.6, got {thr_cost}");

    // Infeasible min_flagged, invalid horizon, negative duration, invalid event code, all-NaN
    assert!(survival_policy_km(&[1.0], &[1.0], -1.0, 1, 0.0).is_err());
    assert!(survival_policy_km(&[-1.0], &[1.0], 1.0, 1, 0.0).is_err());
    assert!(survival_threshold_opt(&[1.0, 2.0], &[1.0, 0.0], &[0.8, 0.2], Some(2.0), 0.0, 5).is_err());
    assert!(survival_threshold_opt(&d, &e, &r, Some(-1.0), 0.0, 2).is_err());
    assert!(survival_threshold_opt(&d, &e, &r, Some(0.0), 0.0, 2).is_err());
    assert!(survival_threshold_opt(&[0.0, 0.0], &[1.0, 0.0], &[0.8, 0.2], None, 0.0, 1).is_err());
    assert!(survival_threshold_opt(&[1.0, 2.0], &[2.0, 0.0], &[0.8, 0.2], Some(2.0), 0.0, 1).is_err());
    assert!(survival_threshold_opt(&[f64::NAN], &[1.0], &[0.5], Some(1.0), 0.0, 1).is_err());
}

#[test]
fn hosmer_lemeshow_matches_hand_computation_and_closed_form_pvalue() {
    use mltreelib_core::metrics::hosmer_lemeshow;

    // 1. Exact hand-computed 4-group fixture (df = 4 - 2 = 2 -> P(chi2_2 > x) = exp(-x/2))
    let probs = [0.1, 0.1, 0.2, 0.3, 0.35, 0.4, 0.55, 0.6, 0.65, 0.8, 0.85, 0.9];
    let y_true = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let hl = hosmer_lemeshow(&y_true, &probs, 4).unwrap();
    assert_eq!(hl.n_groups, 4);
    assert_eq!(hl.df, 2);
    assert_eq!(hl.groups.len(), 4);

    let expected_c1 = 0.6_f64.powi(2) / 0.4 + 0.6_f64.powi(2) / 2.6;
    let expected_c2 = 0.05_f64.powi(2) / 1.05 + 0.05_f64.powi(2) / 1.95;
    let expected_c3 = 0.2_f64.powi(2) / 1.8 + 0.2_f64.powi(2) / 1.2;
    let expected_c4 = 0.45_f64.powi(2) / 2.55 + 0.45_f64.powi(2) / 0.45;
    let expected_stat = expected_c1 + expected_c2 + expected_c3 + expected_c4;
    let expected_p = (-expected_stat / 2.0).exp();

    assert!((hl.statistic - expected_stat).abs() < 1e-12);
    assert!((hl.p_value - expected_p).abs() < 1e-12);
    assert_eq!(hl.groups[0].n, 3);
    assert!((hl.groups[0].expected_events - 0.4).abs() < 1e-12);
    assert!((hl.groups[0].observed_events - 1.0).abs() < 1e-12);

    // 2. 10-decile fixture (g = 10, df = 8 -> exact Erlang(4) survival function)
    let mut p10 = Vec::with_capacity(100);
    let mut y10 = Vec::with_capacity(100);
    for i in 0..100 {
        let p = (i as f64 + 0.5) / 100.0;
        p10.push(p);
        y10.push(if (i % 10) < ((p * 10.0).round() as usize) { 1.0 } else { 0.0 });
    }
    let hl10 = hosmer_lemeshow(&y10, &p10, 10).unwrap();
    assert_eq!(hl10.n_groups, 10);
    assert_eq!(hl10.df, 8);
    let z = hl10.statistic / 2.0;
    let exact_p8 = (-z).exp() * (1.0 + z + z * z / 2.0 + z * z * z / 6.0);
    assert!((hl10.p_value - exact_p8).abs() < 1e-12);

    // 3. Permutation invariance with tied probabilities & NaN dropping
    let p_rev: Vec<f64> = probs.iter().copied().rev().collect();
    let y_rev: Vec<f64> = y_true.iter().copied().rev().collect();
    let hl_rev = hosmer_lemeshow(&y_rev, &p_rev, 4).unwrap();
    assert!((hl_rev.statistic - hl.statistic).abs() < 1e-12);

    // 4. Validation errors
    assert!(hosmer_lemeshow(&y_true, &probs, 2).is_err());
    assert!(hosmer_lemeshow(&[0.0, 1.0, 0.0], &[0.1, 0.5, 0.9], 4).is_err());
    assert!(hosmer_lemeshow(&[0.0, 2.0, 1.0, 0.0], &[0.1, 0.4, 0.6, 0.9], 4).is_err());
    assert!(hosmer_lemeshow(&[0.0, 1.0, 0.0, 1.0], &[0.1, 1.2, 0.6, 0.9], 4).is_err());
}
